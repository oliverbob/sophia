//! HTTP serving: /healthz, /v1/models, /v1/chat/completions (JSON + SSE).
//!
//! The model path runs through `engine_api::generate` with the demo
//! backend until the real Qwen4 weights load (engine/QUANT_NOTES.md).

use std::io::{Read, Write};
use std::net::TcpStream;

use engine_api::generate::generate_with_prompt;
use engine_api::sse;
use engine_api::types::{
    ChatCompletion, ChatCompletionRequest, ChatCompletionChunk, ChunkChoice, ChunkDelta,
    CompletionChoice, ResponseMessage, Usage,
};
use engine_sampling::{SamplerConfig, StopChecker};

use super::config::EngineConfig;
use crate::demo::{demo_detokenize, DemoBackend};
use crate::qwen4::Qwen4Backend;

const MAX_REQUEST_BYTES: usize = 4 * 1024 * 1024;

/// Serve until the listener errors.
pub fn serve(cfg: &EngineConfig) {
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = std::net::TcpListener::bind(&addr).expect("bind server socket");
    eprintln!("[server] listening on {addr}");
    for stream in listener.incoming() {
        let stream = match stream {
            Ok(s) => s,
            Err(_) => continue,
        };
        if let Err(e) = handle_connection(stream, cfg) {
            eprintln!("[server] connection error: {e}");
        }
    }
}

fn handle_connection(mut stream: TcpStream, cfg: &EngineConfig) -> std::io::Result<()> {
    let Some(req) = read_request(&mut stream)? else {
        return Ok(());
    };
    let (status, content_type, body) = route(&req.method, &req.path, &req.body, cfg);
    write_response(&mut stream, &status, &content_type, &body)
}

struct Request {
    method: String,
    path: String,
    body: Vec<u8>,
}

/// Read headers then the Content-Length body. Returns None on a clean EOF
/// with no bytes.
fn read_request(stream: &mut TcpStream) -> std::io::Result<Option<Request>> {
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    // Read until \r\n\r\n (bounded).
    let mut last4 = [0u8; 4];
    loop {
        let n = stream.read(&mut byte)?;
        if n == 0 {
            if head.is_empty() {
                return Ok(None);
            }
            break;
        }
        head.push(byte[0]);
        last4.rotate_left(1);
        last4[3] = byte[0];
        if head.len() > MAX_REQUEST_BYTES {
            return Ok(None);
        }
        if last4 == *b"\r\n\r\n" {
            break;
        }
    }

    let head_str = String::from_utf8_lossy(&head).to_string();
    let mut lines = head_str.lines();
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split(' ');
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("/").to_string();

    let mut content_length = 0usize;
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                content_length = value.trim().parse().unwrap_or(0);
            }
        }
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        stream.read_exact(&mut body)?;
    }
    Ok(Some(Request { method, path, body }))
}

fn write_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

fn route(method: &str, path: &str, body: &[u8], cfg: &EngineConfig) -> (String, String, Vec<u8>) {
    match (method, path) {
        ("GET", "/healthz") => (
            "200 OK".into(),
            "application/json".into(),
            br#"{"status":"ok","engine":"seppia-rs"}"#.to_vec(),
        ),
        ("GET", "/v1/models") | ("GET", "/models") => {
            let model = cfg.model.as_deref().unwrap_or("seppia-rs-demo");
            let json = format!(
                r#"{{"object":"list","data":[{{"id":"{model}","object":"model","owned_by":"seppia-rs"}}]}}"#
            );
            ("200 OK".into(), "application/json".into(), json.into_bytes())
        }
        ("POST", "/v1/chat/completions") => chat_completions(body, cfg),
        _ => (
            "404 Not Found".into(),
            "application/json".into(),
            br#"{"error":{"message":"not found"}}"#.to_vec(),
        ),
    }
}

fn chat_completions(body: &[u8], cfg: &EngineConfig) -> (String, String, Vec<u8>) {
    let req: ChatCompletionRequest = match serde_json::from_slice(body) {
        Ok(r) => r,
        Err(e) => {
            let msg = format!(r#"{{"error":{{"message":"bad request: {e}"}}}}"#);
            return ("400 Bad Request".into(), "application/json".into(), msg.into_bytes());
        }
    };

    // Prompt: render with the Qwen4 chat template, then byte-tokenize for
    // the demo backend (identity vocab). A real model backend would use the
    // real BPE tokenizer instead.
    let msgs: Vec<engine_tokenizer::chat_template::Msg> = req
        .messages
        .iter()
        .map(|m| engine_tokenizer::chat_template::Msg {
            role: m.role.clone(),
            content: m.content.clone(),
            reasoning: None,
        })
        .collect();
    let prompt_text =
        match engine_tokenizer::chat_template::render(
            &msgs,
            &engine_tokenizer::chat_template::RenderOptions::default(),
        ) {
            Ok(p) => p,
            Err(e) => {
                let msg = format!(r#"{{"error":{{"message":"template error: {e}"}}}}"#);
                return ("400 Bad Request".into(), "application/json".into(), msg.into_bytes());
            }
        };
    let prompt_tokens: Vec<u32> = prompt_text.bytes().map(|b| b as u32).collect();

    let sampler_cfg = SamplerConfig {
        temperature: req.temperature,
        top_p: req.top_p,
        top_k: req.top_k,
        presence_penalty: req.presence_penalty,
        frequency_penalty: req.frequency_penalty,
        seed: req.seed.unwrap_or(0),
        ..Default::default()
    };
    let max_tokens = req.max_tokens.unwrap_or(64) as usize;
    let stop = StopChecker::default();
    let model = req.model.clone();

    if req.stream {
        // SSE: stream chunks as tokens arrive.
        let mut backend: Box<dyn engine_api::generate::ModelRunner> = if let Some(ref model_path) = cfg.model {
            match Qwen4Backend::open(model_path) {
                Ok(q) => Box::new(q),
                Err(e) => {
                    let msg = format!(r#"{{"error":{{"message":"failed to load model: {e}"}}}}"#);
                    return ("500 Internal Server Error".into(), "application/json".into(), msg.into_bytes());
                }
            }
        } else {
            Box::new(DemoBackend::new())
        };
        // We buffer the SSE events in memory then return them; true
        // incremental flush over this hand-rolled transport happens by
        // writing the whole event stream at once (Connection: close).
        let mut chunk_index = 0u32;
        let mut sse_body = String::new();
        let result = generate_with_prompt(
            &mut *backend,
            &prompt_tokens,
            &sampler_cfg,
            &stop,
            max_tokens,
            Some(&mut |token| {
                let text = demo_detokenize(&[token]);
                let chunk = ChatCompletionChunk {
                    id: format!("chatcmpl-demo-{chunk_index}"),
                    object: "chat.completion.chunk".into(),
                    created: Some(0),
                    model: Some(model.clone()),
                    choices: vec![ChunkChoice {
                        index: 0,
                        delta: Some(ChunkDelta {
                            role: None,
                            content: Some(text),
                        }),
                        text: None,
                        finish_reason: None,
                    }],
                    usage: None,
                };
                sse_body.push_str(&sse::format_chunk(&chunk));
                chunk_index += 1;
            }),
        );
        match result {
            Ok(out) => {
                sse_body.push_str(&sse::format_done());
                let _ = out;
                ("200 OK".into(), "text/event-stream".into(), sse_body.into_bytes())
            }
            Err(e) => {
                let msg = format!(r#"{{"error":{{"message":"{e}"}}}}"#);
                ("500 Internal Server Error".into(), "application/json".into(), msg.into_bytes())
            }
        }
    } else {
        let mut backend: Box<dyn engine_api::generate::ModelRunner> = if let Some(ref model_path) = cfg.model {
            match Qwen4Backend::open(model_path) {
                Ok(q) => Box::new(q),
                Err(e) => {
                    let msg = format!(r#"{{"error":{{"message":"failed to load model: {e}"}}}}"#);
                    return ("500 Internal Server Error".into(), "application/json".into(), msg.into_bytes());
                }
            }
        } else {
            Box::new(DemoBackend::new())
        };
        match generate_with_prompt(
            &mut *backend,
            &prompt_tokens,
            &sampler_cfg,
            &stop,
            max_tokens,
            None,
        ) {
            Ok(out) => {
                let text = demo_detokenize(&out.tokens);
                let completion = ChatCompletion {
                    id: "chatcmpl-demo".into(),
                    object: "chat.completion".into(),
                    created: 0,
                    model: model.clone(),
                    choices: vec![CompletionChoice {
                        index: 0,
                        message: ResponseMessage {
                            role: "assistant".into(),
                            content: text,
                        },
                        finish_reason: out.finish_reason,
                    }],
                    usage: Usage {
                        prompt_tokens: prompt_tokens.len() as u32,
                        completion_tokens: out.tokens.len() as u32,
                        total_tokens: prompt_tokens.len() as u32 + out.tokens.len() as u32,
                    },
                };
                match serde_json::to_vec(&completion) {
                    Ok(json) => ("200 OK".into(), "application/json".into(), json),
                    Err(e) => {
                        let msg = format!(r#"{{"error":{{"message":"{e}"}}}}"#);
                        ("500 Internal Server Error".into(), "application/json".into(), msg.into_bytes())
                    }
                }
            }
            Err(e) => {
                let msg = format!(r#"{{"error":{{"message":"{e}"}}}}"#);
                ("500 Internal Server Error".into(), "application/json".into(), msg.into_bytes())
            }
        }
    }
}
