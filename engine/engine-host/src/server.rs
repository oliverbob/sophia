use std::io::{Read, Write};
use std::net::TcpListener;

use super::config::EngineConfig;

/// Minimal HTTP/1.1 responder: /healthz is live; everything else answers 501
/// with a pointer to the spec. Wave 1 replaces this with the real API
/// (engine/SPEC.md section 1).
pub fn serve(cfg: &EngineConfig) {
    let addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&addr).expect("bind server socket");
    eprintln!("[server] listening on {addr} (wave-0 skeleton)");
    for stream in listener.incoming() {
        let mut stream = match stream {
            Ok(s) => s,
            Err(_) => continue,
        };
        let mut buf = [0u8; 2048];
        let n = stream.read(&mut buf).unwrap_or(0);
        let req = String::from_utf8_lossy(&buf[..n]);
        let health = req.contains("/healthz");
        let body = if health {
            r#"{"status":"ok","engine":"seppia-rs","wave":0}"#
        } else {
            r#"{"error":{"message":"not implemented; see engine/SPEC.md"}}"#
        };
        let status = if health { "200 OK" } else { "501 Not Implemented" };
        let resp = format!(
            "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
        let _ = stream.write_all(resp.as_bytes());
    }
}
