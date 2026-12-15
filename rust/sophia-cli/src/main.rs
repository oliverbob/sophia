mod client;
mod config;
mod sse;

use std::io::Write;

use client::Client;
use config::Config;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let prompt = if args.len() >= 2 && args[0] == "-p" {
        args[1].clone()
    } else {
        eprintln!("usage: sophia-rs -p <prompt>");
        eprintln!("headless one-shot; interactive REPL lands in phase 2 (see rust/README.md)");
        std::process::exit(2);
    };

    let cfg = Config::load();
    let client = Client::new(&cfg.url)?;

    let mut body = serde_json::json!({
        "messages": [{ "role": "user", "content": prompt }],
        "stream": true,
    });
    if !cfg.model.is_empty() {
        body["model"] = serde_json::json!(cfg.model);
    }
    if !cfg.verbosity.is_empty() {
        body["reasoning_effort"] = serde_json::json!(cfg.verbosity);
    }

    client
        .chat_stream(&body, |_event, value| {
            // reasoning goes to stderr so `sophia-rs -p q > answer.txt` stays clean
            if let Some(text) = value
                .pointer("/choices/0/delta/reasoning_content")
                .and_then(serde_json::Value::as_str)
            {
                eprint!("{text}");
            }
            if let Some(text) = value
                .pointer("/choices/0/delta/content")
                .and_then(serde_json::Value::as_str)
            {
                print!("{text}");
                std::io::stdout().flush()?;
            }
            Ok(())
        })
        .await?;
    println!();
    Ok(())
}