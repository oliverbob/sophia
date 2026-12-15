/// Engine configuration from CLI args. Wave 0 reads host/port/model only.
pub struct EngineConfig {
    pub host: String,
    pub port: u16,
    pub model: Option<String>,
}

impl EngineConfig {
    pub fn from_args() -> Self {
        let argv: Vec<String> = std::env::args().skip(1).collect();
        let mut cfg = EngineConfig {
            host: String::from("127.0.0.1"),
            port: 8010,
            model: None,
        };
        let mut i = 0;
        while i < argv.len() {
            if argv[i] == "--host" && i + 1 < argv.len() {
                cfg.host = argv[i + 1].clone();
                i += 1;
            } else if argv[i] == "--port" && i + 1 < argv.len() {
                cfg.port = argv[i + 1].parse().unwrap_or(cfg.port);
                i += 1;
            } else if argv[i] == "--model" && i + 1 < argv.len() {
                cfg.model = Some(argv[i + 1].clone());
                i += 1;
            }
            i += 1;
        }
        cfg
    }
}
