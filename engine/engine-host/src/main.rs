mod config;
mod demo;
mod qwen4;
mod scheduler;
mod server;

fn main() {
    let cfg = config::EngineConfig::from_args();
    println!("seppia-rs wave-0 skeleton — see engine/SPEC.md and engine/README.md");
    let sched = scheduler::Scheduler::default();
    sched.announce();
    println!("ffi: engine_version() = {}", engine_ffi::engine_version());
    server::serve(&cfg);
}