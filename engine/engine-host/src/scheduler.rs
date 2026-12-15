/// Request scheduler. Wave 0: placeholder that reports what will exist in
/// Wave 1+ (queue, prefill/decode batches). See engine/SPEC.md.
#[derive(Default)]
pub struct Scheduler {
    pub waiting: u64,
    pub running: u64,
}

impl Scheduler {
    pub fn announce(&self) {
        println!(
            "[sched] wave-0 placeholder (waiting={}, running={})",
            self.waiting, self.running
        );
    }
}
