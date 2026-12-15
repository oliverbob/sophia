# engine/ — the Rust inference engine (seppia-rs)

Clean-room rebuild of the inference engine per [`../OWN-ENGINE.md`](../OWN-ENGINE.md).
Original code only; public docs + public model artifacts are the sole inputs.

## Status

**Wave 0 — skeleton.** Builds, serves `/healthz`, everything else 501s by
design. No model loading yet. See [`SPEC.md`](SPEC.md) §8 for the wave plan.

## Layout

| Path | Role |
|------|------|
| `engine-host/` | Rust binary `seppia-rs`: config, scheduler, HTTP server |
| `engine-ffi/` | FFI surface: opaque handles, error codes, C header mirror |
| `engine-kernels/` | CUDA kernel library (CMake), ptxas spill-gated |
| `SPEC.md` | The Step-1 public interface specification (API, params, FFI) |
| `check.sh` | Wave gate: cargo check + kernel build + spill check |

## Build & run

```sh
./check.sh                          # gate (must pass before any commit)
cargo build --release               # host binary
./target/release/seppia-rs --port 8010 --model ../Qwen4-35B-A3B/...
curl localhost:8010/healthz
```

Requires: Rust (cargo), CMake ≥ 3.23, CUDA toolkit (nvcc), NVIDIA GPU.

## Rules (from OWN-ENGINE.md, non-negotiable)

1. **Never write godcode.** One responsibility per module, one job per
   function; split before growing. No god-object, god-file, god-state.
2. **Clean room.** No reading/translating/restructuring another engine's
   source. Public GGUF/GGML format docs, HF safetensors, NVIDIA docs, and
   published papers only. First-party tooling here (`tools/rsi`) is exempt.
3. **Legacy coexists.** The C++ `seppia` engine remains the default until
   every Success Criterion passes. This tree never touches `run.sh`, the
   legacy server, or client defaults. Clients reach seppia-rs only via
   explicit opt-in (separate port).
4. **RSI is bounded.** In-engine self-adaptation changes runtime config
   (knobs, caches, graphs) behind fail-closed gates with rollback — never
   source code. Release authority stays with the external oracle
   (`tools/rsi`).

## Verification discipline

- Every wave adds a correctness test before the next wave starts.
- `engine/check.sh` is the per-commit gate (spills included).
- Kernel register audits (`cuobjdump`/`ptxas`) at production shapes, 0 spills.
- Parity runs vs. the legacy engine are recorded in `tools/rsi` before any
  cutover conversation happens.