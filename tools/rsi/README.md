# tools/rsi — sophia RSI orchestrator (M0)

Implements milestone **M0** of [docs/RSI_PROPOSAL.md](../../docs/RSI_PROPOSAL.md):
the measurement ledger. It runs `seppia bench` / `seppia ppl` / `perf_lint`, computes
Pareto verdicts, and records everything in a per-workspace SQLite ledger.

**No proposals, no auto-apply.** The loop measures and remembers; humans (and later
milestones) decide.

## Layout

| File | Job |
|---|---|
| `rsi.py` | CLI entry (argparse dispatch only) |
| `cmds.py` | One function per subcommand + shared measure/record pipeline |
| `ledger.py` | All SQLite access |
| `oracle.py` | Drives `seppia bench`/`ppl`/`perf_lint`, flattens their JSON into metrics |
| `verdict.py` | Sigma resolution + Pareto verdict rule (proposal §4) |
| `workspace.py` | Repo root, GPU fingerprint, workspace key, ledger path |
| `schema.sql` | Ledger schema (proposal §6.3) |

Stdlib only (Python ≥ 3.10). Run from anywhere: `python3 tools/rsi/rsi.py ...`.

## Usage

```bash
# 1. Initialize this workspace's ledger (once per worktree+GPU)
python3 tools/rsi/rsi.py init --model Qwen4-35B-A3B --build-dir build/sm89 \
    --ppl-corpus /path/to/corpus.json

# 2. Establish the measured frontier (baseline)
python3 tools/rsi/rsi.py measure

# 3. Make a change, then record it as an experiment
python3 tools/rsi/rsi.py experiment \
    --hypothesis "hoist K/V re-reads into SMEM in decode_tc for seq>=N" \
    --target-file src/kernels/attn/decode_tc.cu \
    --metric short_decode_tok_s --direction up \
    --build-cmd "cmake --build build/sm89 --target seppia -j"

# 4. Inspect
python3 tools/rsi/rsi.py frontier
python3 tools/rsi/rsi.py history --verdict win
python3 tools/rsi/rsi.py show <exp-id-prefix>
```

## Verdict rule (proposal §4)

A measurement is a **win** iff the target metric improves by more than `sigma_k * sigma`
(default k=2.0; sigma from stored std, else history of past measurements of the same
metric, else a relative floor), **and** no guard metric (default `ppl`, plus `--guard`
additions) worsens beyond its relative tolerance, **and** gates pass: `perf_lint
--strict` clean, no `[seppia:perf:warn]` lines, build succeeds. Otherwise: `noise`,
`regress`, or `invalid`. Exit code: 0 for win/noise, 1 for regress/invalid.

## Storage

- Ledger: `<repo>/.sophia/rsi/<workspace-key>.sqlite` (git-ignored). The key hashes the
  worktree path + GPU identity, so each workspace accumulates its own intelligence.
- Bench/PPL JSON artifacts: `<repo>/.sophia/rsi/artifacts/`.
- Benchmark identity (`bench_id`) hashes the full measurement config + corpus contents,
  so incomparable runs never share a benchmark row.

## Not in M0 (later milestones)

Proposal agent, semantic/vector memory, auto-gating, global store + promotion
(proposal §10, M1–M4).