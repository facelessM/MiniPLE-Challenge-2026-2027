# Raw evidence

`rtx3090/` holds the raw outputs of the final runs on one RTX 3090 (Amendments 7 and 8),
copied unchanged from `runs/` on that machine. Checkpoints (`final.pt`) are left out; their
SHA256 hashes are in each `summary.json` and, for the submitted model, in
[result.json](../result.json).

| Path | Contents |
|---|---|
| `e0_base_3090/` | Untuned 50B base: generation check, IFEval dev with per-prompt answers, benchmarks |
| `e0_sft_s1337_3090/`, `e0_sft_s1338_3090/` | Control, two training seeds |
| `e3_constraints_s1337_3090/`, `e3_constraints_s1338_3090/` | Constraints in many wordings, two training seeds; seed 1337 is the submitted model |
| `final_test_3090/` | The one-time IFEval test and held-out test scores of all five models |
| `env_vast/` | `nvidia-smi` output and installed packages |
| `final_3090.log`, `seed2_3090.log` | Console logs of the two scripts |

Each training run has `run.json` (settings, code revision, data hashes, environment),
`metrics.jsonl` (loss per step), `summary.json`, `l2.json`, `heldout_dev.json`,
`ifeval_dev.json` and `benchmarks.json`. The ledger rows `e0_base_3090` to
`final_test_seed2_3090` in [experiments/LEDGER.md](../experiments/LEDGER.md) summarise them.

The exploration runs on Modal (A10, A10G, one A100) are summarised in the same ledger,
with commands, commits and results for every run.
