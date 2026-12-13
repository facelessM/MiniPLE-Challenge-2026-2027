# Experiment ledger

One row per run, including pilots that failed or were stopped. GPU-hours are measured,
not estimated. Settings, code revision and hashes of each run are in its `run.json`.

| Run | Change / question | Seed | SFT tokens (input / assistant) | GPU-hours | Result | Status / next decision |
|---|---|---:|---:|---:|---|---|
| e0_base | Untuned 50B model, evaluation only | none | 0 | | | planned |
| e0_base (first attempt) | Same evaluation at commit 3501f38, Modal | none | 0 | 0.15 | stopped in the raw-format generation check, before any score: the check aborted on the demo prompts with several messages, which have no raw form. Chat-format check completed: 14/32 answers identical to the reference; at every first difference the two tokens are within 2 BF16 steps, so we read it as rounding, not a cache bug | failed; since d1a3f24 the raw check skips those prompts and lists them in its report; relaunched |
| e0_pilot | 20 steps: memory and speed, run on Modal (A10G) instead of the RTX 4070 Ti Super | 1337 | 1,221,485 / 1,072,711 | 0.03 | 20,881 input tok/s; peak 17.62 GiB allocated, 20.94 GiB reserved; dev loss 1.8790 to 1.7083 | done; allocated memory alone exceeds a 16 GB card, so the 4070 Ti Super needs other settings (e.g. `--grad-checkpointing`) |
| e0_resume_check | e0_pilot killed at step 13 and resumed from step 10 (Modal A10) | 1337 | 1,221,485 / 1,072,711, plus 3 repeated steps | 0.03 | dev loss 1.7083, as in e0_pilot; 23,335 input tok/s after resuming | done; resuming works on CUDA |
| e0_overfit | `experiments/e0_overfit.sh`: can the trainer memorise 8 conversations (Modal A10)? | 1337 | 2,341,600 / 2,027,600 (200 passes over the same 8) | 0.04 | loss 1.8856 to 7e-8, pass rule below 0.1 | done; mask, target shift and gradients work |
| e0_lr_third | `experiments/e0_lr_sweep.sh`, 150 steps at AdamW 2e-5 / Muon 2.67e-5 (Modal A10, commit 3501f38) | 1337 | 9,146,049 / 8,072,387 | 0.12 | dev loss 1.8790 to 1.6218; `<\|assistant_end\|>` on top at 82% of dev answer ends; L2 loss 2.8431 | done |
| e0_lr_default | same, AdamW 6e-5 / Muon 8e-5 | 1337 | 9,146,049 / 8,072,387 | 0.12 | dev loss 1.5440; answer ends 90%; L2 loss 2.8997 | done |
| e0_lr_triple | same, AdamW 1.8e-4 / Muon 2.4e-4 | 1337 | 9,146,049 / 8,072,387 | 0.12 | dev loss 1.4840, the lowest of the first three; answer ends 91%; L2 loss 3.0258 | done; best value was at the edge of the range, so a higher rate was added |
| e0_lr_ninefold | same, AdamW 5.4e-4 / Muon 7.2e-4 (commit 82e8908; L2 loss of all four runs measured in the same job) | 1337 | 9,146,049 / 8,072,387 | 0.12 | dev loss 1.4822, only 0.0018 below e0_lr_triple (seed noise not measured); answer ends 91%; L2 loss 3.3263 (course reference for the 50B: 2.7997) | done; the dev-loss rule still points at the edge but the gain has vanished and forgetting grows fast; rate to be chosen by the group |
| e0_sft_s1337 | Plain full SFT, the Track E control | 1337 | | | | planned |
