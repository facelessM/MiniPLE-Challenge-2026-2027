# Experiment ledger

One row per run, including pilots that failed or were stopped. GPU-hours are measured,
not estimated. Settings, code revision and hashes of each run are in its `run.json`.

| Run | Change / question | Seed | SFT tokens (input / assistant) | GPU-hours | Result | Status / next decision |
|---|---|---:|---:|---:|---|---|
| e0_base | Untuned 50B model, evaluation only | none | 0 | | | planned |
| e0_pilot | 20 steps: memory and speed on the RTX 4070 Ti Super | 1337 | | | | planned |
| e0_sft_s1337 | Plain full SFT, the Track E control | 1337 | | | | planned |
