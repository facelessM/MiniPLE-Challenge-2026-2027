# Route E: can looped SFT beat plain SFT?

Local file, do not commit. Final version of the plan (6 Dec 2026), after reconciliation with the repo and an independent review.

Markers: **[done]** written/committed, **[not run]** code exists but was never executed, **[ours]** our own estimate or proposal. Every other statement was checked against the repo, the course docs or the cited source (6 Dec 2026).

---

## 1. Introduction

**Team:** "A wild Gengar Appears!"
**Members:** Özgür Cihan Karahan (2233702), Gabriele Fiacconi (2060444), Musa Alasgarov (2242081), Baran Berkay Hökelek (2243542)
**Course:** Foundations of Data Science, Sapienza Università di Roma, 2026/2027 (final project, MiniPLE Challenge)

### The challenge in short
MiniPLE: a 146,496,016-parameter language model, to be improved on **one RTX 3090** (24 GB). We pick one track, state a hypothesis, run controlled experiments, and explain what the evidence supports. A well-explained negative result is a valid outcome. Rules that matter to us (`docs/PROTOCOL.md`):

- Total parameters, adapters and extra weights included, must stay in **131,846,415 – 161,145,617**. Report trainable, total, deployed and active-per-token counts separately.
- The tokenizer and the frozen validation protocol stay as they are; nothing is changed to improve a score.
- Count tokens honestly: for SFT, **non-padding input tokens** and **unmasked assistant tokens** are reported separately, and the inherited 50B pretraining budget is reported separately from our SFT tokens and GPU-hours.
- Report all four multiple-choice benchmarks in full (no `--limit`), the frozen L2 validation CE, every run (failed pilots included), seeds, hashes, and exact commands.
- One seed is "preliminary"; extra seeds (1338, 1339) only if the allocated budget allows it. Tuning budgets must be matched between methods.
- No instructor-held-out test set exists, so our results are labelled **development-set results**; our own frozen test split is still frozen beforehand and scored once.

### What we do
**Track E: instruction-tune the 50B base model** (`baselines/50b/final_l3_mix.pt`).

The idea: make the model **looped during SFT**. A paper (McLeish, Geiping et al., arXiv:2511.07384, "Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence") turns a non-looped model into a looped one through continued pretraining, with roughly 25B to 132B tokens depending on the experiment (about 50B for its main math runs). It uses SFT-style data only as plain text with the user/assistant tags removed (its Sec. 4.4) and does not describe loss masks, so we study whether **SFT alone is enough** to make a model benefit from looping.

We start with plain SFT, which we need anyway (it is the required part of route E and our control). Then we run a short pilot of the looped version. If it does not clearly beat plain SFT, we drop it, report it as a negative result, and run the pre-registered fallback. The deadline risk is bounded by that pilot, but the GPU-hours are not yet known.

### The professor's questions

**Which track?**
**E**, instruction tuning of the 50B base model. The required SFT pipeline is the control; looping is our experimental variable.

**What changes, what stays fixed?**

| | Control: plain SFT | Treatment: looped SFT |
|---|---|---|
| Base weights | 50B checkpoint, SHA256 `957249a4…` | same |
| Tokenizer, chat template, loss masks | frozen / identical | identical |
| Data | `HuggingFaceTB/smoltalk`: smol-magpie-ultra 48k + everyday-conversations 2k, no constraints subset; pinned revision; identical train/dev/test splits | identical |
| Token budget, seed, batch order, LR schedule, optimizer | identical | identical (r is sampled with its own RNG, so batch order is unchanged) |
| Architecture | the 18-layer model | same layers, **layers 5–12 repeated r times** (r sampled in 1..4), plus a 640-parameter zero-initialised gate |
| Parameters | 146,496,016 | 146,496,656 (+640, inside the band) |
| Compute per token | 1x | (10 + 8r)/18 of the control by layer count: 1.44x at r=2, 1.89x at r=3 (embeddings and local/global differences ignored) |

The one factor we change is the looping. At step 0 the looped model is exactly the 50B model (gate = 0). The comparison is **token-matched, not FLOP-matched**: the looped arm uses more compute per token, and we report FLOPs next to every result, with the paper's rule (6·N1 + 2·N2)·D (N1 = parameters with recorded gradients, N2 = parameters used forward-only, from the mean training recurrence; embeddings excluded).

**How do we measure success?**
There are two pre-registered comparisons.

1. *SFT vs base (Track E's own question).* Hypothesis: SFT improves verifiable instruction following of the 146M model. Success: IFEval prompt-level strict on the test split improves over the base by more than the 95% CI, and each retention benchmark (HellaSwag acc_norm, PIQA acc, ARC-Easy acc, ARC-Challenge acc_norm) drops by at most 2 points.
2. *Looped SFT vs plain SFT (our variable).*
   - **Pilot GO**, judged on **dev-split** held-out assistant loss, token-weighted: a fixed r (pre-registered, r = 2) beats the control by more than max(gap between the two control seeds, δ nats, δ fixed before the pilot), with a paired per-conversation bootstrap lower bound above 0, **and** loss(r=2) < loss(r=1) by the same margin. The gate norm must also be logged: a gate that never opens is a "no information" outcome, not a NO-GO (see Risks).
   - **Final success:** the lower bound of the paired-bootstrap 95% CI of (looped − plain) IFEval prompt-level strict on test is above 0 (seeds combined by pre-registered averaging), and retention stays within 2 points of the control.

Also reported: held-out assistant-token loss at r = 1, 2, 4; IFEval instruction-level and loose; a pre-registered prompt set scored blind by two of us (with a rubric and agreement); the frozen L2 CE.

**What would reject the hypothesis?**
- *Looped vs plain:* pilot NO-GO (no gain beyond the seed gap and margin, or extra loops do not lower the loss), or in the final comparison the CI lower bound is not above 0 or retention drops by more than 2 points. A looped model that improves loss but not IFEval is a rejection of "looping helps instruction following".
- *SFT vs base:* assistant loss falls but IFEval does not move beyond the CI: the model learned the format, not the instructions. Then the project reports that SFT of this size does not help, and the loop question is moot.
- Pilot NO-GO means: stop, report a negative result, run the fallback (data quantity curve, pre-registered with the rest).
- **Scope of a negative result:** it shows that looping did not help at our budget (tens of millions of SFT tokens against the paper's 25B+), with one layer split, one gate initialisation and one data mix. It does not show that SFT cannot make a model loop.

---

## 2. Phases

Goal: **start the plain SFT control as soon as possible**, then implement the looped version. The SFT code already exists in `sft/` [done, never run]. Phase 1 is split into what *must* happen before the control launches and what can run alongside it.

### Phase 0: Decisions and environment
Nothing else can start without these.

- **0.1 Where we run.** Decided on 13 Dec 2026: **everything in the cloud**, first on Modal within its free monthly credits, then on Vast.ai. This replaces the earlier choice of Cihan's RTX 4070 Ti Super, whose 16 GB are also too few for the default batch (the pilot allocated 17.6 GiB). We currently run on **Modal's A10G GPUs** (24 GB; setup in `cloud_setup/setup_modal.py`), because Modal has no RTX 3090. Modal bills this type as A10G, but the card it assigns reports itself as either an A10G or an A10, about 10% apart in speed, so timings of different runs are not directly comparable (`run.json` records which one). The protocol names one RTX 3090 (PROTOCOL:13), so runs on Modal are a **disclosed departure** (PROTOCOL:3): GPU model, GPU-hours and timings are reported as measured and are not comparable with 3090 figures. Vast.ai rents the RTX 3090. **Runs that are compared with each other use the same platform and GPU type**: if we move to Vast.ai, we move between comparisons and rerun the control there.
- **0.2 Starter checks and environment.** `python3 scripts/check_starter.py` and `verify_artifacts.py --checkpoints none`; `scripts/install.sh` (installs only `requirements.txt`), then `pip install -r requirements-eval.txt` **and** `requirements-sft.txt` (needed for `lm_eval` and IFEval); `python -m unittest discover -s tests -v` (no GPU).
- **0.3 Artifacts.** Download and verify the 50B checkpoint (`download_checkpoints.py --checkpoint 50b`, `verify_artifacts.py --checkpoints 50b`).
- **0.4 Instructor questions: none left to send.** Settled by the course text: the IFEval dev/test split is allowed (`docs/TRACKS.md:63-65`: "a fixed development split for decisions and an untouched test split for the final report"; "a frozen IFEval subset/protocol"), provided the subset is fixed and declared before training. Team decision: the cloud GPUs of 0.1 are used without waiting for confirmation (not confirmed by the instructor; disclosed as a departure in 0.1). Looping is treated as allowed: `PROTOCOL.md:36` allows an architecture change with an evaluator adapter (examples, targets, normalization and scoring unchanged), `INSTRUCTOR.md:41` lists architecture innovations as student work, and `TRACKS.md` (E) requires extra parameters to stay in the inventory; none states it explicitly for route E, so this is a team decision, not an instructor confirmation. Near-duplicate removal: exact dedup + 13-gram decontamination is the default; MinHash is an optional addition (1A), and the limit is declared in the report either way. Our frozen test is not sent for approval: we evaluate locally and report it as our own test, labelled a development-set result (`PROTOCOL.md:66`); the instructor may re-run the results on their side, which the course files do not state. Prompt-set scoring: blind human scoring by two of us is the default; a model judge stays optional, and if used it is disclosed and calibrated with human examples (`TRACKS.md:65`). There is no GPU-hour budget from the instructor, so the team sets its own cap after the Phase 1 measurements (pilot throughput, IFEval time) and writes it in the pre-registration (1C); seeds beyond 1337 and every optional extra are conditional on that cap (`PROTOCOL.md:72`). No instructor question is open.

*Exit:* tests pass, 50B hash verified, GPU known.

### Phase 1: Plain SFT control (the priority)

**1A. Before the control launches** (small code; all of it is on the critical path)
- Pin the dataset revisions in `sft/recipes/e0_smoltalk.json` (now `null`, for both the dataset and the IFEval leak check); pin the IFEval revision used for scoring to the same one.
- Add a third split (test) to `sft/prepare.py`: e.g. dev 1% / test 1%, by conversation hash. This must exist **before** `sft.prepare` runs, because it changes which conversations land in train.
- IFEval dev/test subset: a frozen split of the 541 prompts, **270 dev / 271 test** (team decision, 8 Dec 2026: balanced, because dev IFEval is also used for decisions such as base vs SFT and the interpolation coefficient). Rule: prompts ranked by SHA256("1337:<key>"), the first 270 are dev; not stratified, because a prompt carries 1–3 instruction types (305 / 179 / 57 prompts), but all 25 types appear in both halves and the per-type counts are stored in `sft/ifeval_split.json`. `sft/ifeval.py --split dev|test` scores one half. Write the smallest detectable difference in the pre-registration: for example, with 271 test prompts and 20% accuracy (illustrative, not measured) the binomial standard error is √(0.2·0.8/271) ≈ 2.4 points (unpaired), so differences of a few points are within noise and the loss-versus-r curve is the more sensitive evidence. Change `experiments/e0_base_eval.sh` and `e0_plain_sft.sh` so they score **dev only** until Phase 5; the test split is scored once, at the end. Every Phase 1–4 decision uses dev.
- Optional: MinHash near-duplicate removal in `sft/prepare.py`; if skipped, declare that only exact duplicates are removed and decontamination checks user turns only (`TRACKS.md:63` asks for near-duplicate removal).
- Overfit test: a tiny batch to ~0 loss.
- Extend `run.json` with GPU UUID, driver, FlashAttention/Liger versions, compile flags, thread counts, peak reserved memory (PROTOCOL:58), or save an `nvidia-smi` and version dump per run.
- **1B. Data and embeddings.** Run `python -m sft.prepare --recipe sft/recipes/e0_smoltalk.json` and read `manifest.json` (real tokens per split, drops by reason, IFEval overlap). **Decide the SFT token budget from it.** Record provenance. Dataset card facts: Smol-Magpie-Ultra is Apache-2.0 and was generated with Llama-3.1-405B-Instruct; `smol-magpie-ultra` (431k rows) and `everyday-conversations` (2.38k rows) exist under those names; the card names no generator or license line for `everyday-conversations` (not looked up further, see the checklist); `smol-constraints` (excluded by our recipe) is described as decontaminated against IFEval. Measure the chat-token embedding norms (ids 32760–32763, probably untrained). **Freeze the embedding-init decision now**: a changed init would make the control differ from the treatment and counts as a change to the 50B weights.
- **1C. LR sweep and pre-registration.** `e0_pilot` (20 steps: memory and throughput on the real GPU); LR mini-sweep (3 values, small subset, 1 seed) judged on **dev loss only**; note that this tunes only the control (disclosed, PROTOCOL:74) unless the loop arm gets the same sweep. **Pre-register** in `templates/PROPOSAL.md`: token budget, IFEval split rule, prompt set and rubric, decoding, both success criteria above, δ, the GO/NO-GO rule, the gate learning rate, the fallback.
- **1D. Control run.** `SEED=1337 bash experiments/e0_plain_sft.sh` → `e0_sft_s1337`, with dev-split IFEval, four benchmarks, samples.

**Can run alongside the control (off the critical path, not during a timed run):**
- Base evaluation (`e0_base_eval.sh`, dev IFEval only) with measured time; base also with the raw prompt (needs a code option: `sft/ifeval.py` hard-codes the chat format). Fill the `e0_base` ledger row.
- Own L2 CE script reusing `validation_files`/`evaluate` from the course code. Do **not** add a fake `schedule` field to the checkpoint: `evaluate_loss.py` reports `training_tokens = (step+1)·tokens_per_step`, which is meaningless for SFT, and inventing metadata to pass a check is forbidden (AGENTS.md). Re-measure the base L2 CE with the same evaluator settings (PROTOCOL:38); do not copy it from `evaluation.json`.
- Test-split held-out loss evaluator (needed for the final report, TRACKS:65).
- `cached == uncached` generation test (needs CUDA + flash-attn, so not a CPU test). It must pass **before any IFEval number is trusted**, the base evaluation included.

*Exit of Phase 1:* control checkpoint with SHA256, curves, dev evaluation of base vs SFT, ledger rows. This is a **partial** deliverable: the minimum evidence of Track E (TRACKS:65,67) is complete only after Phase 5 (failure cases, the scored prompt set, test-split loss, template/mask specification, test-split IFEval).

### Phase 2: Looped model (code, in parallel with the control run)
Written while the GPU is busy.

- **2.1 `loop_model.py`**: `LoopedMiniPLE`, subclass of `MiniPLE` that overrides only `_decoder`. Prelude = layers 0–4, recurrent block = 5–12, coda = 13–17. Each extra iteration: `s_i = s_(i-1) + g * (R(s_(i-1) + e) − s_(i-1))`, with `e` the prelude output and `g` the per-channel gate (init 0). Keep the gradient-checkpointing path of `_decoder`. `model.py`, `train.py`, `muon.py` stay untouched (a 1-D gate goes to AdamW). Gate scale: if the AdamW lr (6e-5) cannot open the gate in ~1k steps, use a fixed gain inside the module, `g = k·gate`, `k` pre-registered, rather than touching `muon.py`. Note the risk: the pretrained block never saw `s + e` as input (input reinjection), so the gate only damps a distribution shift. The paper's additive-adapter ablation (App. C.1.1, Fig. 14) reports a higher training loss but approximately the same evaluation accuracy as its linear adapter. Unlike the paper, which removes layers (e.g. 6 of 22 for TinyLlama) and adds a random adapter, we keep all 18 layers and add only the 640-parameter gate.
- **2.2 Tests:** with `g = 0` the output equals `MiniPLE` for any r (proves the 50B loads correctly and the loop starts switched off); with `g ≠ 0`, gradients reach the gate and the block through the extra iterations; causality; parameter count 146,496,656; r sampling uses its own RNG so the batch order matches the control.
- **2.3 `sft/train.py --loop`:** picks `LoopedMiniPLE`, samples r each step from a pre-registered distribution over {1..4} with a mean ramped linearly over the first 25% of steps (the schedule of the paper's Sec. 4.4 runs), full backprop through all r ≤ 4 passes (the paper truncates at the last 8), loads with `strict=False` and checks that `loop_gate` is the only missing key, logs the gate norm. New flags are documented (AGENTS.md). Everything else identical to the control.
- **2.4 Serialization and evaluator adapters.** `scripts/evaluate.py`, `evaluate_loss.py` and `sft/generation.py` build a plain `MiniPLE` with strict loading, and `MiniPLEConfig.from_checkpoint` (`cls(**config)`) rejects an extra config key. The looped checkpoint needs a loading path and an `r` option in all of them: otherwise the retention criterion and L2 CE cannot be measured for the loop.
- **2.5 Evaluation hooks:** held-out dev loss at fixed r = 1, 2, 4 (no generation needed).

*Exit:* tests green, a 20-step smoke run of the looped trainer.

### Phase 3: Loop pilot and decision
- New runs at the pilot budget (~50M non-padding SFT tokens, or less if the real dataset is smaller): **control and looped, 2 seeds each** (1337, 1338), labelled preliminary. If the pilot budget equals the full budget, the Phase 1D run can be one of them; otherwise these are separate runs. The two control seeds give the seed gap used by the rule (the seed only changes data order).
- Metric: dev held-out assistant loss at r = 1, 2, 4, plus the gate norm.
- **Untrained-loop reference (no training, cheap):** evaluate the plain-SFT control with its recurrent block simply repeated (the looped forward with `g = 1`) at r = 2 and 4, on the same dev loss. It shows whether any gain of the looped arm comes from training with the loop rather than from repeating layers.
- Apply the pre-registered rule: **GO**, **NO-GO**, or **no information** (gate never opened: decide with the team whether to retry with a larger gate gain, which must be a new pre-registered attempt). Record in the ledger either way.

### Phase 4: Final runs
- **If GO:** looped SFT (3 seeds if budget allows), ablation with fixed r = 2 during training (does variable depth matter?), test-time depth curve r = 1, 2, 4, 8. Needs a per-loop KV cache in the generator and `r` as an evaluator option.
- **If NO-GO:** pre-registered fallback: data quantity curve (10k / 25k / 50k conversations) on plain SFT.
- Free extra: base ↔ SFT weight interpolation, with the coefficient chosen on dev only.
- Same GPU type for all final runs, control included.

### Phase 5: Evaluation and analysis
- IFEval on the test split **once**, four benchmarks, L2 CE (own script), test-split held-out loss, prompt set scored blind by two people (agreement reported), paired bootstrap, FLOPs per result.
- Failure cases by instruction type; the test-time depth curve if the loop ran.
- Parameters reported as trainable / total / deployed / active per token (for r = 1, 2, 4).

### Phase 6: Report and artifacts
- `templates/REPORT.md`, `templates/result.json`, full ledger (failed pilots included), plots with underlying data, checkpoints with SHA256 and base hash, template/mask specification, exact commands, chat inference command, short demo with fixed prompts.

---

## 3. Work areas (no fixed roles)

Nobody has a fixed role: each member works on what they choose. The work falls into four areas, listed so that nothing is left unowned; a member who takes an item writes their name next to it in the checklist.

1. **Data:** dataset pinning, splits, `prepare`, decontamination and provenance report, token statistics (1A–1B).
2. **Training:** control run, then `loop_model.py`, `--loop`, serialization (1C–1D, 2, 3).
3. **Evaluation:** IFEval dev/test split, base eval, L2 and test-loss scripts, bootstrap, benchmarks, KV cache and `r` option if GO (1A, off-path items, 4, 5).
4. **Human evaluation and report:** prompt set and rubric (before training), blind scoring, failure analysis, ledger, report (1C, 5, 6).

Everyone reviews `sft/chat.py` and its test: the riskiest piece, and already written.

## 4. Main risks

- A silent mask/shift bug that trains on the wrong tokens (mitigated by tests, still needs human review).
- **The gate may never open in the pilot.** One optimizer step holds at most 16,384 × 4 = 65,536 padded tokens (`sft/train.py` defaults), so ~50M non-padding tokens is at least ~760 steps. Adam changes each parameter by about the learning rate per step, so with lr 6e-5 the gate would stay near |g| ≲ 0.05 [ours, an order-of-magnitude bound]. A NO-GO could then measure the learning-rate setting, not the hypothesis. Mitigation: pre-registered gate gain, gate-norm logging, and the "no information" outcome.
- Looping may not help: the paper adapts with roughly 25B–132B tokens, we have tens of millions [ours, from the dataset size, to be measured in 1B], and masked SFT gives gradient only on assistant tokens. In its Sec. 4.4, training directly on its SFT-style mixture gave a recurrent model worse than the non-recurrent one, and a 26B-token FineWeb-Edu "healing" phase fixed this. This is why the pilot has a pre-registered NO-GO.
- Small absolute IFEval scores and a noisy metric: effects can fall within the CI; a 2-point retention threshold is near the noise of ARC-Challenge.
- Near duplicates are only removed by exact hash, and decontamination checks user turns only; declare both limits (or add MinHash).
- No instructor GPU-hour budget; the team's own cap is set in 1C from measured throughput and IFEval time, and every long run stays inside it. Without FlashAttention the generator recomputes the whole prefix and IFEval becomes much slower (see 0.1). On CUDA every answer costs up to 1280 tokens regardless of stopping.

---

## 5. Progress checklist

Update by hand; tick only what is actually done and, for runs, recorded in the ledger.

**Phase 0: Decisions and environment**
- [x] 0.1 Machine decided: cloud only, now on Modal's A10G GPUs within the free credits, then Vast.ai
- [x] 0.1 On Modal: driver, torch/CUDA, flash-attn and liger versions, free VRAM recorded (`run.json` of `e0_pilot`)
- [ ] 0.1 Departure from the 3090 disclosed in the report
- [x] 0.2 `check_starter.py`, `verify_artifacts.py --checkpoints none` pass
- [x] 0.2 Environment installed (`requirements.txt`, `requirements-eval.txt`, `requirements-sft.txt`), CPU tests pass
- [x] 0.3 50B checkpoint downloaded, hash verified
- [x] IFEval dev/test split allowed (`TRACKS.md:63-65`)
- [x] Looping treated as allowed (team decision from `PROTOCOL.md:36`, `INSTRUCTOR.md:41`)
- [x] No instructor GPU-hour budget: the team sets its own cap (decided in 1C, after measurements)

**Phase 1: Plain SFT control**
- [x] SFT package written (`sft/`: chat, data, prepare, train, generation, ifeval, sample) *(not yet run)*
- [x] 1A Dataset and IFEval revisions pinned (smoltalk `5feaf2fd…`, IFEval `966cd895…`)
- [x] 1A Test split added to `prepare` (before `prepare` runs): dev 2% / test 2%
- [x] 1A IFEval dev/test subset option; launchers score dev only (`sft/ifeval_split.json`: 270 dev / 271 test, seed 1337)
- [ ] 1A (optional) MinHash near-duplicate removal, or limit declared
- [x] 1A Overfit test (`e0_overfit`)
- [x] 1A `run.json` extended with hardware/software details
- [x] 1B `sft.prepare` run, `manifest.json` read: 48,022 / 986 / 992 train / dev / test conversations, 61.6M train tokens (54.3M assistant)
- [x] 1B Provenance recorded: dataset name and pinned revision in the recipe and `manifest.json`. The license and generator of `everyday-conversations` are not looked up (team decision, 13 Dec 2026): no course document asks for them for SFT data
- [ ] 1B Token budget decided from real counts
- [x] 1B Chat-token embeddings measured (`experiments/chat_token_norms.py`, `experiments/end_token_check.py`). In the 50B the eight unused special tokens have nearly the same output row (pairwise cosine 0.999) and untrained PLE rows (norm about 0.68, median of ordinary tokens 14.2). `<|assistant_end|>` is the top prediction at 0% of the 2,999 dev answer ends for the 50B and at 26% after the 20 steps of `e0_pilot`, where no other special token is ever on top
- [x] 1B Embedding-init decision (13 Dec 2026): **keep the original 50B rows**, no re-initialisation. Confirmed by the LR sweep: after 150 steps the end-of-answer token is on top at 82-91% of dev answer ends, up from 26% in the pilot
- [x] 1C `e0_pilot` (20 steps) done: about 21k input tok/s on an A10G, 17.6 GiB allocated
- [x] 1C Periodic `latest.pt` and `--resume` in `sft/train.py`, checked on CPU and on the GPU
- [x] 1C LR mini-sweep done (dev loss only). AdamW 2e-5, 6e-5, 1.8e-4, 5.4e-4 gave dev loss 1.6218, 1.5440, 1.4840, 1.4822 and L2 loss 2.8431, 2.8997, 3.0258, 3.3263. All four runs are done. Dev loss alone would pick 5.4e-4 by 0.0018, a near-tie; we prefer 1.8e-4 because of the L2 loss, a tie-break decided **after** seeing these numbers (to be disclosed in the pre-registration)
- [x] 1C Learning rate fixed at **AdamW 6e-5 / Muon 8e-5** by a retention check (1.8e-4 lost 3.24 points on ARC-Easy, 6e-5 lost 1.89), rule written before its results (`experiments/e0_lr_retention.sh`): use 1.8e-4 if no benchmark of its 150-step checkpoint drops by more than 2 points from the base; otherwise the same check on 6e-5; if both fail, stop and discuss. 150 steps are far fewer than the 1,018 of the control, so passing is no guarantee for the full run
- [ ] 1C Team GPU-hour cap written down
- [ ] 1C Pre-registration shared with the team for comments (`experiments/PROPOSAL.md`, human-evaluation prompts in `sft/prompts/human_eval.jsonl`); no formal approval needed (decision of 13 Dec 2026), frozen when the control is launched
- [x] 1D `e0_sft_s1337` trained and evaluated on dev: both Part A conditions fail on dev (IFEval strict 5.2% against 21.9%; ARC-Easy -2.31 points). The team must decide how to continue before any looped run, because a floor score of 5% leaves little room to measure the loop on IFEval
- [x] 1D Second plain SFT run with constraint examples in our own words (`e2_constraints_s1337`, Amendment 1 of `experiments/PROPOSAL.md`): **negative**, IFEval dev 6.7%, ARC-Easy -4.04; the model learns our wording and does not transfer it. The control stays `e0_sft_s1337`. SmolTalk's constraint subset is not used: it copies IFEval's wording (TRACKS:63)
- [x] 1D Interpolation and last plain SFT run (Amendment 2): both fail on dev, so Part A is negative and the control stays `e0_sft_s1337`. Varied wording does transfer (IFEval 9.3%, +4.1 over the control); interpolation recovers ARC-Easy only
- [x] 1D Exploratory run on Smol-SmolTalk (`e4_smol_smoltalk_s1337`, Amendment 3): negative, IFEval dev 7.8%, ARC-Easy -2.53
- [x] Off-path: raw-prompt code option written (`sft.ifeval --prompt-format raw`; base eval script scores both); run on the base: 21.9% strict in chat format, 11.1% raw. The chat score is inflated by answers that repeat the prompt (140/270), so the pre-registration must fix which base format is compared
- [x] Off-path: base evaluation, chat template and raw prompt, time measured (0.49 GPU-hours on an A10). The strict `cached == uncached` test does not pass: answers differ after near-ties, which we read as BF16 rounding; repeating the IFEval run moves the score by 0.7 points
- [x] Off-path: `e0_base` ledger row
- [x] Off-path: own L2 CE script (`sft/evaluate_l2.py`, batch 20 like the reference)
- [x] Off-path: base L2 CE re-measured: 2.7995 (course reference 2.7997)
- [x] Off-path: dev/test held-out loss evaluator with per-conversation rows (`sft/heldout_loss.py`) *(not yet run)*
- [x] Off-path: early stop in the cached generator; cached vs uncached check written (`sft/check_generation.py`, in both E0 scripts)
- [x] Off-path: cached vs uncached check run on the GPU for the base model: not identical (13/32), differences only at near-ties. Scoring the base twice moves IFEval dev strict from 21.9% to 21.1%, so the pre-registration replaces the identity requirement with this measured noise

**Phase 2: Looped model (code)**
- [x] 2.1 `loop_model.py` written by Cihan on branch `loop-sft`, gain 10; GPU smoke test passed (`e1_smoke_r4`)
- [ ] 2.2 Test: gate = 0 equals base for any r
- [ ] 2.2 Tests: gradients at g ≠ 0, causality, parameter count, separate r RNG
- [ ] 2.3 `sft/train.py --loop` (strict=False check, r distribution, curriculum, gate-norm logging)
- [ ] 2.4 Looped checkpoint loading and `r` option in the evaluators
- [ ] 2.5 Held-out dev loss at fixed r = 1, 2, 4
- [ ] 2.x 20-step smoke run

**Phase 3: Loop pilot**
- [x] Control vs loop, seed 1337 only: gain 10 (`e1_loop_s1337`) gives no information, gain 100 (`e5_loop_smol_s1337`) is NO-GO; seed 1338 not run, as the rule says
- [x] Gate norm checked: 0.0089 and 0.0124
- [x] Untrained-loop reference on the control: dev loss 1.84 at r = 2, 4.28 at r = 4
- [x] GO / NO-GO / no-information decision recorded (Amendment 4)

**Phase 4: Final runs**
- [ ] (GO) Looped SFT final runs
- [ ] (GO) Fixed r = 2 ablation
- [ ] (GO) Per-loop KV cache and `r` option in the generator
- [ ] (NO-GO) Fallback runs (data quantity curve)
- [ ] Base ↔ SFT interpolation (coefficient chosen on dev)

**Phase 5: Evaluation and analysis**
- [ ] IFEval on the test split, once
- [ ] Four benchmarks and L2 CE
- [ ] Test-split held-out loss
- [ ] Prompt set scored blind by two people
- [x] Paired bootstrap script (`sft/compare.py`: IFEval prompt/instruction level, per-conversation loss) *(not yet run)*
- [ ] Paired bootstrap results, FLOPs, failure cases
- [ ] Test-time depth curve (if GO)

**Phase 6: Report and artifacts**
- [ ] `REPORT.md` and `result.json`
- [ ] Ledger complete (failed pilots included)
- [ ] Checkpoints with SHA256 and base hash, template/mask spec, inference command
- [ ] Plots with underlying data
- [ ] Demo prepared
