# MiniPLE Challenge: Track E

**Instruction tuning a 146M-parameter language model** · Final project of Foundations of Data Science, Sapienza Università di Roma, 2026/2027 · team *A wild Gengar Appears!*

Track E asks whether supervised fine-tuning (SFT) can turn the supplied 50B-token
MiniPLE base model into a model that follows instructions, and what it costs the
model's base abilities. This repository starts from the course starter at commit
[`99aa2da`](https://github.com/spindro/miniple-challenge/tree/99aa2da) with its full
history, so every change we make shows as a diff against it. The course handout is
kept unchanged in [ASSIGNMENT.md](ASSIGNMENT.md).

## Result in brief

SFT makes the model a far better assistant for people, but it does not make it obey
checkable constraints, and the base model's IFEval score comes mostly from repeating the
prompt. The Modal exploration runs have one seed (1337) and are preliminary; the final pair
(control and `e3`) was repeated on an RTX 3090 with two seeds.

- **Plain SFT fails both pre-registered conditions.** IFEval test strict 6.3% against the
  base's 20.3% (−14.0 points, 95% CI −19.2 to −9.2), and ARC-Easy −2.31 points.
- **The base passes by copying.** 44 of its 55 correct test answers repeat the prompt;
  after SFT, 1 of 17.
- **Blind human raters prefer SFT.** 1.01 against 0.12 on a 0 to 2 scale (+0.89, CI +0.69
  to +1.09), agreement 80.6%, Cohen's kappa 0.63, SFT ahead in all six prompt categories.
- **Constraints written in many wordings are the one change that held on test:** 12.5%,
  +6.3 over plain SFT (CI +2.6 to +10.0). Still below the base, and ARC-Easy −4.12.
- **Looped SFT (Part B) and preference pairs (Part C) did not help.** The loop's gate
  barely opened; the pairs were not learned and the model picked up the shortcut "an
  edited answer is better".
- **The final runs hold on the course's RTX 3090.** Base, control and `e3` retrained and
  scored again on one RTX 3090 (Amendment 7): `e3` 12.5% against the control's 5.2%, +7.4
  (CI +3.3 to +11.4). The submitted model in [result.json](result.json) is this 3090 run,
  `e3_constraints_s1337_3090`. With a second training seed the gain is +4.8 (CI +0.7 to +8.9).

| Experiment | What it tests | IFEval test strict | Outcome |
|---|---|---|---|
| Base | The untuned 50B model | 20.3% | 44 of 55 correct answers copy the prompt |
| `e0_sft_s1337` | Plain SFT on SmolTalk, the control | 6.3% | Part A fails |
| `e2_constraints_s1337` | + constraints in our own words, few wordings | 7.4% | Not distinguishable from the control |
| `e3_constraints_s1337` | + constraints in many wordings | 12.5% | Best trained model; +6.3 over the control |
| `e4_smol_smoltalk_s1337` | Smol-SmolTalk data | 9.2% | Forgets less, no clear IFEval gain |
| `interp_e0_sft_s1337_a0.25` | Weights averaged with the base | 15.9% | Retention back, copying back |
| `e1_loop_s1337`, `e5_loop_smol_s1337` | Layers 5–12 repeated, gated | (dev loss) | No information, then NO-GO |
| `e6_dpop_lr3x_s1337` | Preference pairs, DPO-Positive from `e3` | 12.9% | Pairs not learned; +0.4 over `e3` |

Exploration ran on Modal A10 and A10G GPUs (one A100 run for Part B's gate tests), about
11.6 GPU-hours in total, failed runs included. The final runs (base, control and `e3`) were then repeated on
one RTX 3090, as the course asks (Amendment 7): the same tokens, the same losses, and both main comparisons hold
(`e3` against the control +7.4 points on IFEval test, CI +3.3 to +11.4). A second training seed (Amendment 8)
gives +4.8 (CI +0.7 to +8.9). About 15.9 GPU-hours in all.

## Where to read more

| File | Contents |
|---|---|
| [experiments/PROPOSAL.md](experiments/PROPOSAL.md) | Pre-registration: hypotheses, criteria, and eight dated amendments |
| [experiments/LEDGER.md](experiments/LEDGER.md) | Every run, failed pilots included: command, commit, tokens, GPU-hours, result, decision |
| [experiments/PART_C.md](experiments/PART_C.md) | Design of Part C: diagnosis, preference pairs, related work |
| [result.json](result.json) | The course's machine-readable result |
| [evidence/](evidence/) | Raw outputs of the RTX 3090 runs: `run.json`, `metrics.jsonl`, evaluation JSON, logs |
| [report/](report/) | Report (LaTeX, CVPR style, `main.pdf`) and its figures |
| [report/presentation/Track_E_Presentation.pptx](report/presentation/Track_E_Presentation.pptx) | Class presentation (17 Dec 2026), with speaker notes |

### Submitted model

`e3_constraints_s1337_3090`, trained on one RTX 3090. `final.pt` is too large for Git and
is submitted through the course's artifact storage. Its SHA256 is
`ce42d2ec1b1559c9389a12121b6b620cd66ac90591c7d7a95ed97aada3389e11` (also in
[result.json](result.json)). To check it and answer the fixed demo prompts (greedy):

```bash
sha256sum runs/e3_constraints_s1337_3090/final.pt
python -m sft.sample --checkpoint runs/e3_constraints_s1337_3090/final.pt \
    --prompts sft/prompts/demo.jsonl --out runs/e3_constraints_s1337_3090/demo_answers.jsonl
```

The looped model of Part B is in `sft/loop_model.py`, with its options in `sft/train.py`
(`--loop-r`, `--loop-gain`, `--loop-layers`) and its tests in `tests/test_sft_loop.py`.

## Method

The control (E0) fine-tunes every weight of the 50B model on general chat data and
measures what changes. Every later experiment changes one thing against it, under the
same data, tokens and evaluation.

### Chat format

The tokenizer already contains chat tokens. A conversation becomes one row:

```
<|bos|><|user_start|>What is 2 + 2?<|user_end|><|assistant_start|>It is 4.<|assistant_end|>
```

Only the assistant's words and its `<|assistant_end|>` carry loss. The model learns
what to answer and when to stop, not how to write the user's side. There is no system
role, so a system message is joined to the first user turn. Generation uses the same
code to build its prompt, and a test checks that the generation prompt is exactly the
prefix the model saw in training ([sft/chat.py](sft/chat.py)).

### Data

The recipe [sft/recipes/e0_smoltalk.json](sft/recipes/e0_smoltalk.json) takes about
50,000 conversations from [SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smoltalk):
48,000 from `smol-magpie-ultra` and up to 2,000 from `everyday-conversations`. We leave
out `smol-constraints`, which is written in the style of IFEval, our instruction-following
evaluation.
`sft/add_constraints.py` builds a variant of that dataset whose constraints are written by us
and share no 5 consecutive words with IFEval (experiment 2, `experiments/e2_constraints_sft.sh`).
With `--wording varied` each constraint has many wordings (experiment 3, `sft/constraint_wordings.py`).
[sft/recipes/e4_smol_smoltalk.json](sft/recipes/e4_smol_smoltalk.json) uses Smol-SmolTalk, made for small models, and
also rejects our benchmark questions and held-out conversations (experiment 4, `sft/leakage.py`).

[sft/prepare.py](sft/prepare.py) applies these rules and counts every drop in
`manifest.json`:

- conversations with a broken role order, an empty turn, or text containing a chat
  token string are dropped;
- exact duplicates are dropped across subsets, after ignoring case and spacing;
- any conversation whose user turns share a 13-word sequence with an IFEval prompt is
  dropped;
- train, dev (2%) and test (2%) are split by a hash of the conversation, before
  tokenization; dev guides decisions, test is kept for the final held-out loss;
- conversations longer than 2,048 tokens are dropped, never truncated, so no answer
  loses its end token.

The selection depends only on hashes, so the same recipe gives the same data on any
machine. The recipe pins the SmolTalk and IFEval dataset revisions.

### Training

[sft/train.py](sft/train.py) loads only the model weights of the 50B checkpoint, after
checking its SHA256. The optimizer and schedule start fresh, as the Track E brief
requires.

- **Optimizer:** the course's Muon + AdamW split with a new state. Starting peak rates
  are a tenth of pretraining: Muon 8e-5, AdamW 6e-5. No weight decay.
- **Schedule:** 3% linear warmup, then linear decay to zero, one epoch.
- **Batches:** whole conversations of similar length, padded on the right, up to 16,384
  padded tokens per microbatch and 4 microbatches per step. Conversations are never
  packed together, so attention never crosses from one into another.
- **Loss:** the mean over every assistant token in the optimizer step, however those
  tokens are spread over microbatches. A long answer counts for its tokens, not as one
  example.
- **Accounting:** the run logs input tokens without padding, padded tokens and
  assistant (loss) tokens separately. The 49,999,872,000 pretraining tokens the base
  model inherits are reported apart from these.

### Evaluation

| Measure | Tool | Role |
|---|---|---|
| IFEval, prompt-level strict accuracy (dev 270 / test 271 of 541 prompts) | [sft/ifeval.py](sft/ifeval.py) | Instruction following, main metric |
| IFEval instruction-level and loose accuracy | same | Reported next to it |
| HellaSwag, PIQA, ARC-Easy, ARC-Challenge | [scripts/evaluate.py](scripts/evaluate.py) (course) | Retention of base skills |
| Dev assistant loss | [sft/train.py](sft/train.py) | Training health; logged for the base model at step 0 |
| Held-out assistant loss, dev or test, per conversation | [sft/heldout_loss.py](sft/heldout_loss.py) | Same loss as training, with per-conversation rows for paired comparisons |
| Frozen L2 validation CE (course protocol, batch 20) | [sft/evaluate_l2.py](sft/evaluate_l2.py) | What fine-tuning costs on ordinary web text |
| Paired bootstrap 95% intervals, B − A | [sft/compare.py](sft/compare.py) | Differences in IFEval and held-out loss between two checkpoints |
| Cached vs plain generation | [sft/check_generation.py](sft/check_generation.py) | Read before trusting IFEval numbers: differences must come only from near-ties (see `experiments/PROPOSAL.md`) |
| 12 fixed prompts | [sft/sample.py](sft/sample.py) | Examples for the report, not a score |
| 36 fixed prompts, scored blind by two people | [sft/prompts/human_eval.jsonl](sft/prompts/human_eval.jsonl) | Instruction following beyond IFEval |

IFEval's task, prompts and scoring come unchanged from the pinned lm-evaluation-harness.
Our adapter only sends each prompt as one user turn, decodes greedily as the task asks
and cuts the answer at `<|assistant_end|>`. The base model is evaluated the same way,
and also with `--prompt-format raw` (`<|bos|>` and the plain prompt, as in pretraining),
because it never saw the chat tokens; both base numbers are reported under their own names.
The 541 prompts are split once into a development half (270) and a test half (271) by
[sft/ifeval_split.py](sft/ifeval_split.py); the frozen split, with its dataset revision
and per-instruction-type counts, is [sft/ifeval_split.json](sft/ifeval_split.json).
Every decision uses dev (`--split dev`); the test half is scored once, for the final
report, and `sft.ifeval` refuses to overwrite a test result. All 541 prompts are still
used for the overlap check in the data.

On CUDA, answers come from the course's cached generator, which now stops once the
answer has ended (checked every 32 tokens) instead of always producing the task's
1,280 tokens; the tokens up to the stop are unchanged. `sft.check_generation` compares
it with full recomputation on the demo prompts and 20 IFEval dev prompts and records,
for any difference, the reference logit gap at the first differing token (a gap near
BF16 rounding of the logits points to a near-tie, a large one to a bug).

`sft.compare ifeval A_samples.jsonl B_samples.jsonl` and `sft.compare loss
A_conversations.jsonl B_conversations.jsonl` refuse files that do not hold the same
items, resample prompts (with their instructions) or conversations (with their tokens)
10,000 times with seed 1337, and report B − A with a percentile 95% interval.

## Setup

On Linux or WSL2 with Python 3.12 and an NVIDIA GPU, from the repository root:

```bash
bash scripts/install.sh
source .venv/bin/activate
pip install -r requirements-eval.txt -r requirements-sft.txt

python scripts/download_checkpoints.py --checkpoint 50b
python scripts/verify_artifacts.py --checkpoints 50b
python -m unittest discover -s tests -v
```

The 3B pretraining corpus is not needed for Track E. The first IFEval run downloads a
small NLTK tokenizer (`punkt_tab`) that the task's scoring uses.

## Run the experiments

```bash
python -m sft.prepare --recipe sft/recipes/e0_smoltalk.json     # once; writes data/sft/e0_smoltalk
bash experiments/e0_base_eval.sh                                  # untuned base model
RUN=runs/e0_pilot bash experiments/e0_plain_sft.sh --max-steps 20 # memory and speed check
SEED=1337 bash experiments/e0_plain_sft.sh                        # full run and its evaluation
SEED=1337 bash experiments/e0_compare.sh                          # base vs SFT, paired, on dev

# Part A recipes (data built with sft.add_constraints / sft.prepare, see each script's header)
SEED=1337 bash experiments/e2_constraints_sft.sh
SEED=1337 bash experiments/e3_constraints_sft.sh
SEED=1337 bash experiments/e4_smol_smoltalk_sft.sh
TUNED=e0_sft_s1337 bash experiments/e0_interpolate.sh

# Part B: looped SFT (gain 10 on SmolTalk; gain 100 on Smol-SmolTalk)
SEED=1337 bash experiments/e1_loop_sft.sh
GAIN=100 SEED=1337 bash experiments/e5_loop_smol_sft.sh

# Part C: pairs, DPO-Positive from e3, then the retention merge
bash experiments/e6_dpop.sh
TUNED=e6_dpop_lr3x_s1337 bash experiments/e6_merge.sh

# Test split, once, and the human-evaluation scores
bash experiments/final_test.sh

# Final runs on one RTX 3090 (Amendments 7 and 8), after cloud_setup/setup_vast.sh
bash experiments/final_3090.sh 2>&1 | tee -a runs/final_3090.log
bash experiments/seed2_3090.sh 2>&1 | tee -a runs/seed2_3090.log
python experiments/score_human_eval.py runs/human_eval/scorer_1.xlsx runs/human_eval/scorer_2.xlsx \
    --key runs/human_eval/key.json --out runs/human_eval/summary.json
```

The trainer saves its full state to `latest.pt` every 100 steps (`--save-every N`). Add
`--resume` to any of the training commands above and, after an interruption, run the same
command again: it continues from `latest.pt`, refuses changed settings or data, and
records the repeated steps in `metrics.jsonl` and `summary.json`. At most the steps since
the last save are lost. `latest.pt` is deleted once the run is complete.

Each run writes to its own directory under `runs/`, which the trainer refuses to
reuse: `run.json` (settings, code revision, hashes, environment), `metrics.jsonl`,
`final.pt`, `summary.json`, then `generation_check.json`, `ifeval_dev.json` with its
per-prompt answers, `heldout_dev.json` with its per-conversation rows, `l2.json`,
`benchmarks.json` and `demo_answers.jsonl`. `runs/e0_base` also holds the raw-prompt
IFEval and generation check. `e0_compare.sh` writes the paired base-versus-SFT
differences to `runs/compare/e0_base_vs_sft_s<SEED>/`: IFEval in the chat format, IFEval
against the base model's raw-prompt score, and held-out assistant loss. Data and runs
stay out of Git.

## Code layout

| Path | Contents |
|---|---|
| `sft/chat.py` | Chat format, loss mask, generation prompt |
| `sft/prepare.py` | Data recipe: filtering, deduplication, IFEval overlap check, split, tokenization |
| `sft/data.py` | On-disk format, length-grouped batches, the one-token shift |
| `sft/train.py` | Fine-tuning loop, dev evaluation, checkpoint |
| `sft/generation.py` | Greedy generation, chat or raw prompt (cached with early stop on CUDA, plain on CPU) |
| `sft/ifeval.py`, `sft/sample.py` | IFEval adapter and fixed-prompt answers |
| `sft/heldout_loss.py`, `sft/evaluate_l2.py` | Held-out assistant loss (dev/test); frozen L2 validation CE |
| `sft/compare.py`, `sft/check_generation.py` | Paired bootstrap; cached vs plain generation check |
| `inference.py` | Course generator; we added an optional early stop (`stop_ids`), off by default |
| `sft/ifeval_split.py`, `sft/ifeval_split.json` | The frozen IFEval dev/test split |
| `sft/add_constraints.py`, `sft/constraint_wordings.py` | Constraint examples in our own words (experiments 2 and 3) |
| `sft/leakage.py`, `sft/interpolate.py` | Benchmark and held-out overlap checks; weight averaging with the base |
| `sft/loop_model.py` | Part B: gated recurrent block over layers 5–12, recurrence schedule |
| `sft/make_pairs.py`, `sft/dpo.py`, `sft/merge_deltas.py` | Part C: preference pairs, DPO-Positive trainer, retention merge |
| `sft/ifeval_diagnose.py` | IFEval failures by instruction type, unrequested formats, prompt copies |
| `report/` | Report, figures and the class presentation |
| `experiments/` | One launch script per experiment, and the ledger |
| `cloud_setup/` | Modal (exploration) and Vast.ai RTX 3090 (final runs) setup |
| `tests/test_sft_*.py` | CPU checks: masks, shift, padding, accumulation, a short full run |
| everything else | The course starter, unchanged apart from the moved handout and `inference.py` |

## Checks

`python -m unittest discover -s tests` runs the course tests and ours on a CPU. Ours
check that:

- only assistant tokens and their end token carry loss, and the generation prompt
  matches the training prefix;
- the reported loss equals cross-entropy computed from full logits;
- padding a conversation next to a longer one does not change its loss;
- token-weighted gradient accumulation gives the same gradients as one large batch;
- an interrupted and resumed run ends with exactly the same weights as an unbroken one;
- a short run on a tiny model lowers dev loss and writes a checkpoint the course
  evaluation code can load;
- per-conversation held-out losses add up to the trainer's dev loss, and a test result
  is never overwritten;
- the L2 script gives the course evaluator's loss on the frozen stream and records the
  checkpoint's lineage;
- the raw prompt carries no chat tokens, and answers end at every stop token;
- the bootstrap gives zero for identical results, weights instructions and tokens
  correctly, and refuses unpaired files;
- (CUDA only, skipped on CPU) the early stop keeps every token before the stop;
- every preference pair is valid under two ways of counting, kinds are even and the
  preferred answer is the longer one in half the pairs;
- the DPO log-probabilities equal those from the model's own logits, the loss is log 2
  at the reference, and a short run learns its pairs;
- the retention merge gives back the tuned model at a = 1 and checks the lineage of all
  three checkpoints;
- with the gate closed the looped model gives the base model's outputs for every r, only
  the gate is new, and the looped model stays causal.
