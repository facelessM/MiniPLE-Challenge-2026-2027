# MiniPLE Challenge: Track E

**Instruction tuning a 146M-parameter language model** · Final project of Foundations of Data Science, Sapienza Università di Roma, 2026/2027 · team *A wild Gengar Appears!*

Track E asks whether supervised fine-tuning (SFT) can turn the supplied 50B-token
MiniPLE base model into a model that follows instructions, and what it costs the
model's base abilities. This repository starts from the course starter at commit
[`99aa2da`](https://github.com/spindro/miniple-challenge/tree/99aa2da) with its full
history, so every change we make shows as a diff against it. The course handout is
kept unchanged in [ASSIGNMENT.md](ASSIGNMENT.md).

| Experiment | What it tests | Status |
|---|---|---|
| E0 · base | The untuned 50B model on our evaluation | Code ready, not run yet |
| E0 · plain SFT | Full fine-tuning on general chat data; the control for every later experiment | Code ready, not run yet |

The [experiment ledger](experiments/LEDGER.md) records every run, including failed
pilots, with its command, seed, tokens, GPU time and result.

## Team

| Name | Student ID | Email |
|---|---|---|
| Özgür Cihan Karahan | 2233702 | karahan.2233702@studenti.uniroma1.it |
| Gabriele Fiacconi | 2060444 | fiacconi.2060444@studenti.uniroma1.it |
| Musa Alasgarov | 2242081 | alasgarov.2242081@studenti.uniroma1.it |
| Baran Berkay Hökelek | 2243542 | hokelek.2243542@studenti.uniroma1.it |

## Experiment 0: plain SFT

E0 fine-tunes every weight of the 50B model on general chat data and measures what
changes. Any later idea has to beat this run under the same data, tokens and
evaluation, so E0 has to be simple and well measured before anything else is added.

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

## Run Experiment 0

```bash
python -m sft.prepare --recipe sft/recipes/e0_smoltalk.json     # once; writes data/sft/e0_smoltalk
bash experiments/e0_base_eval.sh                                  # untuned base model
RUN=runs/e0_pilot bash experiments/e0_plain_sft.sh --max-steps 20 # memory and speed check
SEED=1337 bash experiments/e0_plain_sft.sh                        # full run and its evaluation
SEED=1337 bash experiments/e0_compare.sh                          # base vs SFT, paired, on dev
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
| `experiments/` | One launch script per experiment, and the ledger |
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
- (CUDA only, skipped on CPU) the early stop keeps every token before the stop.
