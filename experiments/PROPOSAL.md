# Track E pre-registration

**Status: Part A is frozen (13 Dec 2026, launch of `e0_sft_s1337`). Part B is frozen (14 Dec 2026, launch of `e1_loop_s1337`).** The team is asked whether the plan looks fine; we do not wait for
a formal approval from everyone. Items marked **[team]** are proposals that stand as written unless
someone objects. Part A is frozen by the commit used to launch the control run `e0_sft_s1337`, Part B by
the commit used for the first looped run. After that, a part changes only with a dated amendment at the
end of this file.

- **Team:** "A wild Gengar Appears!": Özgür Cihan Karahan, Gabriele Fiacconi, Musa Alasgarov,
  Baran Berkay Hökelek
- **Track:** E, instruction tuning of the 50B base model
- **Research question:** does SFT make the 146M model follow verifiable instructions better, and does
  repeating ("looping") layers 5-12 during SFT improve on plain SFT?

## What we already knew when writing this

The protocol asks for decisions made before the results. These numbers were already known, so they are
listed here rather than presented as predictions (details in `experiments/LEDGER.md`):

- Base model: IFEval dev strict 21.9% in chat format and 11.1% raw; HellaSwag 39.10, PIQA 67.63,
  ARC-Easy 58.16, ARC-Challenge 27.90; L2 loss 2.7995.
- Learning-rate sweep, 150 steps each: dev loss 1.6218, 1.5440, 1.4840, 1.4822 for AdamW 2e-5, 6e-5,
  1.8e-4, 5.4e-4. The plan said to choose on dev loss only. That gave a near-tie between the two highest
  rates, so we looked at the L2 loss and then added a benchmark check. The rule of that check was
  committed before its scores existed (commit 8fcce7a): 1.8e-4 failed, 6e-5 passed.
- After 150 steps at 6e-5, ARC-Easy is already 1.89 points below the base, close to the 2-point limit.
- Scoring the base on IFEval dev a second time gave 21.1%.
- No IFEval score of any fine-tuned model, and no IFEval test score of any model, has been computed.

# Part A: plain SFT against the base model

**Hypothesis.** SFT on general chat data teaches the model to answer an instruction instead of
continuing the text, so verifiable instruction following improves without losing much knowledge.

**Success criterion.** Both conditions must hold:

1. IFEval prompt-level strict accuracy on our frozen **test** split (271 prompts) is higher than the
   base model's: the lower bound of the paired-bootstrap 95% CI of (SFT - base) is above 0.
2. None of HellaSwag `acc_norm`, PIQA `acc`, ARC-Easy `acc`, ARC-Challenge `acc_norm` drops by more than
   2 points from the base.

**Which base score is compared [team].** The base in the **same chat format** as the SFT model. This is
the stricter choice: its score is inflated, because 140 of the 270 dev answers repeat the prompt, and a
copied prompt passes checks such as keyword existence or title. The raw-prompt score and the accuracy by
instruction type are reported next to it. They do not decide the outcome.

**What would reject it.**

- Condition 1 fails: the model learned the chat format, not the instructions.
- Condition 2 fails: instruction following was bought with knowledge. The run is reported as failing the
  criterion, whatever its IFEval score. The limit is not relaxed.

**Smallest detectable difference.** If SFT and base disagree on 25% of the test prompts (an assumption),
the paired standard error is about sqrt(0.25 / 271) = 3.0 points, so gains below about 6 points will
probably not be distinguishable from zero.

## Setup

| Item | Value |
|---|---|
| Start | `baselines/50b/final_l3_mix.pt`, SHA256 `957249a4...a7898`; inherited budget 49,999,872,000 tokens |
| Parameters | 146,496,016 total, all trainable, all deployed and active; no auxiliary parameters |
| Chat-token embeddings | original 50B rows, not re-initialised |
| Data | `HuggingFaceTB/smoltalk` at `5feaf2fd`: 48,000 smol-magpie-ultra + 2,000 everyday-conversations sampled for the recipe `sft/recipes/e0_smoltalk.json`; its IFEval-style constraint subset is excluded |
| Splits | by conversation, 48,022 train / 986 dev / 992 test; manifest SHA256 `6dd89ec5...e974` |
| Tokenizer, template, masks | frozen course tokenizer; `sft/chat.py`; loss on assistant tokens only |
| **Token budget [team]** | one epoch: 61,618,764 input tokens, 54,323,681 of them assistant tokens; 1,018 steps |
| Optimizer | fresh Muon + AdamW, peak rates 8e-5 / 6e-5, 3% linear warmup, then linear decay to 0, no weight decay, gradient clipping 1.0 |
| Batch | 4 microbatches of at most 16,384 padded tokens |
| Dev evaluation | every 100 steps and at the end; the **final** checkpoint is used, with no early stopping |
| Seed | 1337 |
| GPU | one Modal A10G or A10 (24 GB), a disclosed departure from the RTX 3090; about 17.6 GiB allocated. Modal picks the card: `run.json` records it and the report states it for every training run. Speeds are compared only between equal cards |

Command: `SEED=1337 bash experiments/e0_plain_sft.sh --resume`

**IFEval protocol.** Dataset `966cd895`, split frozen in `sft/ifeval_split.json` (270 dev / 271 test).
Each prompt is one user turn; greedy decoding, at most 1,280 new tokens. Every decision uses dev. The
test split is scored once, in Phase 5.

**Numerical noise of the generator.** The plan asked for cached generation to be identical to full
recomputation. It is not: 13 of 32 chat answers match. The first difference is always at a near-tie
between two tokens (within 5 BF16 steps), and the same checkpoint can also answer differently in two runs. We therefore
replace the identity requirement with a measurement: scoring the base twice gave
21.9% and 21.1% (59 and 57 of 270 prompts). 195 answers were identical and 4 prompts changed outcome. This
run-to-run noise (0.7 points, one repetition; the card of the second run was not recorded, so it may include a change of GPU) is small next to the 3-point standard error above. It does
not rule out a small systematic difference between cached and full generation.

**If the control exceeds the 2-point limit.** It stays the Track E result and the control of Part B. As a
separate, secondary result we interpolate the weights, (1 - a) x base + a x SFT, for a in {0.25, 0.5,
0.75}, and take the a with the best IFEval dev score among those inside the limit. If none is inside,
we report that. This needs no further training.

**Limits declared in advance.**

- The benchmarks were used to choose the learning rate, and may be used to choose a. They are
  development measurements, not an untouched test.
- Only exact duplicates are removed; IFEval overlap is checked with 13-grams on user turns only.
- One seed is a preliminary result.

**Human evaluation [team].** Two members score base and SFT answers to a fixed prompt set, without
knowing which model wrote them and in random order. Proposed rubric, 0 to 2 for each item:

| | 0 | 1 | 2 |
|---|---|---|---|
| Follows the request | ignores or copies it | partly | fully |
| Correct | wrong or meaningless | minor errors | no errors |
| Readable and finished | repetitive or cut off | some problems | clear, ends by itself |

We report means, exact agreement and Cohen's kappa, overall and by category. The prompt set is
`sft/prompts/human_eval.jsonl`: 36 prompts, 6 in each of knowledge, explanation, text, practical,
reasoning and conversation. Each has a short reference for the scorers, which the model does not see.
Answers are greedy, at most 512 new tokens. The set is committed before the control is launched, and no
model has answered it yet.

The prompts were drafted with an AI assistant and are open to changes by the team until the launch. None
of them appears word for word, or shares 8 consecutive words, with the SFT data, IFEval or the 12 demo
prompts. Similar questions can still exist in the SFT data. The demo prompts are not scored, because the
base answers to them have already been seen.

# Part B: looped SFT against plain SFT

Frozen on 14 Dec 2026, before any looped result except a 12-step smoke test (`e1_smoke_r4`: memory, speed
and generation; dev loss after 12 steps was 1.7429 / 1.7428 / 1.7427 at r = 1 / 2 / 4). The control is
`e0_sft_s1337` and its data, as Amendment 2 decides.

**Hypothesis.** Repeating layers 5-12, with r sampled in 1..4 during SFT, lets the model use extra
computation and lowers the loss on held-out answers.

**Treatment.** Same data, batch order, budget, optimizer and seed as the control. The only change is the
loop, with a zero-initialised gate of 640 parameters (146,496,656 in total): with the gate closed the model is
the 50B model at every r. At each step r is drawn uniformly from 1..cap, and the cap grows from 1 to 4
over the first 25% of the steps. Gradients go through all passes. Activation checkpointing saves
memory and does not change the result. The comparison is matched in tokens, not in computation; FLOPs are reported next to every result.
The learning rate was tuned for the control only.

**Pilot.** Control and looped model, seeds 1337 and 1338, at the full budget of one epoch, in two stages. The looped
model is trained first with seed 1337. If it fails the GO rule with M = delta, the outcome is already
NO-GO, because M cannot be smaller, and the seed-1338 runs are not started. If Modal
assigns different cards to the runs, we report it.

| Outcome | Rule, on dev assistant loss |
|---|---|
| **GO** | for each seed: loss at r = 2 is lower than the control by more than M = max(gap between the two control seeds, delta), the lower bound of the paired per-conversation bootstrap 95% CI of the gain is above 0, **and** loss at r = 2 is lower than at r = 1 by more than M |
| **No information** | the gate did not open; a retry needs a new amendment |
| **NO-GO** | anything else: we stop, report the negative result and run the fallback |

- delta = 0.01 nats.
- Gate gain k = 10 (effective gate g = 10 x parameter). With a peak rate of 6e-5 decaying over about
  1,000 steps, a parameter moves by at most about 0.03, which would leave the loop almost switched off.
- The gate "did not open" if the mean of |g| is below 0.01 at the end.

**Untrained-loop reference.** The control with its block simply repeated (g = 1, `experiments/untrained_loop.py`) at
r = 2 and 4, on the same dev loss. It decides nothing.

**Final success, only after GO.** On the **test split of our SFT data** (992 conversations, scored once), the
assistant loss of the looped model at r = 2 is lower than the control's by more than delta, with the lower
bound of the paired-bootstrap 95% CI above 0 and losses averaged over seeds, and each benchmark stays within 2
points of the control. The draft used IFEval here. We changed it before any looped run, because the
control scores 5% on IFEval dev and a difference could hardly be seen. IFEval is still reported. A model that
lowers the loss but not IFEval does **not** show that looping helps instruction following.

**Fallback after NO-GO.** Data-quantity curve of plain SFT: 10,000 / 25,000 / all 48,022 conversations,
same recipe, seed 1337. The last point is the Part A run.

# Budget [team]

| Item | GPU-hours | Basis |
|---|---:|---|
| Already used | about 1.5 | ledger and billing |
| Part A control with its evaluation | about 1.3 | measured speed and base evaluation |
| Part B pilot: one more control, two looped runs | about 6 | looped training estimated at 1.7x the control |
| Final runs or fallback, test evaluation | about 6 | estimate |
| **Proposed cap** | **20** | about $26 at the measured $1.31 per hour |

Modal includes $30 of credits per month, and the spend limit stays at $0. Seeds beyond these and optional
extras are run only inside the cap. A run is stopped for a non-finite loss; a failed or stopped run stays
in the ledger.

# References

- McLeish, Geiping et al., "Teaching Pretrained Language Models to Think Deeper with Retrofitted
  Recurrence", arXiv:2511.07384
- IFEval: `google/IFEval`, scored through `lm_eval`; SmolTalk: `HuggingFaceTB/smoltalk`
- Plan and reasoning: `piano_E.md`; runs: `experiments/LEDGER.md`

# Amendments

## Amendment 1, 13 Dec 2026: a second plain SFT run with constraint examples

**Decided after seeing the control.** `e0_sft_s1337` fails both conditions of Part A on dev: IFEval strict
5.2% against 21.9% for the base, ARC-Easy -2.31 points. Its answers are fluent but ignore constraints. Part A
and that result stay as they are. This is a new experiment, not a repair of the old one.

**Hypothesis.** The control never saw a checkable constraint in training. If that is why it ignores them,
adding such examples raises IFEval.

**What changes.** Only the training text (`sft/add_constraints.py`, run `e2_constraints_s1337`). The
conversations and their order in the dataset are those of the control; about half of the user turns get one or two
constraints, and the answers satisfy them, either as they were or after a mechanical edit. Dev and test
splits, learning rates, seed, steps per epoch rule and evaluation are the same. The epoch is about 1.6%
longer in tokens, and batches differ slightly because they depend on conversation length.

**Why not SmolTalk's constraint subset.** It repeats the sentences with which IFEval states its
constraints, and `docs/TRACKS.md` keeps evaluation templates out of the tuning data. Our constraint sentences
are written by us and share no 5 consecutive words with any IFEval prompt. The *kinds* of constraint do
overlap: 11 of the 25 IFEval types have a counterpart in our data. The other 14 are not taught
(`UNTAUGHT` in the script).

**Criteria, written before the run.**

1. Main: the two conditions of Part A, against the same base in chat format (21.9% on dev).
2. Effect of the data: IFEval dev strict is higher than the control's, with the lower bound of the paired 95%
   CI above 0.
3. Generalisation: instruction-level accuracy on taught and untaught types is reported separately. A gain
   only on taught types means that the model learned those constraints, not to follow constraints in general.

The change does not target knowledge, so we have no reason to expect a better ARC-Easy score: condition 2
of Part A may fail again. The IFEval test split stays unscored until Phase 5, where the base, the control
and this model are each scored once and all reported. If this model replaces the control in Part B, the
looped model is trained on the same data, and that choice is written here before the first looped run.

**Outcome, 14 Dec 2026.** Criteria 1 and 2 fail: IFEval dev 6.7% (base 21.9%, control 5.2%, gain over the control
not distinguishable from 0), ARC-Easy -4.04 points. Untaught types do not improve. The model did learn the
constraints in our wording, but mostly does not recognise the same constraint in other words. Numbers in
`experiments/LEDGER.md`. This run does not replace the control.

## Amendment 2, 14 Dec 2026: the last attempt at plain SFT, then the looped model

**Decided after seeing two negative runs.** This is the last change to the plain SFT recipe, whatever it gives.

**Step 1, no training.** The interpolation already pre-registered in Part A, on `e0_sft_s1337`
(`experiments/e0_interpolate.sh`), with its rule unchanged. A small a may score well on IFEval only because it
brings back the base's habit of repeating the prompt, so the number of copied prompts is reported next to
every score.

**Step 2, one training run, `e3_constraints_s1337`.** *Hypothesis:* experiment 2 failed because each
constraint had only three or four wordings. With many wordings the model should recognise the constraint itself.
*What changes from experiment 2* (`sft/add_constraints.py --wording varied`): the sentences come from
patterns with many expansions; they may follow the question on the same line; more answers are edited (60% of the
attempts instead of 40%); four more kinds are taught (no commas, postscript, emphasis, minimum number of
sentences). These changes are made together, so the run cannot say which of them matters. Everything else, dev and
test splits included, is the same. No sentence shares 5 consecutive words with an IFEval prompt, and formats that
exist only in IFEval (title in double angular brackets, placeholders, two responses, fixed answers, JSON)
are not taught.

**Criteria on dev.** The two conditions of Part A, against the same base. If only the benchmark limit fails, the
Part A interpolation rule is applied to this run too, as a secondary result.

**What we expect.** Condition 1 is hard to meet. 35 of the base's 59 correct dev answers repeat the prompt; the
other 131 prompts give 24 correct answers. We keep the comparison as frozen and report this next to it.

**Stopping rule.** If this run fails either condition, Part A is reported as negative and no other plain SFT
recipe is tried.

**Control of Part B.** If this run meets both conditions on dev, it becomes the control and the looped
model is trained on its data. Otherwise the control stays `e0_sft_s1337` with its data. An interpolated model is
never the control.

**Outcome, 14 Dec 2026.** *Step 1:* IFEval dev at a = 0.25 / 0.50 / 0.75 is 13.3% / 8.9% / 6.7%, with 56 / 17 / 4
copied prompts out of 270 (base 21.9%, 139). All three are inside the benchmark limit (ARC-Easy -0.08 / -0.59 / -1.85),
so the rule takes a = 0.25. It stays below the base. *Step 2:* the hypothesis about wording holds: the model
follows quotation marks on 20/20 and small letters on 15/20 unseen questions in an IFEval-style wording
(experiment 2: 11 and 6), and IFEval dev rises to 9.3%, +4.1 points over the control (95% CI +1.1 to +7.0). Both
conditions still fail: -12.6 points from the base (CI -18.5 to -6.7) and ARC-Easy -4.12. The stopping rule
applies: **Part A is negative on dev, no other plain SFT recipe is tried, and the control of Part B is
`e0_sft_s1337`.** Both conditions fail, so this run is not interpolated.

## Amendment 3, 14 Dec 2026: a declared exception to the stopping rule

Amendment 2 says that no other plain SFT recipe is tried. **We break that rule once, knowingly, and say so
in the report.** Part A stays negative on dev whatever this run gives, and the control of Part B does not change.

**Why.** Looking for the cause of the negative result we found a mistake in our choice of data, not a new idea
from the dev scores. The authors of SmolTalk made a separate subset, Smol-SmolTalk, for models under 1B parameters, and
`docs/READING.md` names it as a candidate. We had used the general version, which they tuned at 1.7B.

**What the diagnosis also showed.** The base's IFEval score is even less informative than written in Amendment 2. Counting
answers that contain at least half of the prompt's 8-word sequences anywhere, and not only at the start, 51 of the
base's 59 correct dev answers repeat the prompt. On the 60 prompts that the base does not repeat, base / control /
`e3_constraints_s1337` get 8 / 5 / 6 right: no measurable difference.

**What changes, in run `e4_smol_smoltalk_s1337`.** Only the training data: recipe `sft/recipes/e4_smol_smoltalk.json`, Smol-SmolTalk
at `f73fe857` without `smol-contraints` (82% of it shares 8 words with IFEval) and without `longalign`
(documents beyond our context). The other sources keep their proportions. 77,966 train conversations, 53,189,379
assistant tokens (control: 54,323,681). No constraints of our own are added. The data differ from the control less than
the name suggests: most loss tokens still come from Smol-Magpie-Ultra, in a shorter version (median answer 314 tokens against 383
overall in the control's data).

**Leakage.** IFEval is checked with 8-word sequences instead of 13. New checks reject conversations that contain a question of our
four benchmarks, or a user turn of the control's dev and test conversations (`sft/leakage.py`). The control's data
had no benchmark check: the same filter would remove 321 of its 48,022 conversations, and the matches we read were
common phrases, not benchmark questions.

**Criteria on dev, for this run only.** (1) The two conditions of Part A against the base. (2) IFEval strict higher than the control's,
lower bound of the paired 95% CI above 0. Copied prompts are reported. If only the benchmark limit fails, the interpolation
rule of Part A applies. The result is labelled exploratory. After it, plain SFT recipes are closed.

**Outcome, 14 Dec 2026.** Negative. IFEval dev 7.8%: -14.1 points from the base (95% CI -19.6 to -8.9) and +2.6 over the control
(CI -0.7 to +5.9), so both IFEval criteria fail; ARC-Easy -2.53 fails the benchmark limit. Both Part A conditions
fail, so this run is not interpolated. Plain SFT recipes are closed.

## Amendment 4, 14 Dec 2026: a looped run whose gate can open

**Decided while `e1_loop_s1337` was still running**, from its log at step 600 of 1,018: the mean effective gate is 0.008,
its growth is slowing down with the learning rate, and the dev loss is the same at r = 1, 2 and 4 (1.3973 / 1.3972 / 1.3971) and
in the control (1.3974). If it ends below 0.01 the outcome is "no information" by the rules of Part B: the extra passes
were never really used. That run is finished, evaluated and reported as planned.

**What changes, in run `e5_loop_smol_s1337`.** (1) The gate gain is larger. (2) The data are those of
`e4_smol_smoltalk_s1337`, which is the control: same data, order, seed, schedule and optimizer, so the loop is the only difference
between the two. Everything else is as in Part B.

**Choice of the gain, rule written before the tests.** Two tests of 150 steps, gain 100 and gain 300 (`e5_gate_g100`,
`e5_gate_g300`). We take the gain with the lower dev loss at r = 2; if they are within 0.002, the smaller gain.
If a test gives a non-finite loss or a dev loss at r = 1 more than 0.02 above the other's, it is discarded. This gives the looped arm two
settings tried, against four learning rates for the plain arm.

**Reading the result.** Same rule as Part B at r = 2 with M = delta = 0.01: better than the control, better than r = 1, lower
bound of the paired CI above 0, mean gate at least 0.01. The deadline is today, so there is one seed: the result is
**preliminary**, whatever it is, and the seed-1338 runs, the final success test and the data-quantity fallback are not run.

**Hardware.** The tests and this run use a faster card (Modal A100-40GB) to finish in time, while the control uses an A10. Speeds
are not compared.

**Outcome, 14 Dec 2026.** *`e1_loop_s1337` (gain 10):* mean gate 0.0089, so **no information**, as expected. Dev loss at r = 1 / 2 / 4 is
1.3714 / 1.3713 / 1.3712 (control 1.3714). *`e5_loop_smol_s1337` (gain 100):* the gate opened (mean 0.0124) and the result is
**NO-GO**. Dev loss at r = 2 is 1.3338, as in the control (difference -0.00003, 95% CI -0.0003 to +0.0003), and only 0.0004 below
r = 1 (CI 0.0002 to 0.0006), against a margin of 0.01. The mean gate peaked at 0.0186 at step 200 and then shrank, although the gain
allowed it to grow. One seed: preliminary. *Untrained loop (g = 1) on `e0_sft_s1337`:* 1.8368 at r = 2 and 4.2774 at r = 4.

## Amendment 5, 14 Dec 2026: what is scored on the test splits

**Written before any test score exists, after all dev scores of plain SFT.** `experiments/final_test.sh` scores once the
IFEval test split (271 prompts, chat format) and the test split of the control's data (992 conversations, assistant loss) for:
`e0_base`, `e0_sft_s1337`, `e2_constraints_s1337`, `e3_constraints_s1337`, `e4_smol_smoltalk_s1337` and
`interp_e0_sft_s1337_a0.25` (the a chosen on dev). All six are reported.

The Part A criterion is read on `e0_sft_s1337` against `e0_base`. The other comparisons with the base are secondary. The looped
models are not scored on test, because that comparison was planned only after GO.

**Copied prompts.** The split of correct answers into those that contain at least half of the prompt's 8-word sequences and those
that do not was found on dev, after the scores. On test it is computed with the same definition and reported as a check of that
observation. It decides nothing.

## Amendment 6, 15 Dec 2026: Part C, preference pairs that differ only in the constraint

**Status: frozen on 15 Dec 2026, before any Part C run.** Drafted on 14 Dec 2026 after all dev results of Parts A and B and before the Phase 5 test scores of Parts A/B; frozen after building `data/pairs/e6_pairs` (`train.jsonl` SHA256 `e9ea11be…d15d`, `dev.jsonl` SHA256 `2e515b2f…b97e`, 16,000 train / 600 dev pairs, `chosen_longer_share` 50.0% / 50.1%, `missing: {}`, recorded in `experiments/LEDGER.md`). Design and reasons: `experiments/PART_C.md`.

**Why a new part.** Amendment 2 closed plain SFT recipes; this is a different objective, trained on top of the
best SFT model, so it does not reopen them. Parts A and B and their outcomes do not change.

**Hypothesis.** SFT shows the model good answers but never that the same answer becomes wrong when the request
changes, so it learns to ignore constraints. Preference pairs that differ only in what the constraint asks for
teach the model to read it, and raise IFEval over `e3_constraints_s1337`.

**Treatment, run `e6_dpop_s1337`.**

- Start and reference: `e3_constraints_s1337` (checkpoint SHA256 `87fbe294…0436`).
- Pairs (`sft/make_pairs.py`, seed 1337): 16,000 train pairs from the train split of `data/sft/e0_smoltalk`
  and 600 dev pairs from its dev split, first user turn only, answers up to 1,024 tokens. The 16 constraint kinds of
  `e3`, drawn uniformly: 7 kinds of edit pairs (the edited answer against the original) and 9 kinds of deletion
  pairs (the original against the same answer with sentences, a bullet or a paragraph break removed, the one that
  satisfies the constraint preferred). Between 25% and 50% of the edit pairs of each kind are symmetric (no
  constraint, original preferred); 25% of all pairs carry two constraints and the other answer breaks exactly
  one. For quotation marks, lowercase and capitals, half of the edit pairs use a near miss (the edit done in part)
  as the other answer. Where a pair can go either way, the choice keeps the preferred answer the longer one in 50% ± 2 points of
  the pairs. Sentence-based deletions use answers without markdown or code. Count constraints need a 10% margin on both sides. Wordings from
  `sft/constraint_wordings.py`, the same 5-word and 8-word IFEval filters as `e3`. The mixture is fixed here and
  is not changed further: the diagnosis of the dev outputs (PART_C.md, 2.5) led only to the near misses. `sft.make_pairs` stops if a quota or the length
  balance is missed; its manifest is recorded in the ledger before this amendment is frozen.
- Loss: DPO-Positive, β = 0.1, λ = 50, summed log-probabilities of assistant tokens and `<|assistant_end|>`.
- Optimizer: MuonAdamW, peak AdamW 6e-6 / Muon 8e-6, 10% warmup then linear decay to 0, 64 pairs per step,
  one epoch, no weight decay, gradient clipping 1.0. No sweep.

**Retention step, no training.** θ(a) = base + a (e3 - base) + (C - e3) for a in {0.25, 0.5, 0.75, 1}, where C is
`e6_dpop_s1337`. We take the a with the best IFEval dev score among those whose four benchmarks are all within 2
points of the base. If none is, the Part A rule is applied to C instead, (1 - a) base + a C for a in
{0.25, 0.5, 0.75}. If that fails too, we report it.

**Criteria on dev.**

1. Main: IFEval dev strict (prompt level) of C is higher than `e3`'s, lower bound of the paired 95% CI above 0.
2. Retention: some θ(a) keeps all four benchmarks within 2 points of the base.
3. No shortcut: preference accuracy on the symmetric dev pairs is at least 90%, and the number of IFEval dev
   answers in lowercase, capitals, quotation marks or with a P.S. that the prompt did not ask for is at most 15
   (`e3`: 10, by `sft/ifeval_diagnose.py`).

**No information.** If preference accuracy on the non-symmetric dev pairs is below 75% at the end, the run did
not learn its data and says nothing about the hypothesis. One rerun at three times both learning rates is then
allowed; nothing else changes.

Part C succeeds if 1 and 3 hold, and the chosen θ(a) is the model we report. Instruction-level accuracy on the
292 instructions with pairs and the 122 without is reported, as are copied prompts. Neither decides the outcome.

**Test.** `experiments/final_test.sh` also scores C and the chosen θ(a), once. Reported against `e3` and the base,
with the copy split of Amendment 5.

**Stopping rule.** One run, plus the single rerun allowed by "no information". A crash or non-finite loss allows
one restart with the same settings; nothing else is changed after launch. If criterion 1 fails, Part C is reported as negative.

**Outcome, 15 Dec 2026.** **Negative / no information.** *`e6_dpop_s1337` (AdamW 6e-6 / Muon 8e-6):* non-symmetric dev pair accuracy 57.7% (< 75%, **no information**; edit 79.2%, deletion 46.0%, symmetric 42.5%); IFEval dev strict 10.4% (`e3` 9.3%, +1.1 pp, 95% CI -2.6 to +4.8). *Single allowed 3× LR rerun `e6_dpop_lr3x_s1337` (1.8e-5 / 2.4e-5):* non-symmetric dev pair accuracy 60.3% (still < 75%), symmetric 30.1% (< 90%), unrequested formats 17/270 (> 15), IFEval dev strict 10.4% (+1.1 pp vs `e3`, CI -2.2 to +4.4; covered instructions 70/292 vs 63, not covered 18/122 unchanged). Criteria 1 and 3 fail. *Retention step (`e6_merge.sh` on `e6_dpop_lr3x_s1337`):* criterion 2 passes for $a = 0.25$ (ARC-Easy -0.79, IFEval dev 14.4%, 16 own + 23 copied) and $a = 0.50$ (ARC-Easy -1.55, 11.5%, 24 own + 7 copied); the rule selects $a = 0.25$. *Test split (once):* `e6_dpop_lr3x_s1337` 12.9% (34 own + 1 copied; +0.4 pp vs `e3`, CI -2.6 to +3.3; non-copied vs base +8.5 pp, CI +3.7 to +13.3); `merge_e6_dpop_lr3x_s1337_a0.25` 15.1% (15 own + 26 copied; -5.2 pp vs base, CI -10.0 to -0.4). Full numbers in `experiments/LEDGER.md`.

## Amendment 7, 16 Dec 2026: the final runs again on an RTX 3090

**Written before any run on the 3090.** The protocol names one RTX 3090 (`docs/PROTOCOL.md`), and the course asks for the
final run on that card. All runs so far used Modal A10 and A10G cards (one A100 for Part B's gate tests). Both the A10 and the
3090 have 24 GB, so the micro-batch and accumulation settings do not change.

**What runs** (`experiments/final_3090.sh`, one rented RTX 3090 on Vast.ai):

- `e0_base_3090`: generation check, IFEval dev and the four benchmarks of the base, so the retention rule and the copy split
  are read against a base scored on the same card.
- `e0_sft_s1337_3090` and `e3_constraints_s1337_3090`: the control and our final model, trained again with the same data,
  seed and settings as `e0_sft_s1337` and `e3_constraints_s1337`, then scored on dev by the same scripts.
- The test splits of Amendment 5 (271 IFEval prompts, 992 conversations), scored once for these three models.

Nothing else is repeated. The other models of Parts A, B and C were decisions taken on dev and stay reported from their
A10 runs, with the card named.

**What changes.** Only the card and the software versions it brings. The data are rebuilt by the same deterministic scripts;
the token counts of the two trainings must match the ledger (61,570,742 / 54,323,681 and 62,956,191 / 54,756,805). If they do
not, the run is stopped and reported. Training on a different card is not bitwise reproducible, so the weights and scores will
differ a little from the A10 runs.

**How it is read.** No decision of Parts A, B or C changes and no model is chosen from these runs: `e3` stays the reported model.
We report the 3090 numbers next to the A10 numbers, and check whether the main comparisons keep their sign and whether their
95% paired bootstrap intervals exclude 0: control against base, and `e3` against control, on IFEval test strict (prompt level).
If a comparison changes sign or its interval now includes 0, we say so and give both results; we do not choose between them.

**Stopping rule.** One run of the script. A crash or a lost instance allows a restart with `--resume`, which the script does
by itself; nothing is changed after launch.

**Outcome, 16 Dec 2026.** **Both comparisons hold on the 3090.** The script ran once without interruption (commit 02843ba,
after pinning `tokenizers<1.0`, see the ledger). Training saw exactly the same tokens as on Modal, and dev, L2 and test losses
match to the fourth decimal. IFEval test strict: base 22.1%, control 5.2%, `e3` 12.5% (Modal 20.3%, 6.3%, 12.5%). Control
against base -17.0 points (95% CI -22.1 to -12.2); `e3` against control +7.4 points (CI +3.3 to +11.4). The few prompts that
change between cards come from greedy decoding: near-ties of BF16 logits break differently (the generation check shows gaps of
0 to 0.25 at logits around 32). Retention fails as on Modal: ARC-Easy -2.48 (control) and -4.38 (`e3`) against the 3090 base.
Full numbers in `experiments/LEDGER.md`.

## Amendment 8, 16 Dec 2026: a second training seed for the control and e3

**Written while the runs of Amendment 7 were going, before any run with seed 1338.** Every result so far comes from one
training seed. The paired bootstrap intervals cover the choice of prompts, not the randomness of training, so the main
positive result of Part A, `e3` above the control on IFEval test (+6.3 points), has not been checked against it. The
pilot of the original plan already named seed 1338 as the second seed; it was never run.

**What runs** (`experiments/seed2_3090.sh`, same RTX 3090 and software as Amendment 7): `e0_sft_s1338_3090` and
`e3_constraints_s1338_3090`, the same data and settings as their seed-1337 runs. The model starts from the base weights and
has no dropout, so the seed changes only the order of the batches. Each run is scored on dev by the usual scripts, then both
are scored once on the test splits of Amendment 5. The base is not scored again: its seed-1337 scores on the 3090 are the
reference.

**How it is read.** Main check: IFEval test strict (prompt level), `e3` minus control at seed 1338, with the paired bootstrap
95% CI. If its lower bound is above 0, we report the gain of `e3` as holding for both training seeds. If it is not, we report
the gain as dependent on the training seed and give both results. We also report the mean of the two seeds and the
seed-to-seed difference of each model on IFEval dev and test, dev loss and the four benchmarks. No decision of Parts A, B or C
changes and no model is chosen from these runs.

**Stopping rule.** One run of the script; a crash or a lost instance allows a restart with the same command, which resumes.

**Outcome, 17 Dec 2026.** **The gain of `e3` holds for both training seeds.** At seed 1338, IFEval test strict: control
7.7%, `e3` 12.5%; `e3` against control +4.8 points (95% CI +0.7 to +8.9), so the lower bound is above 0. At seed 1337 on the
same card it was +7.4 (CI +3.3 to +11.4). `e3` scored 12.5% at both seeds; the control moved from 5.2% to 7.7%. Averaged over
the two seeds, `e3` beats the control by +6.1 points (CI +2.6 to +9.6). Dev loss changed by at most 0.0005 between seeds, and
the retention failure is the same: ARC-Easy -2.99 (control) and -4.42 (`e3`) against the 3090 base. Two seeds give a sign check,
not a variance estimate. Full numbers in `experiments/LEDGER.md`.
