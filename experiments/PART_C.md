# Part C: preference pairs that differ only in the constraint

**Status: done.** This note explains the design of Part C, the work it builds on, and the risks we checked before
running it. The hypotheses, criteria and stopping rule are in Amendment 6 of `experiments/PROPOSAL.md`; the outcome is at
the end of that amendment and in `experiments/LEDGER.md`.

## 1. Where we stand

| Model | IFEval dev strict | Correct without copying the prompt | ARC-Easy vs base | Dev loss |
|---|---:|---:|---:|---:|
| Base | 21.9% | 8 | | 1.8790 |
| Control (`e0_sft_s1337`) | 5.2% | 12 | -2.31 | 1.3714 |
| + constraints (`e2`) | 6.7% | 16 | -4.04 | 1.3723 |
| + varied wording (`e3`) | 9.3% | 24 | -4.12 | 1.3739 |
| Smol-SmolTalk (`e4`) | 7.8% | 19 | -2.53 | 1.3917 |
| Interpolation a = 0.25 | 13.3% | 10 | -0.08 | 1.6517 |

Parts A and B are closed: plain SFT fails both conditions on dev, and the looped model is NO-GO. The test split
had not been scored when this note was written.

## 2. Why the runs failed

We separate four causes. Only the second is something a new training method can address.

**2.1 The base passes by copying.** 51 of the base's 59 correct dev answers repeat the prompt, which passes
checks such as keyword existence or lowercase when the request itself is written that way. Comparing against
the base in chat format was the strict choice, and we keep it. It means condition 1 of Part A asks for more
than "follow instructions better than the base".

**2.2 SFT gives a weak signal for obeying a constraint, and no negative one.**

- The loss covers every assistant token, and almost all of them are ordinary content. A constraint decides a
  few tokens (a closing line, a P.S., the case of letters) or the length of the answer.
- Many of our constraints describe what the answer already does ("stay under 120 words" next to a 110-word
  answer). Reading such a constraint does help to predict the answer, which is why this kind of data works for
  larger models (constraint back-translation, Qi et al.), but the help is small next to the loss on the rest
  of the answer.
- SFT only shows answers that are right for their request. It never shows that the same answer is wrong
  when the request asks for something else.

Even on the kinds it was trained on, `e3` follows 63 of the 292 dev instructions (control 44, base 86). The
ledger describes its answers as fluent and on topic, with the constraints ignored.

**2.3 SFT moves ARC-Easy, and only ARC-Easy.** Every trained run loses 2.3 to 4.1 points on ARC-Easy, while
HellaSwag and PIQA stay within about 1 point. Interpolating with the base brings it back (-0.08 at a = 0.25),
so the knowledge is still reachable in weight space.

**2.4 The loop had nothing to add.** Repeating layers 5-12 without training raises the dev loss to 1.84 at
r = 2 and 4.28 at r = 4, so a second pass is out of distribution for the block. With a zero gate the gradient
asks whether a small step towards that pass helps. It barely did: the gate peaked at step 200 and then shrank,
although its gain allowed it to grow. McLeish et al. retrofit recurrence with a healing phase on general data,
a curriculum over the number of recurrences, and math data, where extra passes raise accuracy. Our
failures are about reading the request, not about depth.

**2.5 What the dev outputs add.** From the IFEval dev outputs of the base, the control and `e3`
(`sft/ifeval_diagnose.py`; summaries and per-prompt samples):

| | Base | Control | `e3` |
|---|---:|---:|---:|
| Prompt level, strict / loose | 21.9 / 22.6 | 5.2 / 8.5 | 9.3 / 13.3 |
| Instruction level, strict / loose | 32.6 / 34.3 | 14.5 / 20.3 | 19.6 / 23.9 |
| Answers that run to the 1,280-token limit | 234 | 83 | 67 |
| Correct prompts: at the limit / ended | 51 / 8 | 5 / 9 | 6 / 19 |
| Answers in a format nobody asked for | 7 | 0 | 10 |

How `e3` handles the covered kinds that the tool can measure (followed / tried / instructions):

| Kind | Followed | Tried | Total |
|---|---:|---:|---:|
| Quotation marks | 6 | 25 | 26 |
| Lowercase | 8 | 12 | 22 |
| Capitals | 4 | 6 | 14 |
| Avoid words | 10 | 23 | 32 |
| Include words | 5 | 13 | 23 |
| No commas | 3 | 4 | 31 |
| Highlights | 1 | 2 | 17 |
| Bullets (`*` or `-`) | 0 | 3 | 18 |
| End phrase | 0 | 2 | 15 |
| P.S. | 2 | 2 | 9 |
| Paragraphs (`***`) | 0 | 1 | 13 |

"Tried" means the answer shows the start of the behaviour: an opening quotation mark, at most 3 capitals, the
end phrase or the marker anywhere, a bullet line, an asterisk, at most 2 commas.

Four findings, and what each changes:

- **Two ways of failing.** For no commas, highlights, bullets, the end phrase, the P.S. and paragraphs, `e3`
  almost never even tries (14 of 103 instructions), although it writes bullets and asterisks in other answers.
  It does not connect the request to its output. For quotation marks and letter case it tries and stops
  half way: it opens the quotation mark in 25 of 26 answers and closes it in 6. The edit pairs address the
  first kind of failure. For the second, half of the edit pairs of these three kinds now use a **near miss** as the
  other answer: the opening quotation mark only, a few capitals left, the last paragraph not in capitals.
  This is the one change made after looking at the dev outputs, before Amendment 6 is frozen.
- **Answers that run on.** A quarter of `e3`'s answers (67) never end; their last 200 words are almost all
  repeats. But they are correct as often as the others (6 of 67 against 19 of 203), so stopping alone would
  not raise the score. No pairs target it; the count is reported as a side effect.
- **Copying.** The base's covered points come mostly from repeating the request: it "includes" the keywords in
  21 of 23 prompts, and its P.S., end phrase and `***` come from the request text. 51 of its 59 correct answers
  repeat the prompt.
- **Shortcuts already exist.** `e3` writes 7 answers in capitals and 2 in lowercase that nobody asked for (the
  control: none). This is the "always apply the format" shortcut, and the reason for symmetric pairs.
  Criterion 3 compares against these 10.

The loose score (first or last line, or markdown asterisks removed) adds 11 prompts for `e3` and 2 for the base.

## 3. The idea

Train the model to prefer, for the same request, the answer that obeys the constraint over the same answer
that does not. Each pair differs only in what the constraint asks for, so the training signal sits on the
tokens that matter, and for the first time the model sees an answer that is wrong because of the request. We
start from `e3`, the best SFT model, and use it as the reference.

Two kinds of pairs come from the code we already have:

- **Edit pairs** (7 kinds: lowercase, capitals, closing line, quotation marks, no commas, P.S., highlighted
  words). The request carries the constraint; the preferred answer is the edited one from `edit_answer`, the
  other is the original.
- **Deletion pairs** (9 kinds: include a word, avoid a word, repeat a word n times, minimum and maximum words,
  minimum and maximum sentences, number of bullets, number of paragraphs). One answer is the original and the
  other is the same answer with one or more sentences, a bullet or a paragraph break removed. The constraint
  decides which one is preferred: for "include X" the original wins over the version without the sentence that
  holds X; for "avoid X" the shortened one wins. Both are real text; no preferred answer is written by a
  template.

Sentence-based deletions use only answers without markdown or code, where sentences can be found reliably;
bullet pairs use answers with a bullet list. Every conversation gives at most one pair, and only its first
exchange is used.

These are the 16 kinds that `e3` was trained on. They match 292 of the 414 instructions in IFEval dev, as the
ledger counts them. One caveat: IFEval separates paragraphs with a `***` divider, while our paragraph
constraint (and `e3`'s) asks for blank lines, so the 13 paragraph instructions are covered only by the
request's wording. The
other 122 (title, JSON, placeholders, two responses, repeat the prompt, language and others) get no pairs, so
the change on them measures transfer.

Five rules guard against shortcuts and ambiguous pairs:

- **Near misses.** For quotation marks, lowercase and capitals, half of the edit pairs set the edited answer
  against one edited only in part, the way `e3` fails (2.5).
- **Symmetric pairs.** For at least a quarter, and at most half, of the edit pairs of each kind the request
  has no constraint, and the original is preferred over the edited answer. Where between the two depends on
  the length balance below. Without them the cheapest solution is "always write in lowercase" or
  "always add a P.S.". With them, ranking both kinds of pair correctly requires reading the request.
- **Two constraints.** 25% of the pairs carry two constraints, and the other answer breaks exactly one of
  them. IFEval scores a prompt as correct only when all its instructions are followed, 115 of the 270 dev
  prompts have two or three, and Pyatkin et al. found that training on several constraints per prompt helps.
- **Length balance.** DPO is known to exploit length (Park et al.). In our pairs the preferred answer is
  sometimes longer (include, minimum, closing line) and sometimes shorter (avoid, maximum, symmetric). Some
  pairs can go either way: a bullet or paragraph constraint can name either count, a double pair can break
  either constraint, an edit pair can be symmetric. The sampler makes those choices so that the preferred
  answer is the longer one in 50% of the pairs (±2 points), and answer length is watched after training.
- **Margins.** A count constraint is used only when the preferred answer meets it with at least 10% to spare
  and the other answer misses it by at least 10%, so that small differences between our counters and
  IFEval's (word splitting, sentence ends) cannot flip a pair.

## 4. Design choices

| Choice | Taken | Alternatives and why not |
|---|---|---|
| Objective | DPO-Positive (DPOP), β = 0.1, λ = 50 | Plain DPO can lower the likelihood of both answers while their gap grows, most often when the two answers differ by a small edit (Pal et al.), which is our case. DPOP adds a penalty when the preferred answer drops below the reference. λ = 50 is the authors' value, chosen there without tuning. Another SFT run on the edited answers is what `e2` and `e3` already did. |
| Where pairs come from | Edits and deletions of existing answers, offline | On-policy pairs (sample our model, check with verifiers) are what Tulu 3 and Pyatkin et al. use, and online RL with verifiers (GRPO) beat DPO there by 9 to 10 points on IFEval. Both need thousands of generations we cannot afford before the deadline. Independent samples also differ in ways unrelated to the constraint, which SPaR shows gets in the way. Edited pairs differ only in the constraint, by construction. |
| Constraint wording | `sft/constraint_wordings.py`, new random draws | The patterns `e3` learned, so the pairs teach obeying, not new phrasing. No sentence shares 5 words with an IFEval prompt, and user turns sharing 8 words with IFEval are dropped, as in `e3`. |
| Start and reference | `e3_constraints_s1337` | Best IFEval of the trained models, and it already knows our wordings. `e4` forgets less on L2 but its IFEval is lower and its ARC-Easy also fails. The control never saw a constraint. |
| Size | 16,000 train pairs, one epoch; 600 dev pairs from the dev split | About 1,000 pairs per kind; about 15 minutes on an A10. |
| Mixture | Kinds drawn uniformly | Uniform avoids weighting by IFEval's own frequencies. The diagnosis of the dev outputs changed only the choice of the other answer for three kinds (near misses), not the mixture. |
| Turns | Single turn: the first user turn and its answer | IFEval prompts are single turns. Answers over 1,024 tokens are skipped to bound the cost. |
| Optimizer | MuonAdamW as in SFT, peak AdamW 6e-6 / Muon 8e-6 (one tenth of SFT), 10% warmup, linear decay | Preference tuning runs well below SFT rates; SmolLM2 used 1e-6 for the DPO stage of its instruct models. No sweep. If the run does not learn the dev pairs (Amendment 6, "no information"), one rerun at three times the rate is allowed, decided now. |
| Batch | 64 pairs per step, about 250 steps | Close to the tokens per step of SFT. |
| Retention | θ(a) = base + a (e3 - base) + (C - e3), a in {0.25, 0.5, 0.75, 1}; if no a passes, plain averaging (1 - a) base + a C as in Part A | The ARC-Easy loss comes from SFT, and plain averaging would also shrink what DPOP adds. Treating the two changes as separate vectors is task arithmetic (Ilharco et al.). Averaging with the base is the best-supported fix for forgetting after preference tuning (Lin et al., who also found it better than replaying pretraining data on two of three tasks), so it stays as the fallback. A new SFT run with replayed pretraining text is ruled out by Amendment 2. |
| Decoding | Unchanged: greedy, chat format, 1,280 new tokens | A repetition penalty would change the protocol for every model and penalise copying in the base. It is not a training method. |
| Card | An RTX 3090 on Vast if the setup works in time, otherwise Modal A10 | The course asks for the final run on a 3090. The card is recorded in `run.json` either way. |

## 5. Related work and how far it carries

- **Constraint back-translation** (Qi et al.): adding constraints that a good answer already satisfies is an
  effective way to build instruction-following data, and DPO on top of SFT improved IFEval further for 7B and
  8B models. This is the idea behind `e2` and `e3`. Their DPO stage used a general preference dataset; they
  leave constraint-specific preference data to future work.
- **SPaR** (Cheng et al.): preference pairs from independent samples contain differences unrelated to the
  instruction; refining a failed answer into a correct one, with as few changes as possible, gives better
  pairs. Our edit and deletion pairs follow the same principle without a refiner model.
- **LIFT** (Yuan et al.): length instructions inserted into existing prompts, with preference pairs that
  respect them, trained with DPO. A close precedent for our length kinds.
- **DPOP** (Pal et al.): the failure of DPO on low edit-distance pairs, and the fix we use.
- **Pyatkin et al.**: training on several constraints per prompt helps; models tend to overfit IFEval's small
  set of constraint types; online RL beats DPO on the same data.
- **SmolLM2**: DPO is part of the recipe of the 135M instruct model, so the method is used at our scale.

What none of them shows: DPO on mechanically edited pairs for a model of about 150M parameters. That is the
untested part of Part C, and why it is pre-registered with a stopping rule.

## 6. Method

**Decisions use dev only.** The pair set, the training log and IFEval dev decide everything. The test splits are
scored once, at the end, for the models listed in Amendment 5 plus C and the chosen θ(a).

**What is measured on C.**

- IFEval dev strict, prompt level and instruction level, split into the 292 instructions with pairs and the
  122 without.
- Preference accuracy and margin on the 600 dev pairs, overall and for symmetric pairs alone. A model that
  applies a format nobody asked for fails the symmetric pairs.
- Unrequested formats in the IFEval dev answers: lowercase, capitals, quotation marks or a P.S. that the
  prompt does not ask for. Compared with `e3`.
- Mean answer length on IFEval dev and the number of answers that end by themselves, against `e3`.
- Copied prompts, dev assistant loss, L2 loss, the four benchmarks and the cached generation check: the same
  tools as every earlier run.
- During training: preference accuracy, margin, and the log-probability of the preferred answer relative to the
  reference. If it drifts down, the failure DPOP is meant to prevent is happening, and we report it.

**Statistics.** Paired bootstrap over prompts, 95% CI, as in Parts A and B. One seed: every result is
preliminary.

**Order of work.**

1. Diagnosis of the existing dev outputs (done, section 2.5). It led to one change, the near misses; the
   mixture is otherwise fixed.
2. Build the pair set with `sft/make_pairs.py`. It stops with an error if a kind falls short of its quota or
   the length balance is missed, and its manifest (counts by kind and shape, shares, rejections) goes into the
   ledger. Then Amendment 6 is frozen.
3. A 20-step pilot for memory and speed. It decides nothing else.
4. The DPOP run and its evaluation (`experiments/e6_dpop.sh`), then θ(a) (`experiments/e6_merge.sh`).
5. Test scoring, once.

**Budget.** About 2 GPU-hours: training 0.3, evaluation of C 0.5, three more θ(a) 0.9, test 0.3. We have used
9.3 of the 20-hour cap.

## 7. What we expect

A gain over `e3` on IFEval dev is plausible but not certain: the kinds with pairs hold 70% of the dev
instructions, and contrastive pairs have helped larger models. Little transfer to the 122 instructions without
pairs, in line with Pyatkin et al. Passing the base's 21.9% is unlikely: 112 of the 270 dev prompts have an
instruction with no pairs, and prompt-level accuracy needs all of them. If C does not beat `e3`, we will have
shown that minimal contrast does not teach a model of this size to read constraints either, which closes the
question that Part A opened.

## References

- Rafailov et al., "Direct Preference Optimization: Your Language Model is Secretly a Reward Model",
  arXiv:2305.18290
- Pal et al., "Smaug: Fixing Failure Modes of Preference Optimisation with DPO-Positive", arXiv:2402.13228
- Cheng et al., "SPaR: Self-Play with Tree-Search Refinement to Improve Instruction-Following in Large Language
  Models", arXiv:2412.11605
- Qi et al., "Constraint Back-translation Improves Complex Instruction Following of Large Language Models",
  arXiv:2410.24175
- Yuan et al., "Following Length Constraints in Instructions", arXiv:2406.17744
- Pyatkin et al., "Generalizing Verifiable Instruction Following", arXiv:2507.02833
- Park et al., "Disentangling Length from Quality in Direct Preference Optimization", arXiv:2403.19159
- Lin et al., "Mitigating the Alignment Tax of RLHF", arXiv:2309.06256
- Ilharco et al., "Editing Models with Task Arithmetic", arXiv:2212.04089
- Lambert et al., "Tulu 3: Pushing Frontiers in Open Language Model Post-Training", arXiv:2411.15124
- Ben Allal et al., "SmolLM2: When Smol Goes Big", arXiv:2502.02737
- McLeish et al., "Teaching Pretrained Language Models to Think Deeper with Retrofitted Recurrence",
  arXiv:2511.07384
