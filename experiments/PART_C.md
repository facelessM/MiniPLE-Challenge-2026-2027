# Part C: preference pairs that differ only in the constraint

**Status: DRAFT for the team.** This note explains the design of Part C and why we chose it. What we commit to
(hypotheses, criteria, stopping rule) is in Amendment 6 of `experiments/PROPOSAL.md`, frozen by the commit that
launches the first Part C run.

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
has not been scored.

## 2. Why the runs failed

We separate four causes. Only the second one is something a new method can fix.

**2.1 The base passes by copying.** 51 of the base's 59 correct dev answers repeat the prompt, which passes
checks such as keyword existence or lowercase when the request itself is written that way. Comparing against
the base in chat format was the strict choice, and we keep it. It means that condition 1 of Part A asks for
more than "follow instructions better than the base".

**2.2 SFT gives almost no signal for obeying a constraint.** This is the main cause. Two things dilute it:

- The loss covers every assistant token, and almost all of them are ordinary content. A constraint changes a
  few tokens (a closing line, a P.S., the case of letters) or none at all.
- In `sft/add_constraints.py` many constraints describe what the answer already does
  ("stay under 120 words" next to a 110-word answer). The answer is the same with or without the
  constraint, so the model can reach the same loss without reading it.

Even on the kinds it was trained on, `e3` follows 63 of the 292 dev instructions (control 44, base 86). The
ledger describes the answers in the same terms: fluent and on topic, with the constraints ignored. SFT shows the model what a good answer looks like. It never shows that the same answer becomes wrong
when the request changes.

**2.3 SFT moves ARC-Easy, and only ARC-Easy.** Every trained run loses 2.3 to 4.1 points on ARC-Easy, while
HellaSwag and PIQA stay within about 1 point. Interpolating with the base brings it back (-0.08 at a = 0.25),
so the knowledge is still reachable in weight space.

**2.4 The loop had nothing to add.** Repeating layers 5-12 without training raises the dev loss to 1.84 at
r = 2 and 4.28 at r = 4, so a second pass is out of distribution for the block. With a zero gate the gradient
asks whether a small step towards that pass helps; the answer was barely, and the gate closed again after step
200 even when its gain allowed it to grow. McLeish et al. retrofit recurrence with far more tokens and on
math reasoning, where extra computation pays. Our failures are about reading the request, not about depth.

## 3. The idea

Train the model to prefer, for the same request, the answer that obeys the constraint over the same answer
that does not. Each pair differs only in what the constraint asks for, so the training signal sits exactly on
the tokens that matter. We start from `e3`, the best SFT model, and use it as the reference.

Two kinds of pairs come for free from the code we already have:

- **Edit pairs** (7 kinds: lowercase, capitals, closing line, quotation marks, no commas, P.S., highlighted
  words). The request carries the constraint; the preferred answer is the edited one from
  `edit_answer`, the other is the original answer.
- **Deletion pairs** (8 kinds: include word, avoid word, word repeated n times, minimum and maximum words,
  minimum and maximum sentences, bullet count, paragraph count). One answer is the original and the other
  is the same answer with one or more sentences, a bullet or a paragraph break removed. Which one is preferred
  depends on the constraint: for "include X" the original wins over the version without the sentence that
  holds X; for "avoid X" the shortened version wins. Both answers are real text, so the preferred answer is
  never written by a template.

These are the 15 kinds that `e3` was trained on. They cover 292 of the 414 instructions in IFEval dev. The
other 122 (title, JSON, placeholders, two responses, repeat the prompt, language and others) get no pairs,
so the change on them measures transfer.

Two more parts of the pair set guard against shortcuts:

- **Symmetric pairs.** For a quarter of the edit pairs the request has no constraint, and the original
  answer is preferred over the edited one. Without them the cheapest solution is "always write in lowercase"
  or "always add a P.S.". With them, the only way to rank both kinds of pair correctly is to read the request.
- **Two-constraint pairs.** 15% of the pairs carry two constraints, and the other answer satisfies only one of
  them. IFEval scores a prompt as correct only when all its instructions are followed, and 115 of the 270 dev
  prompts have two or three.

## 4. Design choices

| Choice | Taken | Alternatives and why not |
|---|---|---|
| Objective | DPO-Positive (DPOP), β = 0.1, λ = 50 | Plain DPO can lower the likelihood of both answers while their gap grows, and this happens most with pairs that have a small edit distance (Pal et al.), which is exactly our case. DPOP adds a penalty when the preferred answer falls below the reference. λ = 50 is the authors' untuned value. Plain SFT on the edited answers is what `e2` and `e3` already did. |
| Where pairs come from | Edits and deletions of existing answers, offline | Sampling answers from our model and ranking them with the IFEval checkers (as in Tulu 3) gives on-policy pairs, but two independent samples differ in many ways that have nothing to do with the constraint, which SPaR shows hurts instruction following. It also needs thousands of generations we cannot afford before the deadline. |
| Constraint wording | `sft/constraint_wordings.py`, new random draws | The same patterns `e3` learned, so the pairs teach obeying, not new phrasing. No sentence shares 5 words with an IFEval prompt, and user turns sharing 8 words with IFEval are dropped, as in `e3`. |
| Start and reference | `e3_constraints_s1337` | Best IFEval of the trained models, and it already knows our wordings. `e4` forgets less on L2 but its IFEval is lower and its ARC-Easy also fails. The control never saw a constraint. |
| Size | 16,000 train pairs, one epoch; 600 dev pairs from the dev split | About 15 minutes on an A10. Large enough for 15 kinds × about 1,000 pairs, small enough to stay close to the reference. |
| Mixture | Kinds drawn uniformly; 25% of edit pairs symmetric; 15% two-constraint | Uniform over kinds avoids weighting by IFEval's own frequencies. |
| Turns | Single turn: the first user turn and its answer | IFEval prompts are single turns. Answers over 1,024 tokens are skipped to bound the cost. |
| Optimizer | Same MuonAdamW as SFT, peak rates one tenth of SFT (AdamW 6e-6, Muon 8e-6), 10% warmup, linear decay | Preference tuning usually runs about ten times below the SFT rate. No sweep: one setting, written in advance. |
| Batch | 64 pairs per step, about 250 steps | Close to the tokens per step of SFT. |
| Retention | Scale the SFT change and keep the preference change: θ(a) = base + a (e3 - base) + (C - e3), a in {0.25, 0.5, 0.75, 1} | The ARC-Easy loss comes from SFT (2.3), and plain interpolation (1 - a) base + a C would also shrink what DPOP adds. This is task arithmetic (Ilharco et al.): the two changes are treated as separate vectors. A new SFT run with replayed pretraining text would also address it, but Amendment 2 closed plain SFT recipes. |
| Decoding | Unchanged: greedy, chat format, 1,280 new tokens | A repetition penalty would change the protocol for every model and penalise copying in the base. It is not a training method. |
| Card | An RTX 3090 on Vast if the setup works in time, otherwise Modal A10 | The course asks for the final run on a 3090. The card is recorded in `run.json` either way. |

## 5. Method

**Decisions use dev only.** Pair counts, the training log and IFEval dev decide everything. The test splits are
scored once, at the end, for the models listed in Amendment 5 plus C and the chosen θ(a).

**What is measured on C.**

- IFEval dev strict, prompt level and instruction level, split into the 292 instructions with pairs and the
  122 without.
- Preference accuracy and margin on the 600 dev pairs, overall and for symmetric pairs alone. A model that
  applies a format nobody asked for fails the symmetric pairs.
- Unrequested formats in the IFEval dev answers: answers in lowercase, in capitals, in quotation marks, or with a
  P.S. when the prompt does not ask for one. Compared with `e3`.
- Copied prompts, answers that end by themselves, dev assistant loss, L2 loss, the four benchmarks, cached
  generation check: the same tools as every earlier run.
- During training: preference accuracy, margin, and the log-probability of the preferred answer relative to
  the reference. If it drifts down, the failure DPOP is meant to prevent is happening, and we report it.

**Statistics.** Paired bootstrap over prompts, 95% CI, as in Parts A and B. One seed, so every result is
preliminary.

**Order of work.**

1. Diagnosis on existing dev outputs (no GPU): instruction-level accuracy by type and the main failure for
   each (answer did not end, wrong length, format missing) for base, control and `e3`. It may change the
   mixture weights, and only before launch.
2. `sft/make_pairs.py`, `sft/dpo.py`, the θ(a) tool and their CPU tests on a branch; Amendment 6 frozen.
3. A 20-step pilot for memory and speed. It decides nothing else.
4. The DPOP run, its evaluation, then θ(a) for the four values of a.
5. Test scoring, once.

**Budget.** About 2 GPU-hours: training 0.3, evaluation of C 0.5, three more θ(a) 0.9, test 0.3. We have used
9.3 of the 20-hour cap.

## 6. What we expect

Gaining over `e3` on IFEval dev is a fair bet: the constraint kinds with pairs hold 70% of the dev instructions.
Passing the base's 21.9% is unlikely: 112 of the 270 dev prompts have an instruction with no pairs, and
prompt-level accuracy needs all of them. If C does not beat `e3`, we will have shown that minimal contrast
does not teach a model of this size to read constraints either, which closes the question that Part A
opened.

## References

- Rafailov et al., "Direct Preference Optimization: Your Language Model is Secretly a Reward Model",
  arXiv:2305.18290
- Pal et al., "Smaug: Fixing Failure Modes of Preference Optimisation with DPO-Positive", arXiv:2402.13228
- Cheng et al., "SPaR: Self-Play with Tree-Search Refinement to Improve Instruction-Following in Large Language
  Models", arXiv:2412.11605
- Ilharco et al., "Editing Models with Task Arithmetic", arXiv:2212.04089
- Wortsman et al., "Robust fine-tuning of zero-shot models", arXiv:2109.01903
- Lambert et al., "Tulu 3: Pushing Frontiers in Open Language Model Post-Training", arXiv:2411.15124
