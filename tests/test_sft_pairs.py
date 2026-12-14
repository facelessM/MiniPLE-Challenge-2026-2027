"""Part C pairs: each pair is valid, kinds are even, lengths balanced, IFEval wording kept out."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import random
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from tokenizers import Tokenizer

from sft import make_pairs as mp
from sft.add_constraints import satisfied
from sft.chat import ChatTokens
from sft.prepare import word_ngrams

TOKENIZER = Tokenizer.from_file(str(ROOT / "baselines/validation/tokenizer.json"))
TOKENS = ChatTokens.from_tokenizer(TOKENIZER)
QUESTION = "How should a beginner prepare the garden before spring arrives?"
PLAIN = ("Start by clearing the beds of old leaves and weeds. Then loosen the soil with a fork so roots "
         "can spread. Spread a layer of compost and water it in well.\n\n"
         "Check the weather before planting anything tender. A late frost can kill young seedlings overnight. "
         "Cover them with a sheet if frost is forecast.\n\n"
         "Finally, plan where each crop goes. Tomatoes want full sun, while lettuce copes with some shade.")
LIST = ("Here is a short plan.\n\n- Clear the beds of weeds.\n- Loosen the soil with a fork.\n"
        "- Add a layer of compost.\n- Water everything well.")
VOCAB = ("garden spring water seedlings compost mulch weather frost planting tomatoes carrots soil "
         "sunlight shovel bucket fence morning evening harvest season").split()


def synthetic(n, seed=0):
    rng = random.Random(seed)

    def sentence():
        words = rng.sample(VOCAB, rng.randint(4, 9))
        words[0] = words[0].capitalize()
        return " ".join(words) + rng.choice([".", ".", "!", "?"])

    rows = []
    for i in range(n):
        style = rng.random()
        if style < 0.6:
            answer = "\n\n".join(" ".join(sentence() for _ in range(rng.randint(2, 4))).replace("soil", "soil,", 1)
                                 for _ in range(rng.randint(1, 5)))
        elif style < 0.85:
            answer = sentence() + "\n\n" + "\n".join("- " + sentence() for _ in range(rng.randint(3, 8)))
        else:
            answer = "## Notes\n\n" + sentence()
        rows.append((f"k{i}", f"How do I plan task {i} for the {rng.choice(VOCAB)}?", answer))
    return rows


def build(n_pairs, seed=1, forbidden=frozenset(), leak=frozenset(), conversations=4000):
    return mp.make_pairs(iter(synthetic(conversations)), n_pairs, random.Random(seed), TOKENIZER, TOKENS,
                         set(forbidden), set(leak), 8)


class VerdictTest(unittest.TestCase):
    def test_counts_near_the_limit_are_left_out(self):
        text = " ".join(["word"] * 95)
        self.assertIsNone(mp.verdict("max_words", {"n": 100}, text))
        self.assertTrue(mp.verdict("max_words", {"n": 110}, text))
        self.assertFalse(mp.verdict("max_words", {"n": 80}, text))
        self.assertIsNone(mp.verdict("min_sentences", {"n": 3}, "One. Two. Three."))

    def test_keywords_are_counted_as_ifeval_does_too(self):
        # "art" inside "start" is a match for a substring count, not for ours: unsure.
        self.assertIsNone(mp.verdict("avoid", {"w": "art"}, "We start now."))
        self.assertTrue(mp.verdict("avoid", {"w": "frost"}, "We start now."))
        self.assertTrue(mp.verdict("include", {"w": "frost"}, "Frost comes early."))

    def test_bullets_need_both_counters_to_agree(self):
        self.assertTrue(mp.verdict("bullets", {"n": 4}, LIST))
        self.assertIsNone(mp.verdict("bullets", {"n": 4}, LIST + "\n-- a divider line"))


class OnePairTest(unittest.TestCase):
    def check(self, plan, answer=PLAIN, attempts=20):
        for seed in range(attempts):
            built = mp.build_pair(plan, QUESTION, answer, random.Random(seed))
            if built is None:
                continue
            constraints, chosen, rejected, broken = built
            if mp.valid_pair(constraints, chosen, rejected, broken):
                return constraints, chosen, rejected, broken
        self.fail(f"no valid pair for {plan}")

    def test_every_deletion_kind(self):
        for kind in mp.DELETION_KINDS:
            answer = LIST if kind == "bullets" else PLAIN
            constraints, chosen, rejected, broken = self.check({"shape": "deletion", "kind": kind}, answer)
            self.assertEqual(broken, kind)
            (name, values), = constraints
            self.assertTrue(satisfied(name, values, chosen), kind)
            self.assertFalse(satisfied(name, values, rejected), kind)
            # one answer is the other with something taken out: no new words
            longer, shorter = sorted((chosen, rejected), key=lambda t: len(t.split()), reverse=True)
            self.assertLessEqual(set(shorter.split()), set(longer.split()), kind)

    def test_every_edit_kind_and_its_symmetric_pair(self):
        for kind in mp.EDIT_KINDS:
            constraints, chosen, rejected, _ = self.check({"shape": "edit", "kind": kind})
            self.assertEqual(rejected, PLAIN)
            self.assertEqual(constraints[0][0], kind)
            constraints, chosen, rejected, broken = self.check({"shape": "symmetric", "kind": kind})
            self.assertEqual((constraints, chosen, broken), ([], PLAIN, None))
            self.assertNotEqual(rejected, PLAIN)

    def test_near_misses_are_partial_edits_that_fail_the_check(self):
        for kind in mp.NEAR_MISS_KINDS:
            constraints, chosen, rejected, _ = self.check({"shape": "edit", "kind": kind, "near": True})
            (name, values), = constraints
            self.assertNotEqual(rejected, PLAIN)
            self.assertFalse(satisfied(name, values, rejected))
        _, chosen, rejected, _ = self.check({"shape": "edit", "kind": "quotes", "near": True})
        self.assertTrue(rejected.startswith('"') and not rejected.endswith('"'))

    def test_double_pairs_break_exactly_one_constraint(self):
        for broken_part in ("edit", "constraint"):
            plan = {"shape": "double", "kind": "include", "edit": "lowercase", "break": broken_part}
            constraints, chosen, rejected, broken = self.check(plan)
            self.assertEqual(len(constraints), 2)
            held = [mp.verdict(k, v, rejected) for k, v in constraints]
            self.assertEqual(held.count(False), 1)
            self.assertEqual(broken, "lowercase" if broken_part == "edit" else "include")

    def test_a_closing_line_stays_last_in_the_request(self):
        constraints = [("closing", {"s": "Have a great day."}), ("include", {"w": "frost"})]
        for seed in range(30):
            text = mp.request(QUESTION, constraints, random.Random(seed), set())
            self.assertTrue(text.startswith(QUESTION))
            self.assertGreater(text.index("Have a great day."), text.index("frost"))


class PairSetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pairs, cls.counts, cls.planner = build(800)

    def test_every_pair_is_valid(self):
        for pair in self.pairs:
            constraints = [(k, v) for k, v in pair["constraints"]]
            self.assertTrue(mp.valid_pair(constraints, pair["chosen"], pair["rejected"], pair["broken"]))

    def test_quotas_shares_and_length_balance(self):
        self.assertTrue(self.planner.finished())
        summary = mp.summary(self.pairs)
        self.assertEqual(summary["pairs"], 800)
        self.assertEqual(summary["shapes"]["double"], 200)
        singles = Counter(p["kind"] for p in self.pairs if p["shape"] != "double")
        self.assertEqual(set(singles), set(mp.KINDS))
        self.assertLessEqual(max(singles.values()) - min(singles.values()), 1)
        self.assertGreaterEqual(summary["symmetric_share_of_edit_pairs"], 0.25)
        self.assertLessEqual(summary["symmetric_share_of_edit_pairs"], 0.5)
        self.assertLess(abs(summary["chosen_longer_share"] - 0.5), 0.02)
        near = [p for p in self.pairs if p["near_miss"]]
        self.assertTrue(near and all(p["kind"] in mp.NEAR_MISS_KINDS and p["shape"] == "edit" for p in near))

    def test_same_seed_same_pairs(self):
        again, _, _ = build(800)
        self.assertEqual(again, self.pairs)
        other, _, _ = build(800, seed=2)
        self.assertNotEqual(other, self.pairs)

    def test_ifeval_wording_and_overlap_are_kept_out(self):
        # Forbid every 5-word run of one common wording; no request may contain one.
        banned = word_ngrams("Do not use any commas please and keep it short", 5)
        pairs, _, _ = build(200, forbidden=banned)
        for pair in pairs:
            self.assertFalse(word_ngrams(pair["prompt"], 5) & banned)
        leak = word_ngrams("How do I plan task 7 for the garden", 8) | word_ngrams("How do I plan task 8 for", 8)
        pairs, counts, _ = build(200, leak=leak)
        self.assertGreater(counts["rejected: request overlaps IFEval"], 0)
        for pair in pairs:
            self.assertFalse(word_ngrams(pair["prompt"], 8) & leak)

    def test_requests_say_what_the_preferred_answer_does(self):
        for pair in self.pairs:
            if pair["shape"] == "symmetric":
                self.assertRegex(pair["prompt"], r"^How do I plan task \d+ for the \w+\?$")
                self.assertEqual(pair["constraints"], [])
            else:
                self.assertNotRegex(pair["prompt"], r"^How do I plan task \d+ for the \w+\?$")


if __name__ == "__main__":
    unittest.main()


class DiagnoseTest(unittest.TestCase):
    def test_types_unrequested_formats_and_copies(self):
        from sft.ifeval_diagnose import diagnose
        instructions = {1: ["change_case:english_lowercase"], 2: ["detectable_format:title", "punctuation:no_comma"],
                        3: ["punctuation:no_comma"]}
        samples = [
            {"key": 1, "prompt": "write about the sea in small letters only", "response": "the sea is wide",
             "prompt_level_strict": True, "inst_level_strict": [True]},
            {"key": 2, "prompt": "Give a title.", "response": "NO TITLE HERE", "prompt_level_strict": False,
             "inst_level_strict": [False, True]},
            {"key": 3, "prompt": "please write a long story about a small dog that runs fast every day without commas",
             "response": "please write a long story about a small dog that runs fast every day without commas",
             "prompt_level_strict": True, "inst_level_strict": [True]},
        ]
        report = diagnose(samples, instructions)
        self.assertEqual(report["prompt_level_strict"], 2)
        self.assertEqual(report["correct_repeating_prompt"], 1)
        self.assertEqual(report["instructions_followed"]["not_covered"], [0, 1])  # the title
        self.assertEqual(report["instructions_followed"]["covered"], [3, 3])
        # sample 1 asked for lowercase; sample 3 did not, and is all lowercase; sample 2 is in capitals
        self.assertEqual(report["unrequested_formats"]["lowercase"], 1)
        self.assertEqual(report["unrequested_formats"]["capitals"], 1)


class AttemptTest(unittest.TestCase):
    def test_attempts(self):
        from sft.ifeval_diagnose import attempted
        self.assertTrue(attempted("startend:quotation", {}, '"An open quote that never closes.'))
        self.assertFalse(attempted("punctuation:no_comma", {}, "a, b, c, d"))
        self.assertTrue(attempted("change_case:english_lowercase", {}, "all lowercase except I."))
        self.assertFalse(attempted("change_case:english_lowercase", {}, "Normal Text With Many Capitals Here."))
        self.assertTrue(attempted("startend:end_checker", {"end_phrase": "Any questions?"}, "x Any questions? y"))
        self.assertIsNone(attempted("detectable_format:title", {}, "<<t>>"))
