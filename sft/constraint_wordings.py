"""Many ways to say each constraint, for sft.add_constraints --wording varied.

Experiment 2 used three or four fixed sentences per constraint, and the model
learned those sentences: the same constraint in other words was often ignored.
Here "[a|b|c]" means "pick one", so every pattern expands to many sentences.

The patterns are ours. They use ordinary words that IFEval also uses
("lowercase", "response"), but sft.add_constraints rejects every sentence that
shares 5 consecutive words with an IFEval prompt. Formats that exist only in
IFEval, such as a title in double angular brackets, are left out.
"""
from __future__ import annotations

import random
import re

REPLY = "[reply|answer|response|text]"
PATTERNS = {
    "max_words": [
        f"[Keep|Hold] [the|your] {REPLY} [under|below] {{n}} words.", "[Stay|Remain] [under|below] {n} words[.| please.| in total.]",
        "Use [fewer|less] than {n} words[.| overall.| for this.]", "{n} words is the [limit|maximum]; [do not reach it|stay below it].",
        f"Your {REPLY} [must|should|has to] be shorter than {{n}} words.", "[Be brief|Keep it short]: [fewer|less] than {n} words.",
        "[Write|Give me] less than {n} words[.| on this.]", "I only have room for a text [below|of less than] {n} words."],
    "min_words": [
        "[Write|Use|Give me] at least {n} words[.| on this.| in total.]", "[Write|Give me] {n} words or more.",
        f"[The|Your] {REPLY} [must|should|has to] [have|reach|contain] {{n}} words or more.", "[Do not|Don't] write [fewer|less] than {n} words.",
        "[Go into detail|Be thorough]: {n}+ words.", "I [need|want|expect] a [long|detailed|full] text, {n} words [minimum|at least].",
        "Minimum length: {n} words.", "[Make it|It should be] {n} words or longer."],
    "max_sentences": [
        "[Use|Write] [at most|no more than|up to] {n} sentences.", f"Keep [the|your] {REPLY} to {{n}} sentences [or fewer|at most].",
        "[Answer|Reply|Respond] in {n} sentences or [fewer|less].", "Maximum {n} sentences[.| please.]",
        "[Do not|Don't] [write|use] more than {n} sentences.", "{n} sentences [are enough|is the limit]."],
    "min_sentences": [
        "[Use|Write] [at least|no fewer than] {n} sentences.", f"[The|Your] {REPLY} [needs|must have] {{n}} sentences or more.",
        "[Answer|Reply|Respond] with {n} or more sentences.", "Minimum {n} sentences[.| please.]",
        "[Do not|Don't] stop before {n} sentences."],
    "paragraphs": [
        "[Write|Use] [exactly |]{n} paragraphs[.|, with a blank line between them.]", f"[Split|Divide|Organize] [the|your] {REPLY} into {{n}} paragraphs.",
        "[Answer|Reply|Respond] in [exactly |]{n} paragraphs.", "I [want|need] [exactly |]{n} paragraphs[.|, separated by empty lines.]",
        f"[The|Your] {REPLY} [must|should] [have|be] {{n}} paragraphs [long|in total]."],
    "bullets": [
        "[Use|Include|Write] [exactly |]{n} bullet points.", f"[The|Your] {REPLY} [must|should] [have|include] {{n}} [bullets|bullet points], [no more and no less|not more].",
        "[Answer|Reply|Respond] with a [bulleted list|bullet list] of {n} [items|points].", "Give me {n} [bullets|bullet points][.| in markdown.]",
        "[Organize|Present] it as {n} bullet points[.|, each on its own line.]"],
    "include": [
        "[Include|Use|Mention] [the words|the keywords|these words]: {w}.", f"[The|Your] {REPLY} [must|should|has to] [mention|contain|use]: {{w}}.",
        "Make sure [to use|you include|you mention] {w}.", "[Work in|Add] [the following words|these keywords] [somewhere|at some point]: {w}.",
        "Keywords [to use|that must appear]: {w}.", "Write it [using|with] the words {w}."],
    "avoid": [
        "[Do not|Don't|Never] [use|write|mention|say] [the words|these words|the following]: {w}.", "Avoid [the words|these words|the keywords]: {w}.",
        f"[The|Your] {REPLY} [must not|should not|cannot] [contain|include|use]: {{w}}.", "[Forbidden|Banned] words: {w}.",
        "[Answer|Reply|Respond|Write it] without [using|saying|the words] {w}.", "Leave out [these words|the words] {w}."],
    "repeat_word": [
        "[Use|Write|Repeat] the word \"{w}\" [at least {n} times|{n} times or more|{n}+ times].", "The word [\"{w}\"|{w}] [must|should] [appear|show up|occur] {n} times or more.",
        "[Mention|Include] \"{w}\" [at least {n} times|no fewer than {n} times].", "[Make sure|Ensure] [\"{w}\"|{w}] [appears|shows up|is used] at least {n} times."],
    "lowercase": [
        "[Use|Write in|Answer in|Respond in] [only |]lowercase[.| letters.| only.]", "[Write|Type] [everything|it all|the whole text] in [lowercase|lower case|small letters].",
        "[Do not|Don't|Never] use [any capital letters|capitals|uppercase letters].", f"[The|Your] [whole|full|complete] {REPLY} [must|should|has to] be [lowercase|lower case|in small letters].",
        "[No capital letters|No capitals|No uppercase][.| please.| anywhere.|, not even for names.]", "All lowercase[.| please.|, with no capitals.]",
        "[Avoid|Skip] [capital letters|capitals|uppercase] [completely|entirely|altogether]."],
    "uppercase": [
        "[Use|Write in|Answer in|Respond in] [only |]capital letters[.| only.]", "[Write|Type] [everything|it all|the whole text] in [uppercase|upper case|all caps|capitals].",
        "[Do not|Don't|Never] use [any lowercase letters|small letters|lower case].", f"[The|Your] [whole|full|complete] {REPLY} [must|should|has to] be [uppercase|in capitals|in all caps].",
        "All caps[.| please.| only.]", "[Capital letters|Uppercase|Capitals] only[.| please.]", "[No lowercase|No small letters][.| please.| anywhere.]"],
    "no_commas": [
        "[Do not|Don't|Never] use [commas|a comma|any comma][.| please.| at all.]", "[Avoid|Skip] commas[.| completely.| entirely.]",
        "[Answer|Reply|Respond|Write] without [commas|any commas|a single comma].", "No commas[.| please.| allowed.| anywhere.]",
        f"[The|Your] {REPLY} [must|should] [have no|contain no|be free of] commas."],
    "closing": [
        f"[End|Finish|Close|Conclude] [the|your] {REPLY} with [this sentence|the sentence|the phrase|these words]: {{s}}", "[End|Finish|Close] with: {s}",
        "The [last|final] [sentence|line|words] [must|should] be: {s}", "Your [last|final] [sentence|line] [must|should] be \"{s}\" [and nothing after it|with nothing after it].",
        "[Stop|Say nothing more] after [the sentence|this sentence]: {s}"],
    "quotes": [
        f"[Put|Place|Wrap] [the|your] [whole|full|complete] {REPLY} [in|inside|between] [double quotes|quotation marks|double quotation marks].",
        "[Start|Begin] and [end|finish] with a [double quote|quotation mark|double quotation mark].", "[Write|Give] [everything|it all] [in|inside] [double quotes|quotation marks].",
        f"[The|Your] {REPLY} [must|should] be [in|enclosed in|surrounded by] [double quotes|quotation marks|double quotation marks].",
        "Use [double quotes|quotation marks] around [everything|the whole text]."],
    "postscript": [
        "[Add|Include|Write] a [postscript|P.S.|short P.S.] [at the end|after the main text|as the last line].", "[End|Finish|Close] with a [P.S.|postscript|postscript starting with P.S.]",
        "[The|Your] last [line|paragraph] [must|should] [start|begin] with P.S.", "Do not forget a [P.S.|postscript] [at the end|at the bottom]."],
    "highlight": [
        "[Highlight|Emphasize|Mark] [at least {n}|{n} or more] [words|parts|phrases] [with asterisks|in markdown|with *asterisks*].", "[Put|Place] {n} or more [words|key terms] between asterisks[.|, like *this*.]",
        "Use markdown [emphasis|italics|highlighting] [at least {n} times|{n} times or more][.|, like *this*.]", "[Show|Set] [at least {n}|{n} or more] [important words|key terms] in *italics*."],
}
EDITS = ("lowercase", "uppercase", "no_commas", "closing", "quotes", "postscript", "highlight")
LEADS = ["", "", "", "", "", "Please note: ", "One rule: ", "Important: ", "Also: ", "Requirement: "]


def expand(pattern: str, rng: random.Random) -> str:
    """One sentence from a pattern, with every [a|b] replaced by one of its options."""
    return re.sub(r"\[([^\[\]]*\|[^\[\]]*)\]", lambda m: rng.choice(m.group(1).split("|")), pattern)


def sentence(kind: str, values: dict, rng: random.Random) -> str:
    return rng.choice(LEADS) + expand(rng.choice(PATTERNS[kind]), rng).format(**values)
