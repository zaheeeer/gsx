"""Workload definitions: instructions, few-shot examples, parsing, canonicalization.

Pure Python (no torch), so the parsing logic is unit-tested outside Colab.
Every model output is a sequence of lines "field1 | field2", terminated by a
line "END". A tuple is kept only if it passes the workload's validity rules,
and each record keeps at most K tuples.

The few-shot sentences below were written for this artifact; they are not
taken from any dataset.
"""
from __future__ import annotations

import re

K_DEFAULT = 8
SENTIMENTS = ("positive", "negative", "neutral")
ABSA_CATEGORIES = (
    "RESTAURANT#GENERAL", "RESTAURANT#PRICES", "RESTAURANT#MISCELLANEOUS",
    "FOOD#QUALITY", "FOOD#PRICES", "FOOD#STYLE_OPTIONS",
    "DRINKS#QUALITY", "DRINKS#PRICES", "DRINKS#STYLE_OPTIONS",
    "AMBIENCE#GENERAL", "SERVICE#GENERAL", "LOCATION#GENERAL",
)
NER_TYPES = ("PER", "ORG", "LOC", "MISC")

WORKLOADS = {
    "absa_acs": {
        "corpus": "yelp",
        "task": (
            "Extract every (aspect category, sentiment) pair expressed in the restaurant review "
            "sentence. Allowed categories: " + ", ".join(ABSA_CATEGORIES) + ". Allowed sentiments: "
            "positive, negative, neutral. Output one pair per line as 'CATEGORY | sentiment', "
            "with no other text, then a final line 'END'. If the sentence expresses no opinion "
            "about the restaurant, output only 'END'."),
        "shots": [
            ("The pasta was cold but the waiter apologized right away.",
             ["FOOD#QUALITY | negative", "SERVICE#GENERAL | positive"]),
            ("Way too expensive for such tiny portions.",
             ["RESTAURANT#PRICES | negative", "FOOD#STYLE_OPTIONS | negative"]),
            ("We parked across the street and walked in around noon.", []),
        ],
    },
    "absa_ats": {
        "corpus": "yelp",
        "task": (
            "Extract every (aspect term, sentiment) pair from the restaurant review sentence. "
            "An aspect term is a word or phrase copied exactly from the sentence that names "
            "something the writer evaluates. Allowed sentiments: positive, negative, neutral. "
            "Output one pair per line as 'aspect term | sentiment', with no other text, then a "
            "final line 'END'. If there is no aspect term, output only 'END'."),
        "shots": [
            ("The pasta was cold but the waiter apologized right away.",
             ["pasta | negative", "waiter | positive"]),
            ("The patio is lovely, though the music was far too loud.",
             ["patio | positive", "music | negative"]),
            ("We parked across the street and walked in around noon.", []),
        ],
    },
    "ner": {
        "corpus": "agnews",
        "task": (
            "Extract every named entity from the news sentence with its type. Allowed types: "
            "PER (person), ORG (organization), LOC (location), MISC (other named entity such as "
            "an event, nationality, or product). Copy each entity exactly from the sentence. "
            "Output one entity per line as 'entity | TYPE', with no other text, then a final "
            "line 'END'. If there is no named entity, output only 'END'."),
        "shots": [
            ("Shares of Brightline Foods rose after the company opened an office in Lisbon.",
             ["Brightline Foods | ORG", "Lisbon | LOC"]),
            ("Maria Okafor will lead the delegation to the Geneva talks next week.",
             ["Maria Okafor | PER", "Geneva | LOC"]),
            ("Prices of fresh vegetables fell sharply this spring.", []),
        ],
    },
}

SYSTEM = "You are a careful information extraction system. Follow the output format exactly."


def extraction_messages(workload: str, sentence: str):
    w = WORKLOADS[workload]
    msgs = [{"role": "system", "content": SYSTEM + " " + w["task"]}]
    for text, lines in w["shots"]:
        msgs.append({"role": "user", "content": f"Sentence: {text}"})
        msgs.append({"role": "assistant", "content": "\n".join([*lines, "END"])})
    msgs.append({"role": "user", "content": f"Sentence: {sentence}"})
    return msgs


def surface_form(workload: str, candidate: tuple, sentence: str) -> tuple:
    """The candidate as a verification prompt shows it. Canonical tuples lowercase
    entity spans and aspect terms; the prompt shows the span as written in the sentence,
    because the instructions ask for spans copied exactly."""
    first, second = candidate
    if workload in ("ner", "absa_ats"):
        words = first.split()
        if words:
            m = re.search(r"\s+".join(re.escape(x) for x in words), sentence, flags=re.IGNORECASE)
            if m:
                first = m.group(0)
    return first, second


VERIFY_VARIANTS = ("v2a", "v2b", "v2c", "v1")  # pilot order; v1 is the first run's prompt
VERIFY_SYSTEM = ("You are a careful information extraction system. You check single lines of "
                 "extraction output against the sentence they come from.")
# The fixed instructions live in the system message: the pipeline caches that message on the
# GPU once per batch size, so only the sentence and the candidate are computed per call.
VERIFY_LINE_RULE = (" A correct output for a sentence can contain several lines, or none. You "
                    "see a sentence and one candidate line. Answer Yes if the candidate line is "
                    "one of the lines of a correct output for the sentence, and No otherwise. "
                    "Answer with one word.")
VERIFY_EXAMPLE = (" For example, if a correct output has the two lines 'A | x' and 'B | y', the "
                  "answer is Yes for 'A | x' and for 'B | y', and No for 'A | y'.")
VERIFY_CLAIM_RULE = (" You see a sentence and one question about it. Answer the question with "
                     "Yes or No, in one word.")
NER_TYPE_NAMES = {"PER": "person", "ORG": "organization", "LOC": "location",
                  "MISC": "other named entity"}


def verify_dir(variant: str) -> str:
    """Output folder of a verification prompt variant (v1 kept its original name)."""
    return "verify" if variant == "v1" else f"verify_{variant}"


def verify_messages_v1(workload: str, sentence: str, candidate: tuple | None):
    """The verification prompt of the first run, kept for reproducibility. Its question
    ('a correct output') can be read as asking whether the line is the whole output."""
    w = WORKLOADS[workload]
    if candidate is None:
        cand = ""
    else:
        first, second = surface_form(workload, candidate, sentence)
        cand = f"{first} | {second}"
    return [
        {"role": "system", "content": SYSTEM + " " + w["task"]},
        {"role": "user", "content": (
            f"Sentence: {sentence}\nCandidate line: {cand}\n"
            "Is the candidate line a correct output for this sentence under the instructions? "
            "Answer Yes or No.")},
    ]


def _claim(workload: str, first: str, second: str) -> str:
    if workload == "ner":
        name = NER_TYPE_NAMES.get(second, "")
        return f'Question: Is "{first}" a named entity of type {second} ({name}) in this sentence?'
    if workload == "absa_acs":
        return (f"Question: Does the sentence express a {second} opinion about the aspect "
                f"category {first}?")
    return f'Question: Does the writer express a {second} opinion about "{first}"?'


def verify_parts(workload: str, sentence: str, candidate: tuple | None,
                 variant: str = "v2a") -> tuple:
    """(system text, shared user text, candidate text) of a verification prompt. The shared
    user text is the sentence line and the candidate text comes last, so all candidates of a
    record share the prompt up to the candidate text. candidate=None leaves the candidate's
    fields empty; that prompt's length is the per-call base cost.

    v2a asks whether the line is one of the lines of a correct output; v2b adds a generic
    example of that reading; v2c asks a yes/no question about the claim the line makes."""
    if variant not in ("v2a", "v2b", "v2c"):
        raise ValueError(f"unknown verification variant {variant}")
    w = WORKLOADS[workload]
    first, second = ("", "") if candidate is None else surface_form(workload, candidate, sentence)
    system = VERIFY_SYSTEM + " The extraction task: " + w["task"]
    shared = f"Sentence: {sentence}\n"
    if variant == "v2c":
        return system + VERIFY_CLAIM_RULE, shared, _claim(workload, first, second)
    system += VERIFY_LINE_RULE + (VERIFY_EXAMPLE if variant == "v2b" else "")
    return system, shared, f"Candidate line: {first} | {second}"


def verify_messages(workload: str, sentence: str, candidate: tuple | None,
                    variant: str = "v2a"):
    """Yes/No verification of one candidate tuple with the given prompt variant."""
    if variant == "v1":
        return verify_messages_v1(workload, sentence, candidate)
    system, shared, cand = verify_parts(workload, sentence, candidate, variant)
    return [{"role": "system", "content": system},
            {"role": "user", "content": shared + cand}]


_SPACES = re.compile(r"\s+")
_EDGE_PUNCT = " \t\"'`.,;:!?()[]{}"


def _norm_span(s: str) -> str:
    return _SPACES.sub(" ", s.strip().strip(_EDGE_PUNCT)).strip()


def canonical_tuple(workload: str, line: str, sentence: str):
    """Canonical tuple for one output line, or None if the line is invalid."""
    if "|" not in line:
        return None
    left, right = line.split("|", 1)
    left, right = _norm_span(left), _norm_span(right)
    if not left or not right:
        return None
    if workload == "absa_acs":
        cat = left.upper().replace(" ", "")
        sent = right.lower()
        if cat not in ABSA_CATEGORIES or sent not in SENTIMENTS:
            return None
        return (cat, sent)
    if workload == "absa_ats":
        term = left.lower()
        sent = right.lower()
        if sent not in SENTIMENTS or term not in _SPACES.sub(" ", sentence.lower()):
            return None
        return (term, sent)
    if workload == "ner":
        ent = left
        typ = right.upper()
        if typ not in NER_TYPES or ent.lower() not in _SPACES.sub(" ", sentence.lower()):
            return None
        return (ent.lower(), typ)
    raise ValueError(f"unknown workload {workload!r}")


def parse_output(workload: str, text: str, sentence: str, K: int = K_DEFAULT):
    """Parse model output into canonical tuples.

    Returns (tuples, line_index, ended): tuples is a de-duplicated list of at
    most K canonical tuples in output order, line_index[i] is the output line
    that produced tuples[i], and ended tells whether an END line was found.
    """
    tuples, line_index, seen = [], [], set()
    ended = False
    for i, raw in enumerate(text.split("\n")):
        line = raw.strip()
        if line.upper() == "END":
            ended = True
            break
        t = canonical_tuple(workload, line, sentence)
        if t is None or t in seen:
            continue
        seen.add(t)
        tuples.append(t)
        line_index.append(i)
        if len(tuples) >= K:
            break
    return tuples, line_index, ended


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")
RESTAURANT_WORDS = (
    "food", "restaurant", "waiter", "waitress", "server", "menu", "dish", "meal", "dinner",
    "lunch", "breakfast", "brunch", "pizza", "burger", "sushi", "taste", "delicious", "chef",
    "service", "staff", "table", "appetizer", "dessert", "drink", "cocktail", "wine", "beer",
    "coffee", "portion", "price", "ambiance", "atmosphere", "patio", "bar", "kitchen", "salad",
)


def split_sentences(text: str):
    text = text.replace("\\n", " ").replace("\n", " ")
    return [s.strip() for s in _SENT_SPLIT.split(text) if s.strip()]


def keep_sentence(sentence: str, corpus: str, min_words: int = 6, max_words: int = 50) -> bool:
    words = sentence.split()
    if not (min_words <= len(words) <= max_words):
        return False
    if corpus == "yelp":
        low = sentence.lower()
        return any(w in low for w in RESTAURANT_WORDS)
    return True
