import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "colab"))

from prompts import (WORKLOADS, canonical_tuple, extraction_messages, keep_sentence,  # noqa: E402
                     parse_output, split_sentences, verify_messages)
from shards import Manifest, chunks, read_shards, shard_done, write_shard  # noqa: E402


def test_parse_acs_valid_invalid_and_end():
    text = ("FOOD#QUALITY | positive\nfood#quality | positive\nSERVICE#GENERAL | Negative\n"
            "MADEUP#CAT | positive\nPRICES | positive\nEND\nAMBIENCE#GENERAL | positive")
    tuples, idx, ended = parse_output("absa_acs", text, "any sentence")
    assert tuples == [("FOOD#QUALITY", "positive"), ("SERVICE#GENERAL", "negative")]
    assert idx == [0, 2] and ended


def test_parse_ats_requires_span_in_sentence():
    s = "The patio is lovely, though the music was far too loud."
    text = "patio | positive\nMusic | negative\nwine list | positive\nEND"
    tuples, _, ended = parse_output("absa_ats", text, s)
    assert tuples == [("patio", "positive"), ("music", "negative")] and ended


def test_parse_ner_types_and_cap():
    s = "A B C D E F G H I J met in Paris."
    text = "\n".join(f"{c} | PER" for c in "ABCDEFGHIJ") + "\nParis | LOC\nEND"
    tuples, _, ended = parse_output("ner", text, s, K=8)
    assert len(tuples) == 8 and not ended  # stops at K before reaching END
    assert canonical_tuple("ner", "Paris | CITY", s) is None


def test_messages_have_shots_and_final_question():
    msgs = extraction_messages("absa_acs", "Great tacos.")
    assert msgs[0]["role"] == "system" and msgs[-1]["content"] == "Sentence: Great tacos."
    assert sum(m["role"] == "assistant" for m in msgs) == len(WORKLOADS["absa_acs"]["shots"])
    v = verify_messages("ner", "Paris is big.", ("paris", "LOC"))
    assert "Candidate line: Paris | LOC" in v[-1]["content"]
    assert "Candidate line: \n" in verify_messages("ner", "Paris is big.", None, "v1")[-1]["content"]
    assert verify_messages("ner", "Paris is big.", None)[-1]["content"].endswith("Candidate line:  | ")
    q = verify_messages("ner", "Paris is big.", ("paris", "LOC"), "v2c")[-1]["content"]
    assert q.endswith('Question: Is "Paris" a named entity of type LOC (location) in this sentence?')


def test_sentence_split_and_filter():
    sents = split_sentences("The food was great. The waiter forgot us! We left.\\nNice patio?")
    assert sents[:2] == ["The food was great.", "The waiter forgot us!"]
    assert keep_sentence("The waiter forgot our order twice tonight.", "yelp")
    assert not keep_sentence("We drove home after the long game ended.", "yelp")
    assert not keep_sentence("Too short.", "agnews")


def test_shards_roundtrip_and_resume(tmp_path):
    root = str(tmp_path / "phase")
    rows = [{"id": i, "v": [1, 2]} for i in range(5)]
    for k, part in chunks(rows, 2):
        write_shard(root, k, part)
    assert shard_done(root, 0, 2) and shard_done(root, 2, 1) and not shard_done(root, 3, 1)
    assert not shard_done(root, 0, 3)  # wrong expected size means redo
    assert read_shards(root) == rows
    with open(os.path.join(root, "shard_00001.jsonl"), "w") as f:
        f.write('{"id": 2}\n{"broken"')  # simulate a truncated file
    assert not shard_done(root, 1, 2)


def test_manifest_accumulates(tmp_path):
    m = Manifest(str(tmp_path / "manifest.json"))
    m.add_time("proxy/x", 1.5)
    m.add_time("proxy/x", 2.0)
    m2 = Manifest(str(tmp_path / "manifest.json"))
    assert m2.data["gpu_seconds"]["proxy/x"] == 3.5
    json.dumps(m2.data)


def test_verify_prompt_shows_spans_as_written():
    from prompts import surface_form
    s = "Shares of Brightline  Foods rose in LISBON."
    assert surface_form("ner", ("brightline foods", "ORG"), s) == ("Brightline  Foods", "ORG")
    assert surface_form("ner", ("lisbon", "LOC"), s) == ("LISBON", "LOC")
    assert surface_form("absa_acs", ("FOOD#QUALITY", "negative"), s) == ("FOOD#QUALITY", "negative")
    assert surface_form("ner", ("madrid", "LOC"), s) == ("madrid", "LOC")  # not found: unchanged
    v = verify_messages("ner", s, ("lisbon", "LOC"))
    assert "Candidate line: LISBON | LOC" in v[-1]["content"]
