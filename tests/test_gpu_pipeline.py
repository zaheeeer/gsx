"""CPU tests of colab/gsx_gpu.py and colab/build_caches.py.

A FakeEngine replaces the model, so every phase runs end to end: shards, resume,
batch halving after out-of-memory errors, verification, the determinism check,
the summary, packaging, and cache building. The Engine class itself needs a GPU and
is exercised by the smoke test of the notebook.
"""
import json
import math
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "colab"))
sys.path.insert(0, ROOT)

import gsx_gpu as g  # noqa: E402
from shards import Manifest  # noqa: E402

QWEN = ("<|im_start|>system\n{sys}<|im_end|>\n"
        "<|im_start|>user\nSentence: shot one<|im_end|>\n<|im_start|>assistant\nEND<|im_end|>\n"
        "<|im_start|>user\nSentence: {s}<|im_end|>\n<|im_start|>assistant\n")


class FakeOOM(Exception):
    pass


ABSA_RULES = (("pasta", ("FOOD#QUALITY", "negative")), ("waiter", ("SERVICE#GENERAL", "positive")),
              ("price", ("RESTAURANT#PRICES", "negative")))
NER_RULES = (("Lisbon", ("lisbon", "LOC")), ("Maria", ("maria", "PER")), ("Acme", ("acme", "ORG")))


def gold_for(sentence, workload):
    rules = ABSA_RULES if workload == "absa_acs" else NER_RULES
    return [t for word, t in rules if word in sentence]


class FakeEngine:
    created = []

    def __init__(self, model_id, role, fp32=False, prefix_cache=True):
        self.model_id, self.role = model_id, role
        self.prefixes, self.info = {}, {"model": model_id, "role": role}
        self.oom_types = (FakeOOM,)
        self.max_batch = 4 if "oom" in model_id else 10 ** 6
        FakeEngine.created.append(model_id)

    def chat(self, msgs):
        return "".join(f"[{m['role']}] {m['content']}\n" for m in msgs) + "[assistant]"

    def encode(self, text):
        return [ord(c) for c in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)

    def set_prefix(self, key, prompts):
        self.prefixes[key] = {"enabled": True, "checked": False, "ids": [0] * 40, "caches": {}}

    def check_prefix(self, key, prompts, kind, workload, K, max_new_tokens):
        st = self.prefixes[key]
        if st["checked"]:
            return None
        agree = g.validate_prefix(st, lambda: 1, lambda a, b: 1.0, 0.8)
        return {"agreement": agree, "enabled": st["enabled"], "prefix_tokens": 40, "sample": 2}

    def drop_caches(self):
        pass

    def free(self):
        pass

    def peak_gb(self):
        return 0.0

    def close(self):
        pass

    def _workload(self, prompt):
        return "absa_acs" if "CATEGORY" in prompt else "ner"

    def generate(self, prompts, max_new_tokens, key=None, stop=True):
        if len(prompts) > self.max_batch:
            raise FakeOOM()
        rows = []
        for p in prompts:
            sent = p.rsplit("Sentence: ", 1)[1].split("\n")[0]
            tuples = gold_for(sent, self._workload(p))
            if self.role == "proxy":  # the proxy misses the second tuple, adds a false one
                tuples = tuples[:1] + ([("AMBIENCE#GENERAL", "positive")]
                                       if "pasta" in sent else [])
            text = "\n".join([f"{a} | {b}" for a, b in tuples] + ["END"])
            ids = self.encode(text)
            rows.append({"ids": ids, "lp": [math.log(0.9)] * len(ids),
                         "eos_p": [0.05] * (len(ids) + 1), "eos_stop": True,
                         "eos_step_lp": math.log(0.9), "in_tokens": len(p),
                         "computed_tokens": len(p) // 4})
        return rows

    def yes_no(self, prompts, key=None):
        """Correct answers for the v2 prompts; the v1 prompt answers Yes only when the
        line is the whole output, as the real oracle tended to read it."""
        margins = []
        for p in prompts:
            sent = p.rsplit("Sentence: ", 1)[1].split("\n")[0]
            gold = {(x.lower(), y) for x, y in gold_for(sent, self._workload(p))}
            if 'Question: Is "' in p:
                a = p.split('Question: Is "', 1)[1].split('"', 1)[0]
                b = p.split("of type ", 1)[1].split(" ", 1)[0]
            elif "Question: Does the sentence express a " in p:
                b = p.split("express a ", 1)[1].split(" ", 1)[0]
                a = p.split("aspect category ", 1)[1].split("?", 1)[0]
            else:
                cand = p.split("Candidate line: ", 1)[1].split("\n")[0]
                a, b = [x.strip() for x in cand.split("|")]
            ok = (a.lower(), b) in gold
            if "Is the candidate line a correct output" in p:
                ok = ok and len(gold) == 1
            margins.append(1.0 if ok else -1.0)
        return margins, [len(p) for p in prompts], [len(p) // 4 for p in prompts]


def test_shared_prefix_cuts_after_last_shared_turn():
    a = QWEN.format(sys="Extract.", s="The pasta was cold.")
    b = QWEN.format(sys="Extract.", s="Nice patio.")
    pre = g.shared_prefix([a, b])
    assert pre.endswith("END<|im_end|>\n") and a.startswith(pre) and b.startswith(pre)
    assert a[len(pre):].startswith("<|im_start|>user\nSentence: The pasta")
    assert g.shared_prefix(["no turns here", "no turns there"]) is None


def test_build_batch_middle_padding_and_rows():
    ids, mask, full, comp = g.build_batch([9, 9, 9], [[1, 2], [3, 4, 5, 6]], 0)
    assert ids == [[9, 9, 9, 0, 0, 1, 2], [9, 9, 9, 3, 4, 5, 6]]
    assert mask[0] == [1, 1, 1, 0, 0, 1, 1] and full == [5, 7] and comp == [2, 4]
    ids, mask, _, _ = g.build_batch([], [[1], [2, 3]], 0)
    assert ids == [[0, 1], [2, 3]] and mask == [[0, 1], [1, 1]]  # plain left padding
    rows = g.rows_from_generation([[5, 6, 99, 0], [7, 8, 9, 10]], [[-0.1] * 4, [-0.2] * 4],
                                  [[0.0] * 4, [0.1] * 4], [5, 7], [2, 4], {99, 0})
    assert rows[0]["ids"] == [5, 6] and rows[0]["eos_stop"] and rows[0]["eos_step_lp"] == -0.1
    assert rows[1]["ids"] == [7, 8, 9, 10] and not rows[1]["eos_stop"]
    assert len(rows[0]["eos_p"]) == 3 and len(rows[1]["eos_p"]) == 4


def test_validate_prefix_never_reenables_a_failed_cache():
    st = {"enabled": True, "checked": False}

    def run_fail():  # the cached call falls back and switches the cache off
        st["enabled"] = False
        return [1]

    assert g.validate_prefix(st, run_fail, lambda a, b: 1.0, 0.8) == 1.0
    assert st["enabled"] is False and st["checked"]
    st = {"enabled": True, "checked": False}
    g.validate_prefix(st, lambda: [1], lambda a, b: 0.5, 0.8)
    assert st["enabled"] is False
    st = {"enabled": True, "checked": False}
    g.validate_prefix(st, lambda: [1], lambda a, b: 0.9, 0.8)
    assert st["enabled"] is True


def test_run_batches_halves_after_oom():
    calls = []

    def fn(part):
        calls.append(len(part))
        if len(part) > 3:
            raise FakeOOM()
        return [x * 2 for x in part]

    assert g.run_batches(fn, list(range(10)), 8, "t", (FakeOOM,)) == [x * 2 for x in range(10)]
    assert calls[:3] == [8, 4, 2] and max(calls[3:]) <= 2


def test_auroc_matches_pairwise_definition():
    pos, neg = [0.9, 0.4, 0.4, 0.7], [0.4, 0.1, 0.8]
    pairs = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))
    assert abs(g.auroc(pos, neg) - pairs) < 1e-12


def _records(path, texts):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for i, t in enumerate(texts):
            f.write(json.dumps({"id": f"{os.path.basename(os.path.dirname(path))}-{i:06d}",
                                "text": t}) + "\n")


def _setup(out, **over):
    yelp = [f"The pasta was cold {i} and the waiter was kind." if i % 3 else
            f"The price of lunch {i} was fine." for i in range(40)]
    news = [f"Maria met Acme staff in Lisbon on day {i}." if i % 2 else
            f"Prices fell on day {i}." for i in range(40)]
    _records(os.path.join(out, "data", "yelp", "records.jsonl"), yelp)
    _records(os.path.join(out, "data", "agnews", "records.jsonl"), news)
    cfg = dict(g.DEFAULTS, out=out, workloads=["absa_acs", "ner"],
               proxies=["fake/P-small", "fake/P-oom"], oracle="fake/O", N=40, pool=40, shard=16,
               batch_proxy=8, batch_oracle=8, batch_verify=8, check_records=4,
               determinism_records=4, pilot_records=12)
    cfg.update(over)
    man = Manifest(os.path.join(out, "manifest.json"))
    man.update("config", {k: v for k, v in cfg.items() if k != "out"})
    FakeEngine.created.clear()
    return cfg, man


def test_full_pipeline_with_fake_engine(tmp_path):
    out = str(tmp_path / "GSX")
    cfg, man = _setup(out)
    g.phase_proxies(cfg, man, FakeEngine)
    g.phase_oracle(cfg, man, FakeEngine)
    assert FakeEngine.created == ["fake/P-small", "fake/P-oom", "fake/O"]
    for w in ("absa_acs", "ner"):
        pilot = json.load(open(os.path.join(out, "checks", f"verify_pilot_{w}.json")))
        assert pilot["chosen"] == "v2a" and man.data[f"verify_variant/{w}"] == "v2a"
        assert pilot["variants"]["v2a"]["j"] == 1.0
        if w == "absa_acs":  # two-tuple records expose the v1 reading
            assert pilot["variants"]["v1"]["j"] < 1.0
        assert not os.path.exists(os.path.join(out, "oracle", w, "verify"))
        for sub in ("proxy/%s/P-small" % w, "proxy/%s/P-oom" % w, "oracle/%s/extract" % w,
                    "oracle/%s/verify_v2a" % w):
            assert len(os.listdir(os.path.join(out, sub))) == 3  # 40 records / 16 per shard
        det = json.load(open(os.path.join(out, "checks", f"determinism_{w}.json")))
        assert det["agreement_batch1_no_cache"] == 1.0 and det["agreement_rerun"] == 1.0
    # resume: nothing left to do, so no model is loaded again
    g.phase_proxies(cfg, man, FakeEngine)
    g.phase_oracle(cfg, man, FakeEngine)
    assert len(FakeEngine.created) == 3
    s = g.phase_summary(cfg, man)
    absa = s["absa_acs"]
    assert absa["verify_yes_rate_on_oracle_tuples"] == 1.0
    assert absa["verify_yes_rate_on_other_candidates"] == 0.0
    assert 0 < absa["proxies"]["P-small"]["recall"] < 1 and absa["proxies"]["P-small"]["precision"] < 1
    z = g.phase_package(cfg, man)
    names = zipfile.ZipFile(z).namelist()
    assert "manifest.json" in names and "summary.json" in names
    assert any(n.startswith("oracle/ner/verify_v2a/") for n in names)
    assert absa["verify_variant"] == "v2a" and absa["verify_stats"]["j"] == 1.0
    from build_caches import build
    from gsx import Cache
    paths = build(out)
    assert len(paths) == 4
    c = Cache.load(paths[0])
    assert c.N == 40 and c.M > 0 and c.meta["missing_checks"] == 0
    assert c.meta["verify_variant"] == "v2a"
    # per-tuple Verify cost equals the full prompt tokens plus one weighted output token
    assert all(v > 0 for v in (c.verify_base[c.cand_rec] + c.verify_inc))
    assert (c.verify_inc > g.W_OUT).all()  # the candidate text is outside the shared prefix


def test_second_run_reuses_extraction_and_v1_answers(tmp_path):
    """Stage 1 of the rerun: the first run's v1 answers exist; the pilot reads them, picks
    v2a, and only the verification is recomputed."""
    out = str(tmp_path / "GSX")
    cfg, man = _setup(out, verify_variant="v1")
    g.phase_proxies(cfg, man, FakeEngine)
    g.phase_oracle(cfg, man, FakeEngine)
    assert os.path.isdir(os.path.join(out, "oracle", "ner", "verify"))
    stamp = {w: sorted(os.listdir(os.path.join(out, "oracle", w, "extract")))
             for w in ("absa_acs", "ner")}
    cfg2 = dict(cfg, verify_variant=None)
    FakeEngine.created.clear()
    g.phase_oracle(cfg2, man, FakeEngine)
    assert FakeEngine.created == ["fake/O"]
    for w in ("absa_acs", "ner"):
        pilot = json.load(open(os.path.join(out, "checks", f"verify_pilot_{w}.json")))
        assert pilot["variants"]["v1"]["source"] == "stored" and pilot["chosen"] == "v2a"
        assert len(os.listdir(os.path.join(out, "oracle", w, "verify_v2a"))) == 3
        assert sorted(os.listdir(os.path.join(out, "oracle", w, "extract"))) == stamp[w]
    s = g.phase_summary(cfg2, man)
    assert s["ner"]["verify_stats_v1_same_records"]["j"] <= s["ner"]["verify_stats"]["j"]


def test_prepare_keeps_an_existing_pool(tmp_path):
    out = str(tmp_path / "GSX")
    _records(os.path.join(out, "data", "yelp", "records.jsonl"), ["a b c d e f food"] * 5)
    cfg = dict(g.DEFAULTS, out=out, workloads=["absa_acs"], pool=10, N=5)
    man = Manifest(os.path.join(out, "manifest.json"))
    g.phase_prepare(cfg, man)  # must not try to download or resample
    assert len(open(os.path.join(out, "data", "yelp", "records.jsonl")).readlines()) == 5


def test_self_test_runs():
    g.self_test()


def test_hub_revision_reads_the_snapshot_folder(monkeypatch):
    import types
    fake = types.ModuleType("huggingface_hub")
    fake.try_to_load_from_cache = lambda repo, fn: os.path.join(
        "/cache", "models--Qwen--X", "snapshots", "abc123", fn)
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake)
    assert g.hub_revision("Qwen/X") == "abc123"
    fake.try_to_load_from_cache = lambda repo, fn: None
    assert g.hub_revision("Qwen/X") is None  # no snapshot, and HfApi is missing


def test_pilot_rule_prefers_free_reuse_within_tolerance():
    # v1 within the tolerance of the best: keep the stored answers (no GPU time)
    assert g.choose_variant({"v2a": 0.70, "v2b": 0.71, "v2c": 0.60, "v1": 0.695}) == "v1"
    # a new wording clearly better: first tied wording in pilot order
    assert g.choose_variant({"v2a": 0.80, "v2b": 0.81, "v2c": 0.70, "v1": 0.60}) == "v2a"
    assert g.choose_variant({"v2a": 0.70, "v2b": 0.75, "v2c": 0.80, "v1": 0.60}) == "v2c"
    assert g.choose_variant({"v2a": 0.5, "v2b": 0.5, "v2c": 0.5}) == "v2a"  # no stored v1


def test_verify_proxy_set_cannot_change_between_stages(tmp_path):
    out = str(tmp_path / "GSX")
    cfg, man = _setup(out)
    g.phase_proxies(cfg, man, FakeEngine)
    g.phase_oracle(cfg, man, FakeEngine)
    assert man.data["verify_proxies/ner"] == ["fake/P-small", "fake/P-oom"]
    narrower = dict(cfg, proxies=["fake/P-small"])
    FakeEngine.created.clear()
    try:
        g.phase_oracle(narrower, man, FakeEngine)
        raise AssertionError("the proxy guard did not stop the run")
    except SystemExit as exc:
        assert "keep the same proxies" in str(exc)
    assert FakeEngine.created == []  # stopped before any model was loaded
