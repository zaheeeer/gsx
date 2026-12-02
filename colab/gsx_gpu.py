"""GSX real-workload pipeline for one GPU (Google Colab T4).

Phases (each one resumes at the first unfinished shard, so rerun it after a disconnect):
  prepare    sample a fixed pool of sentences per corpus (Yelp reviews, AG News)
  benchmark  time the oracle on a few batches and estimate the hours for N records
  proxies    run every proxy model: tuples, per-tuple scores, missing-mass score, tokens
  oracle     with one model load: oracle extraction (the reference output), oracle
             verification of every proxy candidate, and a determinism check
  summary    quality and cost statistics of the run (CPU)
  package    one zip file with everything the analysis needs

Speed: the instructions and few-shot examples are identical in every prompt, so their
key/value cache is computed once per batch size and reused (prefix caching). Before a
prefix cache is used, a sample of prompts is run with and without it; if the outputs
disagree, the cache is switched off for that model and prompt type.
Memory: per-step log-probabilities are recorded during generation by a logits
processor, so full logits are never stored.
Everything that touches torch or transformers lives in the Engine class; the rest is
plain Python and is unit-tested without a GPU (tests/test_gpu_pipeline.py).
"""
from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from prompts import (K_DEFAULT, VERIFY_VARIANTS, WORKLOADS, canonical_tuple,  # noqa: E402
                     extraction_messages, keep_sentence, parse_output, split_sentences,
                     verify_dir, verify_messages, verify_parts)
from shards import Manifest, chunks, read_shards, shard_done, write_shard  # noqa: E402

DEFAULTS = {
    "workloads": ["absa_acs", "ner"],
    "proxies": ["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct",
                "Qwen/Qwen2.5-3B-Instruct"],
    "oracle": "Qwen/Qwen2.5-7B-Instruct",
    "N": 20000,            # records processed per workload (raise later; shards are reused)
    "pool": 60000,         # sentences sampled per corpus by prepare
    "shard": 512,          # records per shard; a multiple of every batch size
    "max_new_tokens": 96,
    "K": K_DEFAULT,
    "seed": 2026,
    "batch_proxy": 64,
    "batch_oracle": 32,
    "batch_verify": 64,
    "check_records": 16,   # prompts used to validate each prefix cache
    "determinism_records": 128,
    "pilot_records": 256,  # records used to choose the verification prompt
    "verify_variant": None,  # None: choose per workload with the pilot
    "fp32_proxies": False,
    "prefix_cache": True,
}
SMOKE = {"proxies": ["Qwen/Qwen2.5-0.5B-Instruct"], "oracle": "Qwen/Qwen2.5-1.5B-Instruct",
         "N": 48, "pool": 48, "shard": 16, "batch_proxy": 8, "batch_oracle": 8,
         "batch_verify": 8, "check_records": 8, "determinism_records": 8,
         "pilot_records": 16}
CORPORA = {
    "yelp": (["Yelp/yelp_review_full", "yelp_review_full"], "train", "text"),
    "agnews": (["fancyzhx/ag_news", "ag_news"], "train", "text"),
}
TURN_END = "<|im_end|>\n"   # end of a chat turn in the Qwen2.5 template
STOP_STRING = "\nEND"
W_OUT = 4.0                 # cost weight of an output token (paper, Section 2.3)


# ----------------------------------------------------------------- pure helpers
def short(model_id: str) -> str:
    return model_id.split("/")[-1].replace(".", "_")


def hub_revision(model_id: str):
    """Commit of the local snapshot of a Hub model (transformers 5 no longer sets
    config._commit_hash); falls back to the Hub's current revision, then to None."""
    try:
        from huggingface_hub import try_to_load_from_cache
        path = try_to_load_from_cache(model_id, "config.json")
        if isinstance(path, str):
            parts = os.path.normpath(path).split(os.sep)
            if "snapshots" in parts:
                return parts[parts.index("snapshots") + 1]
    except Exception:  # offline or an older huggingface_hub
        pass
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(model_id).sha
    except Exception:
        return None


def shared_prefix(prompts, turn_end=TURN_END):
    """Longest common prefix of the prompts, cut back to the end of a chat turn, so
    the boundary falls just before a special token. None if there is no such cut."""
    if len(prompts) < 2:
        return None
    pre = prompts[0]
    for p in prompts[1:]:
        n = min(len(pre), len(p))
        i = 0
        while i < n and pre[i] == p[i]:
            i += 1
        pre = pre[:i]
    cut = pre.rfind(turn_end)
    return pre[:cut + len(turn_end)] if cut >= 0 else None


def build_batch(prefix_ids, seqs, pad_id):
    """Rows of [prefix][padding][sequence] with the matching attention mask. With an
    empty prefix this is ordinary left padding. Returns ids, mask, full lengths, and
    the number of tokens each row computes beyond the cached prefix."""
    P = len(prefix_ids)
    S = max(len(s) for s in seqs)
    ids = [list(prefix_ids) + [pad_id] * (S - len(s)) + list(s) for s in seqs]
    mask = [[1] * P + [0] * (S - len(s)) + [1] * len(s) for s in seqs]
    return ids, mask, [P + len(s) for s in seqs], [len(s) for s in seqs]


def rows_from_generation(gen, lp, ep, full_lens, computed, stop_set):
    """Per-row generation records: the generated ids up to the first end token, the
    log-probability of each chosen token, and the end-of-sequence probability."""
    rows = []
    for b, ids in enumerate(gen):
        T = min(len(ids), len(lp[b]))
        stop = next((j for j in range(T) if ids[j] in stop_set), T)
        rows.append({"ids": ids[:stop], "lp": lp[b][:stop],
                     "eos_p": ep[b][:stop + 1] if stop < T else ep[b][:stop],
                     "eos_stop": stop < T, "eos_step_lp": lp[b][stop] if stop < T else None,
                     "in_tokens": int(full_lens[b]), "computed_tokens": int(computed[b])})
    return rows


def token_char_spans(tok, ids):
    """Decoded text and the character span of each generated token."""
    spans, prev = [], ""
    for i in range(len(ids)):
        cur = tok.decode(ids[:i + 1], skip_special_tokens=True)
        start = len(prev)
        if not cur.startswith(prev):
            start = 0
            while start < min(len(cur), len(prev)) and cur[start] == prev[start]:
                start += 1
        spans.append((start, len(cur)))
        prev = cur
    return prev, spans


def line_spans(text):
    out, pos = [], 0
    for line in text.split("\n"):
        out.append((pos, pos + len(line)))
        pos += len(line) + 1
    return out


def count_invalid(workload, text, sentence):
    n = 0
    for line in text.split("\n"):
        s = line.strip()
        if s.upper() == "END":
            break
        if s and canonical_tuple(workload, s, sentence) is None:
            n += 1
    return n


def score_proxy_output(tok, workload, sentence, res, K):
    """Tuples with scores s(t) = exp(mean token log-probability of the tuple's line) and
    the missing-mass score m(x) = 1 - P(END starts) - P(end of sequence)."""
    text, spans = token_char_spans(tok, res["ids"])
    tuples, line_idx, ended = parse_output(workload, text, sentence, K)
    lines = line_spans(text)
    lp = res["lp"]

    def tokens_in(span):
        lo, hi = span
        return [i for i, (s, e) in enumerate(spans) if e > lo and s < hi and text[s:e].strip()]

    scored = []
    for t, li in zip(tuples, line_idx):
        toks = tokens_in(lines[li])
        score = math.exp(sum(lp[i] for i in toks) / len(toks)) if toks else 0.0
        scored.append([t[0], t[1], round(min(max(score, 0.0), 1.0), 6)])
    m = 1.0
    end_line = next((i for i, (lo, hi) in enumerate(lines) if text[lo:hi].strip().upper() == "END"),
                    None)
    if end_line is not None:
        toks = tokens_in(lines[end_line])
        if toks:
            p = toks[0]
            m = 1.0 - math.exp(lp[p]) - (res["eos_p"][p] if p < len(res["eos_p"]) else 0.0)
    elif res["eos_stop"] and res["eos_step_lp"] is not None:
        m = 1.0 - math.exp(res["eos_step_lp"])
    m = min(max(m, 0.0), 1.0)
    row = {"tuples": scored, "m": round(m, 6), "ended": ended, "out_tokens": len(res["ids"]),
           "n_invalid": count_invalid(workload, text, sentence)}
    if not ended or row["n_invalid"]:
        row["raw"] = text[:300]
    return row


def oracle_row(tok, workload, sentence, res, K):
    text = tok.decode(res["ids"], skip_special_tokens=True)
    tuples, _, ended = parse_output(workload, text, sentence, K)
    row = {"tuples": [list(t) for t in tuples], "ended": ended, "out_tokens": len(res["ids"]),
           "n_invalid": count_invalid(workload, text, sentence)}
    if not ended or row["n_invalid"]:
        row["raw"] = text[:300]
    return row


def validate_prefix(st, run, compare, threshold):
    """Run the sample with the prefix cache, then without it, and keep the cache only if
    the cached run did not fall back and the outputs agree at the threshold."""
    st["enabled"] = True
    cached = run()
    cached_ok = st["enabled"]          # False if the cached call fell back to the plain path
    st["enabled"] = False
    plain = run()
    agree = compare(cached, plain)
    st["enabled"] = bool(cached_ok and agree >= threshold)
    st["checked"] = True
    return agree


def run_batches(fn, items, batch, label, oom_types=(), on_oom=None):
    """Apply fn to consecutive batches; halve the batch size after an out-of-memory error."""
    out, i = [], 0
    while i < len(items):
        part = items[i:i + batch]
        try:
            out.extend(fn(part))
            i += len(part)
        except oom_types:
            if on_oom is not None:
                on_oom()
            if batch == 1:
                raise
            batch = max(1, batch // 2)
            print(f"[{label}] out of GPU memory; batch size -> {batch}", flush=True)
    return out


def auroc(pos, neg):
    """Probability that a random positive outscores a random negative (ties count half)."""
    if not pos or not neg:
        return None
    allv = sorted([(v, 1) for v in pos] + [(v, 0) for v in neg])
    ranks, i = {}, 0
    rank_sum = 0.0
    while i < len(allv):
        j = i
        while j < len(allv) and allv[j][0] == allv[i][0]:
            j += 1
        avg = (i + j + 1) / 2.0
        rank_sum += avg * sum(1 for k in range(i, j) if allv[k][1] == 1)
        i = j
    n1, n0 = len(pos), len(neg)
    return (rank_sum - n1 * (n1 + 1) / 2.0) / (n1 * n0)


# ----------------------------------------------------------------------- engine
def _as_list(x):
    if x is None:
        return []
    return [x] if isinstance(x, int) else list(x)


class Engine:
    """One loaded model. Every torch and transformers call of the pipeline is here."""

    def __init__(self, model_id, role, fp32=False, prefix_cache=True):
        import torch
        import transformers
        from packaging import version
        from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
        self.torch = torch
        self.model_id, self.role = model_id, role
        tok = AutoTokenizer.from_pretrained(model_id)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        dtype = torch.float32 if fp32 else torch.float16
        key = ("dtype" if version.parse(transformers.__version__) >= version.parse("4.56.0")
               else "torch_dtype")
        kw = {key: dtype, "device_map": {"": 0}, "low_cpu_mem_usage": True}
        if role == "oracle":
            from transformers import BitsAndBytesConfig
            kw["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        torch.cuda.reset_peak_memory_stats()
        self.model = AutoModelForCausalLM.from_pretrained(model_id, **kw).eval()
        eos = set(_as_list(self.model.generation_config.eos_token_id)) | set(_as_list(tok.eos_token_id))
        self.eos_ids = sorted(eos)
        self.pad_id = tok.pad_token_id
        self.stop_set = set(self.eos_ids) | {self.pad_id}
        # A clean greedy configuration: no sampling defaults or penalties from the model card.
        self.model.generation_config = GenerationConfig(
            do_sample=False, eos_token_id=self.eos_ids, pad_token_id=self.pad_id)
        self.tok = tok
        self.yes_id, self.no_id = self.encode("Yes")[0], self.encode("No")[0]
        self.prefixes = {}
        self.use_prefix_cache = prefix_cache
        self.stop_strings_ok = True
        self.oom_types = (torch.cuda.OutOfMemoryError,)
        self.info = {"model": model_id, "role": role, "dtype": str(dtype).replace("torch.", ""),
                     "quantization": "nf4-4bit" if role == "oracle" else None,
                     "revision": (getattr(self.model.config, "_commit_hash", None)
                                  or hub_revision(model_id)),
                     "eos_ids": self.eos_ids, "pad_id": self.pad_id,
                     "yes_no_ids": [self.yes_id, self.no_id],
                     "yes_no_single_token": [len(self.encode("Yes")) == 1,
                                             len(self.encode("No")) == 1]}

    # text helpers
    def chat(self, msgs):
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    def encode(self, text):
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def decode(self, ids, skip_special_tokens=True):
        return self.tok.decode(ids, skip_special_tokens=skip_special_tokens)

    # prefix caching
    def set_prefix(self, key, sample_prompts):
        self.drop_caches()
        text = shared_prefix(sample_prompts) if self.use_prefix_cache else None
        ids = self.encode(text) if text else []
        self.prefixes[key] = ({"text": text, "ids": ids, "caches": {}, "enabled": True,
                               "checked": False} if len(ids) >= 32 else None)

    def _suffix_ids(self, st, prompt):
        if not prompt.startswith(st["text"]):
            return None
        suf = self.encode(prompt[len(st["text"]):])
        return suf if self.encode(prompt) == st["ids"] + suf else None

    def _prefix_cache(self, st, b):
        torch = self.torch
        if b not in st["caches"]:
            if len(st["caches"]) >= 2:
                st["caches"].pop(next(iter(st["caches"])))
                torch.cuda.empty_cache()
            from transformers import DynamicCache
            ids = torch.tensor([st["ids"]] * b, device=self.model.device)
            with torch.no_grad():
                out = self.model.get_decoder()(input_ids=ids, past_key_values=DynamicCache(),
                                               use_cache=True)
            st["caches"][b] = out.past_key_values
        return copy.deepcopy(st["caches"][b])

    def drop_caches(self):
        for st in self.prefixes.values():
            if st is not None:
                st["caches"].clear()
        self.torch.cuda.empty_cache()

    def free(self):
        self.drop_caches()
        gc.collect()

    def _encode_batch(self, prompts, key):
        st = self.prefixes.get(key) if key else None
        if st is not None and st["enabled"]:
            sufs = [self._suffix_ids(st, p) for p in prompts]
            if all(s is not None for s in sufs):
                return st, build_batch(st["ids"], sufs, self.pad_id)
        return None, build_batch([], [self.encode(p) for p in prompts], self.pad_id)

    def _recorder(self, mode):
        torch = self.torch
        from transformers import LogitsProcessor
        eos_ids, yes, no = self.eos_ids, self.yes_id, self.no_id

        class Recorder(LogitsProcessor):
            def __init__(self):
                self.lp, self.ep, self.margin, self.eos = [], [], None, None

            def __call__(self, input_ids, scores):
                s = scores.float()
                if mode == "yesno":
                    if self.margin is None:
                        self.margin = s[:, yes] - s[:, no]
                    return scores
                if self.eos is None:
                    self.eos = torch.tensor(eos_ids, device=s.device, dtype=torch.long)
                lsm = torch.log_softmax(s, dim=-1)
                self.lp.append(lsm.gather(1, s.argmax(dim=-1, keepdim=True)).squeeze(1))
                self.ep.append(lsm.index_select(1, self.eos).exp().sum(dim=1))
                return scores

        return Recorder()

    def _run(self, prompts, key, max_new_tokens, mode, stop):
        """One generate call with fallbacks: without stop strings if they are not
        supported, and without the prefix cache if the cached call fails."""
        torch = self.torch
        from transformers import LogitsProcessorList
        st, (ids, mask, full, comp) = self._encode_batch(prompts, key)
        ids_t = torch.tensor(ids, device=self.model.device)
        mask_t = torch.tensor(mask, device=self.model.device)
        rec = self._recorder(mode)
        kw = {"input_ids": ids_t, "attention_mask": mask_t, "max_new_tokens": max_new_tokens,
              "logits_processor": LogitsProcessorList([rec])}
        if st is not None:
            kw["past_key_values"] = self._prefix_cache(st, len(prompts))
        if stop and self.stop_strings_ok:
            kw.update(stop_strings=[STOP_STRING], tokenizer=self.tok)
        try:
            with torch.no_grad():
                seq = self.model.generate(**kw)
        except self.oom_types:
            raise
        except (TypeError, ValueError, AttributeError, RuntimeError) as exc:
            if "stop_strings" in kw and not isinstance(exc, RuntimeError):
                print(f"[{short(self.model_id)}] generate without stop strings ({exc})", flush=True)
                self.stop_strings_ok = False
            elif st is not None:
                print(f"[{short(self.model_id)}] prefix cache off for {key} ({exc})", flush=True)
                st["enabled"] = False
            else:
                raise
            return self._run(prompts, key, max_new_tokens, mode, stop)
        return seq, ids_t.shape[1], rec, full, comp

    def generate(self, prompts, max_new_tokens, key=None, stop=True):
        torch = self.torch
        seq, L, rec, full, comp = self._run(prompts, key, max_new_tokens, "steps", stop)
        lp = torch.stack(rec.lp, dim=1)
        ep = torch.stack(rec.ep, dim=1)
        if not bool(torch.isfinite(lp).all()):
            raise FloatingPointError(
                f"non-finite log-probabilities from {self.model_id}; rerun this phase with "
                "--fp32-proxies (proxies) or report the error (oracle)")
        return rows_from_generation(seq[:, L:].tolist(), lp.cpu().tolist(), ep.cpu().tolist(),
                                    full, comp, self.stop_set)

    def yes_no(self, prompts, key=None):
        _, _, rec, full, comp = self._run(prompts, key, 1, "yesno", False)
        return [float(v) for v in rec.margin.cpu().tolist()], full, comp

    def check_prefix(self, key, prompts, kind, workload, K, max_new_tokens):
        """Run the sample with and without the prefix cache; keep the cache only if the
        outputs agree. Returns a record for the manifest, or None if nothing to check."""
        st = self.prefixes.get(key)
        if st is None or st["checked"] or not prompts:
            return None
        agree = None
        while agree is None:
            try:
                if kind == "verify":
                    agree = validate_prefix(
                        st, lambda: self.yes_no(prompts, key)[0],
                        lambda a, b: sum((x > 0) == (y > 0) for x, y in zip(a, b)) / len(a), 0.95)
                else:
                    agree = validate_prefix(
                        st, lambda: [self.decode(r["ids"]) for r in
                                     self.generate(prompts, max_new_tokens, key)],
                        lambda a, b: sum(x == y for x, y in zip(a, b)) / len(a), 0.8)
            except self.oom_types:
                self.free()
                if len(prompts) <= 2:  # cannot check: keep the plain path, which is always valid
                    st.update(enabled=False, checked=True)
                    agree = 0.0
                else:
                    prompts = prompts[:len(prompts) // 2]
        self.drop_caches()
        rec = {"agreement": round(agree, 4), "enabled": st["enabled"],
               "prefix_tokens": len(st["ids"]), "sample": len(prompts)}
        print(f"[{short(self.model_id)}] prefix cache {key}: agreement {agree:.3f}, "
              f"{'on' if st['enabled'] else 'OFF'} ({len(st['ids'])} shared tokens)", flush=True)
        return rec

    def peak_gb(self):
        return round(self.torch.cuda.max_memory_allocated() / 2 ** 30, 2)

    def close(self):
        self.prefixes.clear()
        del self.model
        gc.collect()
        self.torch.cuda.empty_cache()


# ----------------------------------------------------------------------- phases
def load_records(cfg, workload):
    corpus = WORKLOADS[workload]["corpus"]
    path = os.path.join(cfg["out"], "data", corpus, "records.jsonl")
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing: run the prepare phase first")
    with open(path, encoding="utf-8") as f:
        recs = [json.loads(line) for line in f if line.strip()]
    if len(recs) < cfg["N"]:
        raise SystemExit(f"{path} holds {len(recs)} records but N={cfg['N']}: rerun prepare "
                         "with a larger --pool")
    return recs[:cfg["N"]]


def phase_prepare(cfg, man):
    for corpus in sorted({WORKLOADS[w]["corpus"] for w in cfg["workloads"]}):
        path = os.path.join(cfg["out"], "data", corpus, "records.jsonl")
        if os.path.exists(path):
            # Never resample: record ids index this pool, and finished shards depend on it.
            with open(path, encoding="utf-8") as f:
                have = sum(1 for line in f if line.strip())
            print(f"[prepare] {corpus}: {have} records present (kept)", flush=True)
            continue
        from datasets import load_dataset  # imported only when a pool must be built
        names, split, field = CORPORA[corpus]
        ds, used, last = None, None, None
        for name in names:
            try:
                ds = load_dataset(name, split=split, streaming=True)
                used = name
                break
            except Exception as exc:  # try the next dataset name
                last = exc
        if ds is None:
            raise RuntimeError(f"could not load any of {names}: {last}")
        ds = ds.shuffle(seed=cfg["seed"], buffer_size=10000)
        seen, recs = set(), []
        for ex in ds:
            for s in split_sentences(ex[field]):
                key = s.lower()
                if key not in seen and keep_sentence(s, corpus):
                    seen.add(key)
                    recs.append(s)
            if len(recs) >= int(1.5 * cfg["pool"]):
                break
        random.Random(cfg["seed"]).shuffle(recs)
        recs = recs[:cfg["pool"]]
        os.makedirs(os.path.dirname(path), exist_ok=True)
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for i, s in enumerate(recs):
                f.write(json.dumps({"id": f"{corpus}-{i:06d}", "text": s}, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
        man.update(f"data_{corpus}", {"dataset": used, "split": split, "records": len(recs),
                                      "seed": cfg["seed"]})
        print(f"[prepare] {corpus}: {len(recs)} sentences from {used}", flush=True)


def _progress(label, k_done, k_total, n_rec, dt, t_phase):
    rate = n_rec / max(dt, 1e-9)
    eta = (time.time() - t_phase) / max(k_done, 1) * (k_total - k_done)
    print(f"[{label}] shard {k_done}/{k_total}: {rate:.2f} records/s, "
          f"remaining about {eta / 60:.0f} min", flush=True)


def run_extraction(eng, workload, todo, root, cfg, man, kind, batch, label):
    key = f"extract/{workload}"
    first = todo[0][1]
    sample = [eng.chat(extraction_messages(workload, r["text"]))
              for r in first[:max(2, cfg["check_records"])]]
    eng.set_prefix(key, sample)
    chk = eng.check_prefix(key, sample[:cfg["check_records"]], "extract", workload, cfg["K"],
                           cfg["max_new_tokens"])
    if chk is not None:
        man.update(f"prefix_check/{short(eng.model_id)}/{key}", chk)
    t_phase = time.time()
    for done, (k, part) in enumerate(todo, 1):
        t0 = time.time()
        order = sorted(range(len(part)), key=lambda i: len(part[i]["text"]))
        prompts = [eng.chat(extraction_messages(workload, part[i]["text"])) for i in order]
        results = run_batches(lambda pos: eng.generate([prompts[j] for j in pos],
                                                       cfg["max_new_tokens"], key),
                              list(range(len(order))), batch, label, eng.oom_types, eng.free)
        rows = [None] * len(part)
        for j, res in enumerate(results):
            r = part[order[j]]
            make = score_proxy_output if kind == "proxy" else oracle_row
            row = make(eng, workload, r["text"], res, cfg["K"])
            row.update({"id": r["id"], "in_tokens": res["in_tokens"],
                        "computed_in_tokens": res["computed_tokens"]})
            rows[order[j]] = row
        write_shard(root, k, rows)
        dt = time.time() - t0
        man.add_time(f"{kind}/{workload}/{short(eng.model_id)}", dt)
        _progress(label, done, len(todo), len(part), dt, t_phase)


def proxy_candidates(cfg, workload, ids):
    """Union of the proxies' tuples per record; fails if a proxy run is incomplete."""
    cands = {i: set() for i in ids}
    for pid in cfg["proxies"]:
        rows = read_shards(os.path.join(cfg["out"], "proxy", workload, short(pid)))
        got = {r["id"]: r for r in rows}
        missing = [i for i in ids if i not in got]
        if missing:
            raise SystemExit(f"proxy {pid} has no output for {len(missing)} {workload} records: "
                             "finish the proxies phase first")
        for i in ids:
            cands[i].update((t[0], t[1]) for t in got[i]["tuples"])
    return {i: sorted(c) for i, c in cands.items()}


def verify_prefix_tokens(eng, workload, text, variant):
    """Tokens that every verification call of a record shares: the prompt up to the
    candidate text. None for v1, whose candidate text is not last, and None if the chat
    template does not keep the user text verbatim (the cost model then falls back to the
    empty-candidate prompt length)."""
    if variant == "v1":
        return None
    _, shared, _ = verify_parts(workload, text, None, variant)
    chat = eng.chat(verify_messages(workload, text, None, variant))
    pos = chat.find(shared)
    if pos < 0:
        return None
    return len(eng.encode(chat[:pos + len(shared)]))


def verify_token_counts(eng, workload, part, variant):
    """Per-record base and shared-prefix token counts of the verification prompts. Computed
    before a shard's GPU work, so a failure here never wastes GPU time."""
    out = {}
    for r in part:
        base = len(eng.encode(eng.chat(verify_messages(workload, r["text"], None, variant))))
        out[r["id"]] = (base, verify_prefix_tokens(eng, workload, r["text"], variant))
    return out


def verify_root(cfg, workload, variant):
    return os.path.join(cfg["out"], "oracle", workload, verify_dir(variant))


def chosen_variant(cfg, man, workload):
    forced = cfg.get("verify_variant")
    if forced:
        return forced
    return man.data.get(f"verify_variant/{workload}")


def run_verify(eng, workload, cfg, man, variant):
    recs = load_records(cfg, workload)
    root = verify_root(cfg, workload, variant)
    todo = [(k, part) for k, part in chunks(recs, cfg["shard"]) if not shard_done(root, k, len(part))]
    if not todo:
        print(f"[verify {variant}] {workload}: done", flush=True)
        return
    cands = proxy_candidates(cfg, workload, [r["id"] for r in recs])
    key = f"verify_{variant}/{workload}"
    sample = []
    for r in recs:
        for c in cands[r["id"]][:2]:
            sample.append(eng.chat(verify_messages(workload, r["text"], c, variant)))
        if len(sample) >= max(2, cfg["check_records"]):
            break
    if len(sample) < 2:
        sample = [eng.chat(verify_messages(workload, r["text"], ("x", "y"), variant))
                  for r in recs[:2]]
    eng.set_prefix(key, sample)
    chk = eng.check_prefix(key, sample[:cfg["check_records"]], "verify", workload, cfg["K"], 1)
    if chk is not None:
        man.update(f"prefix_check/{short(eng.model_id)}/{key}", chk)
    t_phase = time.time()
    for done, (k, part) in enumerate(todo, 1):
        t0 = time.time()
        counts = verify_token_counts(eng, workload, part, variant)
        jobs = [(r, c) for r in part for c in cands[r["id"]]]
        jobs.sort(key=lambda rc: len(rc[0]["text"]))
        prompts = [eng.chat(verify_messages(workload, r["text"], c, variant)) for r, c in jobs]

        def fn(pos):
            margins, full, _ = eng.yes_no([prompts[j] for j in pos], key)
            return list(zip(margins, full))

        results = run_batches(fn, list(range(len(jobs))), cfg["batch_verify"], "verify",
                              eng.oom_types, eng.free)
        by_id = {}
        for (r, c), (margin, n_in) in zip(jobs, results):
            by_id.setdefault(r["id"], []).append([c[0], c[1], bool(margin > 0), int(n_in),
                                                  round(margin, 4)])
        rows = [{"id": r["id"], "variant": variant, "base_tokens": counts[r["id"]][0],
                 "prefix_tokens": counts[r["id"]][1], "checks": by_id.get(r["id"], [])}
                for r in part]
        write_shard(root, k, rows)
        dt = time.time() - t0
        man.add_time(f"verify/{workload}", dt)
        _progress(f"verify {variant} {workload}", done, len(todo), len(part), dt, t_phase)


def verify_stats(gold, answers):
    """Yes-rates of verification answers. gold: id -> set of oracle tuples; answers:
    id -> list of (f1, f2, yes). tpr is the yes-rate on oracle tuples (overall and by the
    number of oracle tuples in the record, 4 meaning 4 or more), fpr the yes-rate on the
    other candidates, and j = tpr - fpr (Youden's J)."""
    n_g = y_g = n_o = y_o = 0
    by_k = {}
    for i, rows in answers.items():
        k = str(min(len(gold[i]), 4))
        for f1, f2, yes in rows:
            if (f1, f2) in gold[i]:
                n_g += 1
                y_g += bool(yes)
                a = by_k.setdefault(k, [0, 0])
                a[0] += bool(yes)
                a[1] += 1
            else:
                n_o += 1
                y_o += bool(yes)
    tpr, fpr = y_g / max(n_g, 1), y_o / max(n_o, 1)
    return {"tpr": round(tpr, 4), "fpr": round(fpr, 4), "j": round(tpr - fpr, 4),
            "oracle_tuples": n_g, "other_candidates": n_o,
            "tpr_by_k": {k: round(a / max(b, 1), 4) for k, (a, b) in sorted(by_k.items())}}


PILOT_TOLERANCE = 0.02  # about one standard error of Youden's J on 256 records


def choose_variant(js: dict) -> str:
    """The pilot's rule. Every variant within PILOT_TOLERANCE of the best Youden's J counts as
    tied. Among tied variants v1 wins, because its answers are already stored and reusing
    them costs no GPU time; otherwise the first in VERIFY_VARIANTS order wins."""
    best = max(js.values())
    tied = [v for v in VERIFY_VARIANTS if v in js and js[v] >= best - PILOT_TOLERANCE]
    return "v1" if "v1" in tied else tied[0]


def run_verify_pilot(eng, workload, cfg, man):
    """Choose the verification prompt of a workload: every variant answers the candidates
    of the first pilot_records records, and choose_variant keeps the variant with the
    largest Youden's J (the yes-rate on oracle tuples minus the yes-rate on other
    candidates). v1, the first run's prompt, is read from its stored answers when they
    exist, so the choice can only keep or improve the first run's verification, and a
    new prompt is used only when it beats v1 by more than the pilot's sampling noise."""
    path = os.path.join(cfg["out"], "checks", f"verify_pilot_{workload}.json")
    recs = load_records(cfg, workload)[:cfg["pilot_records"]]
    stored = {r["id"]: r for r in read_shards(os.path.join(cfg["out"], "oracle", workload,
                                                           "extract"))}
    recs = [r for r in recs if r["id"] in stored]
    gold = {r["id"]: {tuple(t[:2]) for t in stored[r["id"]]["tuples"][:cfg["K"]]} for r in recs}
    cands = proxy_candidates(cfg, workload, [r["id"] for r in recs])
    jobs = sorted(((r, c) for r in recs for c in cands[r["id"]]), key=lambda rc: len(rc[0]["text"]))
    v1_rows = {r["id"]: r for r in read_shards(verify_root(cfg, workload, "v1"))}
    v1_ans = {}  # stored v1 answers on exactly the candidates the other variants answer
    for r in recs:
        got = {(c[0], c[1]): c for c in v1_rows.get(r["id"], {}).get("checks", [])}
        if all(tuple(c) in got for c in cands[r["id"]]):
            v1_ans[r["id"]] = [got[tuple(c)] for c in cands[r["id"]]]
    report = {"records": len(recs), "candidates": len(jobs), "variants": {}}
    t0 = time.time()
    for variant in VERIFY_VARIANTS:
        if variant == "v1" and len(v1_ans) == len(recs):
            ans = {i: [(c[0], c[1], c[2]) for c in rows] for i, rows in v1_ans.items()}
            source = "stored"
            n_all = [c[3] for rows in v1_ans.values() for c in rows]
            n_in = round(sum(n_all) / max(len(n_all), 1), 1)
        else:
            prompts = [eng.chat(verify_messages(workload, r["text"], c, variant)) for r, c in jobs]
            # The same validated prefix cache as the full run: the system message is
            # computed once per batch size, so each call computes only its own text.
            key = f"pilot_{variant}/{workload}"
            eng.set_prefix(key, prompts[:max(2, cfg["check_records"])])
            chk = eng.check_prefix(key, prompts[:cfg["check_records"]], "verify", workload,
                                   cfg["K"], 1)
            if chk is not None:
                man.update(f"prefix_check/{short(eng.model_id)}/{key}", chk)
            res = run_batches(lambda ps: list(zip(*eng.yes_no(ps, key)[:2])), prompts,
                              cfg["batch_verify"], "pilot", eng.oom_types, eng.free)
            ans = {r["id"]: [] for r in recs}
            for (r, c), (margin, _) in zip(jobs, res):
                ans[r["id"]].append((c[0], c[1], margin > 0))
            source = "measured"
            n_in = round(sum(n for _, n in res) / max(len(res), 1), 1)
        st = verify_stats(gold, ans)
        st.update(source=source, mean_prompt_tokens=n_in)
        report["variants"][variant] = st
        print(f"[pilot] {workload} {variant} ({source}): yes on oracle tuples {st['tpr']:.3f} "
              f"(by #oracle tuples {st['tpr_by_k']}), yes on other candidates {st['fpr']:.3f}, "
              f"J {st['j']:.3f}", flush=True)
    best = choose_variant({v: st["j"] for v, st in report["variants"].items()})
    report.update(chosen=best, tolerance=PILOT_TOLERANCE, seconds=round(time.time() - t0, 1))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(report, f, indent=1)
    man.add_time(f"verify_pilot/{workload}", time.time() - t0)
    man.update(f"verify_variant/{workload}", best)
    print(f"[pilot] {workload}: verification prompt {best}", flush=True)
    return best


def run_determinism(eng, workload, cfg, man):
    """Agreement of the stored oracle outputs with (a) batch size 1 without the prefix
    cache and (b) a rerun of the production configuration."""
    path = os.path.join(cfg["out"], "checks", f"determinism_{workload}.json")
    if os.path.exists(path):
        print(f"[determinism] {workload}: done", flush=True)
        return
    stored = {r["id"]: r for r in read_shards(os.path.join(cfg["out"], "oracle", workload,
                                                           "extract"))}
    recs = [r for r in load_records(cfg, workload) if r["id"] in stored]
    recs = recs[:cfg["determinism_records"]]
    prompts = [eng.chat(extraction_messages(workload, r["text"])) for r in recs]
    ref = [sorted(map(tuple, stored[r["id"]]["tuples"])) for r in recs]

    def parse_rows(rows):
        return [sorted(parse_output(workload, eng.decode(res["ids"]), r["text"], cfg["K"])[0])
                for r, res in zip(recs, rows)]

    t0 = time.time()
    single = parse_rows([eng.generate([p], cfg["max_new_tokens"], None)[0] for p in prompts])
    key = f"extract/{workload}"
    eng.set_prefix(key, prompts[:max(2, cfg["check_records"])])
    chk = eng.check_prefix(key, prompts[:cfg["check_records"]], "extract", workload, cfg["K"],
                           cfg["max_new_tokens"])
    rerun = parse_rows(run_batches(lambda ps: eng.generate(ps, cfg["max_new_tokens"], key),
                                   prompts, cfg["batch_oracle"], "determinism", eng.oom_types,
                                   eng.free))
    out = {"records": len(recs),
           "agreement_batch1_no_cache": sum(a == b for a, b in zip(single, ref)) / max(len(ref), 1),
           "agreement_rerun": sum(a == b for a, b in zip(rerun, ref)) / max(len(ref), 1),
           "prefix_check": chk, "seconds": round(time.time() - t0, 1)}
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    man.update(f"determinism/{workload}", out)
    print(f"[determinism] {workload}: batch-1 agreement {out['agreement_batch1_no_cache']:.3f}, "
          f"rerun agreement {out['agreement_rerun']:.3f}", flush=True)


def check_proxy_set(cfg, man):
    """Stop before any model is loaded if a verification run was started with other
    proxies: the verified candidates are the union of the proxies' outputs."""
    for workload in cfg["workloads"]:
        used = man.data.get(f"verify_proxies/{workload}")
        if used is not None and sorted(used) != sorted(cfg["proxies"]):
            raise SystemExit(
                f"verification of {workload} was started with the proxies {used}, but this run "
                f"has {cfg['proxies']}: keep the same proxies in every stage (notebook cell 3)")


def phase_proxies(cfg, man, engine_cls=None):
    engine_cls = engine_cls or Engine
    check_proxy_set(cfg, man)
    for pid in cfg["proxies"]:
        eng = None
        for workload in cfg["workloads"]:
            recs = load_records(cfg, workload)
            root = os.path.join(cfg["out"], "proxy", workload, short(pid))
            todo = [(k, p) for k, p in chunks(recs, cfg["shard"]) if not shard_done(root, k, len(p))]
            if not todo:
                print(f"[proxy] {workload} {short(pid)}: done", flush=True)
                continue
            if eng is None:
                eng = engine_cls(pid, "proxy", cfg["fp32_proxies"], cfg["prefix_cache"])
                man.update(f"model/{short(pid)}", eng.info)
            run_extraction(eng, workload, todo, root, cfg, man, "proxy", cfg["batch_proxy"],
                           f"proxy {workload} {short(pid)}")
        if eng is not None:
            man.update(f"peak_gpu_gb/{short(pid)}", eng.peak_gb())
            eng.close()


def phase_oracle(cfg, man, engine_cls=None):
    engine_cls = engine_cls or Engine
    eng = None

    def get():
        nonlocal eng
        if eng is None:
            eng = engine_cls(cfg["oracle"], "oracle", False, cfg["prefix_cache"])
            man.update(f"model/{short(cfg['oracle'])}", eng.info)
        return eng

    for workload in cfg["workloads"]:
        recs = load_records(cfg, workload)
        root = os.path.join(cfg["out"], "oracle", workload, "extract")
        todo = [(k, p) for k, p in chunks(recs, cfg["shard"]) if not shard_done(root, k, len(p))]
        if todo:
            run_extraction(get(), workload, todo, root, cfg, man, "oracle", cfg["batch_oracle"],
                           f"oracle {workload}")
        else:
            print(f"[oracle] {workload}: extraction done", flush=True)
    check_proxy_set(cfg, man)
    for workload in cfg["workloads"]:
        used = man.data.get(f"verify_proxies/{workload}")
        variant = chosen_variant(cfg, man, workload)
        if variant is None:
            variant = run_verify_pilot(get(), workload, cfg, man)
        if variant != "v1" and used is None:
            man.update(f"verify_proxies/{workload}", list(cfg["proxies"]))
        root = verify_root(cfg, workload, variant)
        recs = load_records(cfg, workload)
        if all(shard_done(root, k, len(p)) for k, p in chunks(recs, cfg["shard"])):
            print(f"[verify {variant}] {workload}: done", flush=True)
            continue
        run_verify(get(), workload, cfg, man, variant)
    for workload in cfg["workloads"]:
        if not os.path.exists(os.path.join(cfg["out"], "checks", f"determinism_{workload}.json")):
            run_determinism(get(), workload, cfg, man)
    # What build_caches.py reads: the settings of the last oracle phase that finished.
    man.update("completed_oracle", {k: cfg[k] for k in ("N", "K", "workloads", "proxies",
                                                         "oracle")})
    if eng is not None:
        man.update(f"peak_gpu_gb/{short(cfg['oracle'])}", eng.peak_gb())
        eng.close()


def phase_benchmark(cfg, man, engine_cls=None):
    """Oracle throughput on a few batches, and an estimate of the oracle hours."""
    engine_cls = engine_cls or Engine
    workload = cfg["workloads"][0]
    B = cfg["batch_oracle"]
    recs = load_records(dict(cfg, N=min(cfg["N"], 2 * B + 8)), workload)
    eng = engine_cls(cfg["oracle"], "oracle", False, cfg["prefix_cache"])
    prompts = [eng.chat(extraction_messages(workload, r["text"])) for r in recs]
    key = f"extract/{workload}"
    eng.set_prefix(key, prompts[:max(2, cfg["check_records"])])
    eng.check_prefix(key, prompts[:cfg["check_records"]], "extract", workload, cfg["K"],
                     cfg["max_new_tokens"])
    run_batches(lambda ps: eng.generate(ps, cfg["max_new_tokens"], key),  # warm-up
                prompts[:min(8, len(prompts))], B, "benchmark", eng.oom_types, eng.free)
    t0 = time.time()
    rows = run_batches(lambda ps: eng.generate(ps, cfg["max_new_tokens"], key), prompts[8:] or prompts,
                       B, "benchmark", eng.oom_types, eng.free)
    rate_x = len(rows) / (time.time() - t0)
    tuples = [parse_output(workload, eng.decode(r["ids"]), rec["text"], cfg["K"])[0]
              for r, rec in zip(rows, recs[8:] or recs)]
    jobs = [(rec, t) for rec, ts in zip(recs[8:] or recs, tuples) for t in (ts or [("x", "y")])]
    vprompts = [eng.chat(verify_messages(workload, rec["text"], t)) for rec, t in jobs]
    vkey = f"verify/{workload}"
    eng.set_prefix(vkey, vprompts[:max(2, cfg["check_records"])])
    t0 = time.time()
    run_batches(lambda ps: eng.yes_no(ps, vkey)[0], vprompts, cfg["batch_verify"], "benchmark",
                eng.oom_types, eng.free)
    rate_v = len(vprompts) / (time.time() - t0)
    W = len(cfg["workloads"])
    est = {}
    for n in sorted({cfg["N"], 20000, 50000}):
        # Verification load assumed at 2.5 candidates per record (union over the proxies).
        est[n] = round((n * W / rate_x + 2.5 * n * W / rate_v) / 3600, 2)
    out = {"oracle": cfg["oracle"], "extract_records_per_s": round(rate_x, 3),
           "verify_candidates_per_s": round(rate_v, 3), "oracle_hours_by_N": est,
           "peak_gpu_gb": eng.peak_gb()}
    man.update("benchmark", out)
    eng.close()
    print(f"[benchmark] oracle extraction {rate_x:.2f} records/s, verification {rate_v:.2f} "
          f"candidates/s", flush=True)
    for n, h in est.items():
        print(f"[benchmark] estimated oracle hours for N={n} per workload x {W} workloads: {h} "
              "(proxies add less; they are smaller models)", flush=True)


def phase_summary(cfg, man):
    """Statistics that replace the synthetic assumptions: proxy quality, verification
    error rates, token costs, and GPU time."""
    out = {}
    for workload in cfg["workloads"]:
        recs = load_records(cfg, workload)
        ids = [r["id"] for r in recs]
        gold = {r["id"]: {tuple(t) for t in r["tuples"][:cfg["K"]]}
                for r in read_shards(os.path.join(cfg["out"], "oracle", workload, "extract"))}
        variant = chosen_variant(cfg, man, workload) or "v1"
        ver = {r["id"]: r for r in read_shards(verify_root(cfg, workload, variant))}
        ids = [i for i in ids if i in gold and i in ver]
        if not ids:
            continue
        ext = {r["id"]: r for r in read_shards(os.path.join(cfg["out"], "oracle", workload, "extract"))}
        w = {"records": len(ids),
             "oracle_tuples_per_record": round(sum(len(gold[i]) for i in ids) / len(ids), 3),
             "oracle_ended_rate": round(sum(ext[i]["ended"] for i in ids) / len(ids), 4),
             "extract_cost_mean": round(sum(ext[i]["in_tokens"] + W_OUT * ext[i]["out_tokens"]
                                            for i in ids) / len(ids), 1)}
        yes_gold, yes_other, n_gold, n_other, vcost, nv = 0, 0, 0, 0, 0.0, 0
        for i in ids:
            for f1, f2, yes, n_in, *_ in ver[i]["checks"]:
                if (f1, f2) in gold[i]:
                    n_gold += 1
                    yes_gold += yes
                else:
                    n_other += 1
                    yes_other += yes
                vcost += n_in + W_OUT
                nv += 1
        w["verify_variant"] = variant
        w["verify_stats"] = verify_stats(gold, {i: [c[:3] for c in ver[i]["checks"]] for i in ids})
        if variant != "v1":
            v1 = {r["id"]: r for r in read_shards(verify_root(cfg, workload, "v1"))}
            same = [i for i in ids if i in v1]
            if same:
                keep = {i: {(c[0], c[1]) for c in ver[i]["checks"]} for i in same}
                w["verify_stats_v1_same_records"] = verify_stats(
                    gold, {i: [c[:3] for c in v1[i]["checks"] if (c[0], c[1]) in keep[i]]
                           for i in same})
        w["verify_yes_rate_on_oracle_tuples"] = round(yes_gold / max(n_gold, 1), 4)
        w["verify_yes_rate_on_other_candidates"] = round(yes_other / max(n_other, 1), 4)
        w["verify_cost_mean"] = round(vcost / max(nv, 1), 1)
        w["verify_calls_per_record"] = round(nv / len(ids), 3)
        w["proxies"] = {}
        for pid in cfg["proxies"]:
            rows = {r["id"]: r for r in read_shards(os.path.join(cfg["out"], "proxy", workload,
                                                                 short(pid)))}
            if any(i not in rows for i in ids):
                w["proxies"][short(pid)] = "incomplete"
                continue
            pos, neg, tp, nc = [], [], 0, 0
            for i in ids:
                for f1, f2, s in rows[i]["tuples"][:cfg["K"]]:
                    nc += 1
                    if (f1, f2) in gold[i]:
                        tp += 1
                        pos.append(s)
                    else:
                        neg.append(s)
            ng = sum(len(gold[i]) for i in ids)
            a = auroc(pos, neg)
            w["proxies"][short(pid)] = {
                "precision": round(tp / max(nc, 1), 4), "recall": round(tp / max(ng, 1), 4),
                "auroc": None if a is None else round(a, 4),
                "candidates_per_record": round(nc / len(ids), 3),
                "ended_rate": round(sum(rows[i]["ended"] for i in ids) / len(ids), 4),
                "mean_missing_mass": round(sum(rows[i]["m"] for i in ids) / len(ids), 4),
                "tokens_per_record": round(sum(rows[i]["in_tokens"] + rows[i]["out_tokens"]
                                               for i in ids) / len(ids), 1)}
        out[workload] = w
    data = json.load(open(os.path.join(cfg["out"], "manifest.json")))
    out["gpu_hours"] = {k: round(v / 3600, 3) for k, v in data.get("gpu_seconds", {}).items()}
    with open(os.path.join(cfg["out"], "summary.json"), "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1), flush=True)
    return out


def phase_package(cfg, man):
    """Zip the data, every shard, the checks, the manifest, and the summary."""
    root = cfg["out"]
    name = "GSX_real_results" + ("_smoke" if cfg.get("smoke") else "") + ".zip"
    local = os.path.join(tempfile.gettempdir(), name)
    with zipfile.ZipFile(local, "w", zipfile.ZIP_DEFLATED) as z:
        for sub in ("data", "proxy", "oracle", "checks"):
            for dirpath, _, files in os.walk(os.path.join(root, sub)):
                for fn in sorted(files):
                    if fn.endswith((".jsonl", ".json")):
                        full = os.path.join(dirpath, fn)
                        z.write(full, os.path.relpath(full, root))
        for fn in ("manifest.json", "summary.json"):
            if os.path.exists(os.path.join(root, fn)):
                z.write(os.path.join(root, fn), fn)
    dest = os.path.join(root, name)
    shutil.copyfile(local, dest)
    size = os.path.getsize(dest) / 2 ** 20
    print(f"[package] {dest} ({size:.1f} MB): send this file back", flush=True)
    return dest


def self_test():
    """CPU checks of the pure-Python parts (no GPU, no downloads)."""
    class Chars:
        def decode(self, ids, skip_special_tokens=True):
            return "".join(chr(i) for i in ids)
    text = "FOOD#QUALITY | negative\nSERVICE#GENERAL | positive\nEND"
    res = {"ids": [ord(c) for c in text], "lp": [math.log(0.9)] * len(text),
           "eos_p": [0.0] * (len(text) + 1), "eos_stop": False, "eos_step_lp": None}
    row = score_proxy_output(Chars(), "absa_acs", "The pasta was cold but the waiter was kind.",
                             res, K_DEFAULT)
    assert [t[:2] for t in row["tuples"]] == [["FOOD#QUALITY", "negative"],
                                              ["SERVICE#GENERAL", "positive"]], row
    a = "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nSentence: one<|im_end|>\n"
    b = "<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nSentence: two<|im_end|>\n"
    assert shared_prefix([a, b]) == "<|im_start|>system\nS<|im_end|>\n"
    ids, mask, full, comp = build_batch([7, 7], [[1, 2, 3], [4]], 0)
    assert ids == [[7, 7, 1, 2, 3], [7, 7, 0, 0, 4]] and mask[1] == [1, 1, 0, 0, 1]
    assert full == [5, 3] and comp == [3, 1]
    assert abs(auroc([0.9, 0.8], [0.1, 0.8]) - 0.875) < 1e-9
    for v in ("v2a", "v2b", "v2c"):
        system, shared, cand = verify_parts("ner", "Rebels attacked Kabul.", ("kabul", "LOC"), v)
        assert shared.endswith("\n") and "Kabul" in cand and "Kabul" not in shared.split("\n")[-1]
    st = verify_stats({"a": {("x", "y")}}, {"a": [("x", "y", True), ("x", "z", False)]})
    assert st["tpr"] == 1.0 and st["fpr"] == 0.0 and st["j"] == 1.0
    print("self-test passed", flush=True)


PHASES = ("prepare", "benchmark", "proxies", "oracle", "summary", "package")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="output folder on Google Drive")
    ap.add_argument("--phase", default="all", choices=("all",) + PHASES + ("self_test",))
    ap.add_argument("--smoke", action="store_true", help="tiny end-to-end run with small models")
    ap.add_argument("--N", type=int)
    ap.add_argument("--pool", type=int)
    ap.add_argument("--workloads", nargs="+")
    ap.add_argument("--proxies", nargs="+")
    ap.add_argument("--oracle")
    ap.add_argument("--batch-proxy", type=int)
    ap.add_argument("--batch-oracle", type=int)
    ap.add_argument("--batch-verify", type=int)
    ap.add_argument("--fp32-proxies", action="store_true")
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--verify-variant", choices=VERIFY_VARIANTS,
                    help="use this verification prompt for every workload (skips the pilot)")
    ap.add_argument("--pilot-records", type=int)
    args = ap.parse_args(argv)
    if args.phase == "self_test":
        self_test()
        return
    cfg = dict(DEFAULTS)
    if args.smoke:
        cfg.update(SMOKE, smoke=True)
        args.out = args.out.rstrip("/") + "_smoke"
    for k in ("N", "pool", "workloads", "proxies", "oracle"):
        if getattr(args, k):
            cfg[k] = getattr(args, k)
    for k in ("batch_proxy", "batch_oracle", "batch_verify", "pilot_records"):
        if getattr(args, k):
            cfg[k] = getattr(args, k)
    if args.verify_variant:
        cfg["verify_variant"] = args.verify_variant
    cfg["pool"] = max(cfg["pool"], cfg["N"])
    cfg["fp32_proxies"] = cfg["fp32_proxies"] or args.fp32_proxies
    cfg["prefix_cache"] = cfg["prefix_cache"] and not args.no_prefix_cache
    cfg["out"] = args.out
    os.makedirs(cfg["out"], exist_ok=True)
    man = Manifest(os.path.join(cfg["out"], "manifest.json"))
    check_proxy_set(cfg, man)  # a rejected run leaves the manifest untouched
    man.update("config", {k: v for k, v in cfg.items() if k != "out"})
    versions = {"python": sys.version.split()[0]}
    for mod in ("torch", "transformers", "bitsandbytes", "accelerate", "datasets"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception:  # not installed
            versions[mod] = None
    man.update("versions", versions)
    if args.phase == "all":
        phases = list(PHASES) if args.smoke else ["prepare", "proxies", "oracle", "summary",
                                                  "package"]
    else:
        phases = [args.phase]
    for ph in phases:
        t0 = time.time()
        print(f"=== {ph} ===", flush=True)
        {"prepare": phase_prepare, "benchmark": phase_benchmark, "proxies": phase_proxies,
         "oracle": phase_oracle, "summary": phase_summary, "package": phase_package}[ph](cfg, man)
        print(f"=== {ph} finished in {time.time() - t0:.0f} s ===", flush=True)


if __name__ == "__main__":
    main()
