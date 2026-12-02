"""Stand-in for the part of the transformers API that colab/gsx_gpu.py uses (tests only).

The fake model answers from fixed rules, applies the logits processors it receives,
honors stop strings and end-of-sequence tokens like greedy generation, and checks the
inputs of prefix-cached calls. FAKE_FLAGS injects failures:
  oom              out-of-memory error for batches larger than 4
  no_stop_strings  generate() rejects the stop_strings argument
  bad_cache        generate() fails whenever a prefix cache is passed
FAKE_TRANSFORMERS_VERSION selects the dtype keyword the loader must use.
"""
import os

import numpy as np
import torch

__version__ = os.environ.get("FAKE_TRANSFORMERS_VERSION", "4.57.0")
SPECIAL = {"<|im_start|>": 1000, "<|im_end|>": 1001, "<|endoftext|>": 1002}
INV = {v: k for k, v in SPECIAL.items()}
ABSA = (("pasta", "FOOD#QUALITY | negative"), ("waiter", "SERVICE#GENERAL | positive"),
        ("price", "RESTAURANT#PRICES | negative"))
NER = (("Lisbon", "Lisbon | LOC"), ("Maria", "Maria | PER"), ("Acme", "Acme | ORG"))


class FakeTokenizer:
    pad_token_id, eos_token_id = 1002, 1001
    pad_token, eos_token = "<|endoftext|>", "<|im_end|>"

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
        s = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
        return s + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        ids, i = [], 0
        while i < len(text):
            for tok, tid in SPECIAL.items():
                if text.startswith(tok, i):
                    ids.append(tid)
                    i += len(tok)
                    break
            else:
                ids.append(ord(text[i]) % 1000)
                i += 1
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(("" if skip_special_tokens else INV[t]) if t in INV else chr(t) for t in ids)


class AutoTokenizer:
    @staticmethod
    def from_pretrained(model_id, **kw):
        return FakeTokenizer()


class GenerationConfig:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class LogitsProcessor:
    def __call__(self, input_ids, scores):
        raise NotImplementedError


class LogitsProcessorList(list):
    def __call__(self, input_ids, scores):
        for p in self:
            scores = p(input_ids, scores)
        return scores


class DynamicCache:
    def __init__(self):
        self.batch, self.length, self.ids = None, 0, None


class BitsAndBytesConfig:
    def __init__(self, **kw):
        self.kw = kw


class _Out:
    def __init__(self, cache):
        self.past_key_values = cache


class _Decoder:
    def __init__(self, model):
        self.model = model

    def __call__(self, input_ids, past_key_values, use_cache=True):
        past_key_values.batch, past_key_values.length = input_ids.shape
        past_key_values.ids = input_ids.a.copy()
        self.model.prefix_calls += 1
        return _Out(past_key_values)


class FakeModel:
    V = 1100

    def __init__(self, model_id, kw):
        newer = tuple(int(x) for x in __version__.split(".")[:2]) >= (4, 56)
        assert ("dtype" in kw) == newer and ("torch_dtype" in kw) == (not newer), kw
        assert kw.get("device_map") == {"": 0}
        self.model_id = model_id
        self.generation_config = GenerationConfig(eos_token_id=[1001, 1002], do_sample=True,
                                                  temperature=0.7, repetition_penalty=1.05)
        self.config = type("Cfg", (), {"_commit_hash": "fakehash"})()
        self.device = "cpu"
        self.prefix_calls = 0
        self.flags = os.environ.get("FAKE_FLAGS", "").split(",")
        self.tok = FakeTokenizer()

    def eval(self):
        return self

    def get_decoder(self):
        return _Decoder(self)

    def _answer(self, text):
        last_user = text.rsplit("<|im_start|>user\n", 1)[1]
        sent = last_user.split("Sentence: ", 1)[1].split("\n")[0].split("<|im_end|>")[0]
        rules = ABSA if "CATEGORY" in text else NER
        lines = [line for word, line in rules if word in sent]
        if "0.5B" in self.model_id:  # a weak proxy: misses later tuples, adds a false one
            lines = lines[:1] + (["AMBIENCE#GENERAL | positive"] if "pasta" in sent else [])
        if "Candidate line:" in last_user:
            cand = last_user.split("Candidate line: ", 1)[1].split("\n")[0].split("<|im_end|>")[0]
            gold = [line for w, line in rules if w in sent]
            ok = cand in gold
            if "Is the candidate line a correct output" in last_user:
                ok = ok and len(gold) == 1  # the first run's prompt, read as the whole output
            return [ord("Y")] if ok else [ord("N")]
        return [ord(c) for c in "\n".join(lines + ["END"])]

    def generate(self, input_ids, attention_mask, max_new_tokens, logits_processor,
                 past_key_values=None, stop_strings=None, tokenizer=None):
        gc = self.generation_config
        assert gc.do_sample is False and getattr(gc, "repetition_penalty", 1.0) == 1.0
        B, L = input_ids.shape
        if "oom" in self.flags and B > 4:
            raise torch.cuda.OutOfMemoryError("fake out of memory")
        if stop_strings is not None and "no_stop_strings" in self.flags:
            raise TypeError("generate() got an unexpected keyword argument 'stop_strings'")
        if past_key_values is not None:
            if "bad_cache" in self.flags:
                raise RuntimeError("fake cache failure")
            P = past_key_values.length
            assert past_key_values.batch == B and 0 < P < L
            assert (input_ids.a[:, :P] == past_key_values.ids).all(), "prefix ids mismatch"
            assert (attention_mask.a[:, :P] == 1).all() and (attention_mask.a[:, -1] == 1).all()
        answers = []
        for b in range(B):
            real = [int(t) for t, m in zip(input_ids.a[b], attention_mask.a[b]) if m == 1]
            answers.append(self._answer(self.tok.decode(real, skip_special_tokens=False)))
        out = [list(map(int, r)) for r in input_ids.a]
        done, text = [False] * B, [""] * B
        for step in range(max_new_tokens):
            scores = np.full((B, self.V), -5.0, dtype=np.float32)
            for b in range(B):
                ans = answers[b]
                scores[b, ans[step] if step < len(ans) else 1001] = 5.0
            scores = logits_processor(torch.Tensor(np.array(out)), torch.Tensor(scores))
            nxt = np.argmax(scores.a, axis=-1)
            for b in range(B):
                if done[b]:
                    out[b].append(1002)
                    continue
                t = int(nxt[b])
                out[b].append(t)
                if t in (1001, 1002):
                    done[b] = True
                else:
                    text[b] += chr(t)
                    if stop_strings and any(text[b].endswith(s) for s in stop_strings):
                        done[b] = True
            if all(done):
                break
        return torch.Tensor(np.array(out))


class AutoModelForCausalLM:
    @staticmethod
    def from_pretrained(model_id, **kw):
        return FakeModel(model_id, kw)
