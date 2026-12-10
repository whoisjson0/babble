"""Single-reply speed of draft-model spec decoding vs n-gram spec vs no spec.

Prompts are held-out Discord-Dialogues examples (the validation split of
experiments/spec_draft/prep.py output -- public data, never data/): "short"
is the example's own role transcript, "long" pads it on the left with other
held-out transcripts to ~1536 tokens (booper's prompt budget). Each prompt is
run through every mode back to back (interleaved, so background load hits all
modes alike), at the live sampling settings, one reply (n=1), up to 256 new
tokens, stopping at <eos>.

    nice python bench/spec_draft/bench.py --model MODEL_DIR --draft DRAFT_DIR \
        --ngram NGRAM.pt --data artifacts/spec-draft/data --prompts 40 --out results.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from babble.leanserve import SamplingConfig
from babble.nativeserve import NativeEngine, NgramDrafter, load_ngram_tables
from babble.specdraft import DraftModel, ModelDrafter

LIVE = SamplingConfig(temperature=0.5, top_k=40, top_p=0.9, repetition_penalty=1.15, no_repeat_ngram_size=4)


class CountingNgram(NgramDrafter):
    """NgramDrafter that records per-position acceptance."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.last = {}
        self.stats = dict(proposed_at=[0] * 16, accepted_at=[0] * 16, drafted=0, accepted=0, rounds=0)

    def draft(self, state, s, k):
        d = super().draft(state, s, k)
        self.last[s] = d
        return d

    def push(self, state, s, toks):
        d = self.last.pop(s, None)
        if d:
            acc = 0
            while acc < len(d) and acc < len(toks) and toks[acc] == d[acc]:
                acc += 1
            st = self.stats
            st["rounds"] += 1
            st["drafted"] += len(d)
            st["accepted"] += acc
            for i in range(len(d)):
                st["proposed_at"][i] += 1
                if i < acc:
                    st["accepted_at"][i] += 1
                else:
                    break
        super().push(state, s, toks)


def prompts(data: Path, n: int, long_len: int, bos: int, sep: int, nl: int, seed: int = 0):
    toks = np.load(data / "tokens.npy", mmap_mode="r")
    offs = np.load(data / "offsets.npy")
    rs = np.load(data / "reply_start.npy")
    perm = np.random.default_rng(0).permutation(len(rs))
    val = perm[:4000]  # train.py's held-out split
    rng = np.random.default_rng(seed)
    pick = rng.choice(val, size=n, replace=False)
    short, long = [], []
    bodies = [np.asarray(toks[offs[i] + 1: offs[i] + rs[i] - 1]).tolist() for i in val[:2000]]
    for j, i in enumerate(pick):
        p = np.asarray(toks[offs[i]: offs[i] + rs[i]]).tolist()  # <bos> transcript <sep>
        short.append(p)
        body = p[1:-1]
        pad: list[int] = []
        r = np.random.default_rng(1000 + j)
        while len(pad) + len(body) < long_len - 2:
            pad = bodies[int(r.integers(len(bodies)))] + [nl] + pad
        full = (pad + body)[-(long_len - 2):]
        long.append([bos, *full, sep])
    return short, long


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--draft", action="append", default=[], help="draft dir (repeatable)")
    ap.add_argument("--ngram", default="")
    ap.add_argument("--data", required=True)
    ap.add_argument("--prompts", type=int, default=30)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--draft-threads", type=int, default=0, help="drafter threads (0 = --threads)")
    ap.add_argument("--n", type=int, default=1, help="streams per reply (live serves best-of-4)")
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--long", type=int, default=1536)
    ap.add_argument("--modes", default="none,ngram1,draft-s5-t0.25")
    ap.add_argument("--which", default="short,long")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from tokenizers import Tokenizer

    eng = NativeEngine(args.model, threads=args.threads)
    tok = Tokenizer.from_file(str(Path(args.model) / "tokenizer.json"))
    bos, sep, eos = (tok.token_to_id(t) for t in ("<bos>", "<sep>", "<eos>"))
    nl = tok.encode("\n", add_special_tokens=False).ids[-1]
    short, long = prompts(Path(args.data), args.prompts, args.long, bos, sep, nl)
    models = {f"d{i}": DraftModel(p, threads=args.draft_threads or args.threads, vocab=eng.cfg.vocab) for i, p in enumerate(args.draft)}

    def make(mode: str):
        """none | ngram<K> | draft[i]-<s|a><K>-t<tau>[-w<window>]  (s: sampled q, a: argmax; window default 64)"""
        if mode == "none":
            return None, 0
        if mode.startswith("ngram"):
            tables, vocab = load_ngram_tables(Path(args.ngram))
            return CountingNgram(tables, vocab=vocab, no_repeat_ngram=LIVE.no_repeat_ngram_size), int(mode[5:])
        parts = mode.split("-")
        head, kind, tau = parts[:3]
        window = int(parts[3][1:]) if len(parts) > 3 else 64
        idx = head[5:] or "0"
        return ModelDrafter(models[f"d{idx}"], sampled=kind[0] == "s", tau=float(tau[1:]), window=window), int(kind[1:])

    modes = args.modes.split(",")
    drafters = {m: make(m) for m in modes}
    results = {}
    for which in args.which.split(","):
        ps = short if which == "short" else long
        agg = {m: dict(tokens=0, decode_s=0.0, ttft=[], replies=0, total_s=0.0) for m in modes}
        for m in modes:
            d = drafters[m][0]
            if d is not None and hasattr(d, "stats"):
                (d.reset_stats() if hasattr(d, "reset_stats") else None)
        # warm-up
        for m in modes:
            d, k = drafters[m]
            kw = dict(n=1, max_new=16, sampling=LIVE, eos_id=eos, seed=1)
            eng.generate(ps[0], **kw) if d is None else eng.spec_generate(ps[0], drafter=d, k=k, **kw)
        if which == "short":
            for m in modes:  # warm-up rounds pollute the counts
                d = drafters[m][0]
                if isinstance(d, CountingNgram):
                    d.stats = dict(proposed_at=[0] * 16, accepted_at=[0] * 16, drafted=0, accepted=0, rounds=0)
                elif d is not None:
                    d.reset_stats()
        for j, p in enumerate(ps):
            for m in modes:
                d, k = drafters[m]
                kw = dict(n=args.n, max_new=args.max_new, sampling=LIVE, eos_id=eos, seed=100 + j)
                o = eng.generate(p, **kw) if d is None else eng.spec_generate(p, drafter=d, k=k, **kw)
                a = agg[m]
                c = o.counts[o.best]
                a["tokens"] += c - 1
                a["decode_s"] += o.last_s - o.ttft_s
                a["ttft"].append(o.ttft_s)
                a["total_s"] += o.total_s
                a["replies"] += 1
        res = {}
        for m in modes:
            a = agg[m]
            d = drafters[m][0]
            r = dict(
                replies=a["replies"],
                tokens=a["tokens"],
                decode_tok_s=round(a["tokens"] / max(1e-9, a["decode_s"]), 1),
                ttft_ms_median=round(1000 * float(np.median(a["ttft"])), 2),
                ttft_ms_mean=round(1000 * float(np.mean(a["ttft"])), 2),
                end_to_end_tok_s=round((a["tokens"] + a["replies"]) / max(1e-9, a["total_s"]), 1),
            )
            if d is not None and hasattr(d, "stats"):
                st = d.stats
                pa, aa = st["proposed_at"], st["accepted_at"]
                r["accept_per_position"] = [round(aa[i] / pa[i], 3) for i in range(len(pa)) if pa[i]]
                r["proposed_per_position"] = [pa[i] for i in range(len(pa)) if pa[i]]
                r["mean_drafted_per_round"] = round(st["drafted"] / max(1, st["rounds"]), 2)
                r["mean_accepted_per_round"] = round(st["accepted"] / max(1, st["rounds"]), 2)
            res[m] = r
            print(which, m, json.dumps(r), flush=True)
        results[which] = res
    if args.out:
        Path(args.out).write_text(json.dumps(dict(args=vars(args), results=results, time=time.ctime()), indent=1))


if __name__ == "__main__":
    main()
