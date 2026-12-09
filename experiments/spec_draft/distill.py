"""Sample booper's own replies to public prompts, for draft-model distillation.

Prompts are the training split of `prep.py`'s Discord-Dialogues examples (the
transcript up to ``<sep>``; never any data/ directory). Each prompt gets
``--samples`` replies from the served model at the live sampling settings
(one `generate` call, n streams), written in the same layout as `prep.py`
(tokens.npy / offsets.npy / reply_start.npy) so `train.py --data` reads it.

    nice -n 19 python experiments/spec_draft/distill.py --model MODEL_DIR \
        --data artifacts/spec-draft/data --out artifacts/spec-draft/kd --prompts 30000 --threads 3
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from babble.leanserve import SamplingConfig
from babble.nativeserve import NativeEngine

LIVE = SamplingConfig(temperature=0.5, top_k=40, top_p=0.9, repetition_penalty=1.15, no_repeat_ngram_size=4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompts", type=int, default=30000)
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=160)
    ap.add_argument("--max-prompt", type=int, default=768, help="skip longer prompts (cost)")
    ap.add_argument("--hours", type=float, default=1.0)
    args = ap.parse_args()

    data = Path(args.data)
    toks = np.load(data / "tokens.npy", mmap_mode="r")
    offs = np.load(data / "offsets.npy")
    rs = np.load(data / "reply_start.npy")
    perm = np.random.default_rng(0).permutation(len(rs))
    train = perm[4000:]  # train.py's split: never sample the held-out benchmark prompts
    pick = np.random.default_rng(7).choice(train, size=min(args.prompts, len(train)), replace=False)

    eng = NativeEngine(args.model, threads=args.threads)
    eos = 16383
    out_toks, starts = [], []
    t0 = time.time()
    n_tok = 0
    for j, i in enumerate(pick):
        if time.time() - t0 > args.hours * 3600:
            break
        p = np.asarray(toks[offs[i]: offs[i] + rs[i]]).tolist()
        if len(p) > args.max_prompt:
            continue
        o = eng.generate(p, n=args.samples, max_new=args.max_new, sampling=LIVE, eos_id=eos, seed=10_000 + j)
        for row in o.tokens:
            if not row:
                continue
            if row[-1] != eos and len(row) < args.max_new:
                row = [*row, eos]
            seq = p + row
            out_toks.append(np.asarray(seq, dtype=np.uint16))
            starts.append(len(p))
            n_tok += len(row)
        if j % 200 == 0:
            el = time.time() - t0
            print(f"{j} prompts, {len(starts)} replies, {n_tok} reply tokens, {n_tok / max(el, 1e-9):.0f} tok/s", flush=True)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    lens = np.asarray([len(t) for t in out_toks], dtype=np.int64)
    np.save(out / "tokens.npy", np.concatenate(out_toks))
    np.save(out / "offsets.npy", np.concatenate([[0], np.cumsum(lens)]))
    np.save(out / "reply_start.npy", np.asarray(starts, dtype=np.int64))
    print(f"done: {len(starts)} replies, {n_tok} reply tokens")


if __name__ == "__main__":
    main()
