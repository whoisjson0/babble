"""Train a looped transformer (or a fixed-depth baseline) on ProntoQA-style
questions with 1..max-hops hops, generated on the fly.

    nice -n 19 .venv/bin/python -m experiments.latent_loop.train \
        --name looped --n-blocks 2 --r-min 1 --r-max 8 --threads 1

Loss is next-token cross-entropy over the full 16k vocab at the two answer
positions only (`<sep>` -> answer, answer -> `<eos>`). The prompt itself is
fully determined noise (random names), so LM loss on it would just teach the
model the generator's sampling distribution.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .model import LoopedLM
from .prontoqa import N_SENTENCES, Encoder, generate, inline_queries

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TOKENIZER = ROOT / "artifacts" / "hf-booper-pretrain" / "tokenizer.json"


def make_batch(enc: Encoder, hops: list[int], rng: random.Random, n_sentences: int = N_SENTENCES,
               query_first: bool = False, p_decoy: float = 1.0, inline_max: int = 0):
    """Returns idx (B,T), pos (B,P) and tgt (B,P): column 0 = the real answer
    (predicted at <sep>), column 1 = <eos>, the rest = inline training
    questions (padded with target -100)."""
    rows, seps, sups = [], [], []
    for h in hops:
        ex = generate(h, rng, n_sentences, decoy=rng.random() < p_decoy)
        inl = inline_queries(ex, rng.randint(0, inline_max), rng) if inline_max else []
        ids, sep, sup = enc.pair(ex, query_first, inl)
        rows.append(ids)
        seps.append(sep)
        sups.append(sup)
    T = max(map(len, rows))
    idx = torch.full((len(rows), T), enc.sp.pad, dtype=torch.long)
    for i, r in enumerate(rows):
        idx[i, : len(r)] = torch.tensor(r)
    sep = torch.tensor(seps)
    K = max(map(len, sups))
    pos = torch.zeros((len(rows), 2 + K), dtype=torch.long)
    tgt = torch.full((len(rows), 2 + K), -100, dtype=torch.long)
    pos[:, 0], pos[:, 1] = sep, sep + 1                  # predict answer, then eos
    tgt[:, 0] = idx[torch.arange(len(rows)), sep + 1]
    tgt[:, 1] = idx[torch.arange(len(rows)), sep + 2]
    for i, sup in enumerate(sups):
        for j, (p, a) in enumerate(sup):
            pos[i, 2 + j], tgt[i, 2 + j] = p, a
    return idx, pos, tgt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--n-blocks", type=int, default=2)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--r-min", type=int, default=1)
    ap.add_argument("--r-max", type=int, default=8)
    ap.add_argument("--max-hops", type=int, default=4)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-sentences", type=int, default=N_SENTENCES)
    ap.add_argument("--query-first", action="store_true", help="question before the facts (default: after)")
    ap.add_argument("--inline-max", type=int, default=6,
                    help="up to this many extra supervised 'Max is a X' questions per training prompt")
    ap.add_argument("--curriculum-frac", type=float, default=0.3,
                    help="max hop count ramps 1 -> --max-hops over this fraction of steps")
    ap.add_argument("--lm-weight", type=float, default=0.0,
                    help="weight of the auxiliary next-token loss over the prompt (0 = answer-only)")
    ap.add_argument("--decoy-frac", type=float, default=0.3,
                    help="P(decoy chain) ramps 0 -> 1 over this fraction of steps (0 = always decoy)")
    ap.add_argument("--time-budget-min", type=float, default=0, help="stop early after this many minutes (0 = off)")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    out = HERE / "runs" / args.name
    out.mkdir(parents=True, exist_ok=True)
    enc = Encoder(TOKENIZER)
    # Every id the generator can emit (prompt side), for the auxiliary LM
    # loss: a ~100-way softmax instead of 16k, and a dense training signal --
    # chain concepts recur (object, then later subject), so predicting the
    # next concept rewards the same copy/lookup attention the answer needs.
    _r = random.Random(12345)
    used = set()
    for h in range(1, 9):
        for _ in range(300):
            used.update(make_batch(enc, [h], _r, args.n_sentences, args.query_first, 1.0, args.inline_max)[0][0].tolist())
    used.discard(enc.sp.pad)
    lm_ids = torch.tensor(sorted(used))
    remap = torch.full((enc.vocab_size,), -100, dtype=torch.long)
    remap[lm_ids] = torch.arange(len(lm_ids))
    model = LoopedLM(enc.vocab_size, d=args.d, n_heads=args.heads, n_blocks=args.n_blocks)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1, betas=(0.9, 0.95))
    cfg = vars(args) | {"params": model.n_params(), "vocab": enc.vocab_size}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    print(json.dumps(cfg), flush=True)

    rng = random.Random(args.seed)
    log = (out / "train_log.jsonl").open("a")
    t0 = time.time()
    ema_loss = ema_acc = None
    for step in range(1, args.steps + 1):
        lr = args.lr * min(1.0, step / args.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / args.steps)))
        lr = max(lr, args.lr * 0.05) if step > args.warmup else lr
        for g in opt.param_groups:
            g["lr"] = lr
        prog = step / max(1, args.curriculum_frac * args.steps)
        cur_max = min(args.max_hops, 1 + int(prog * args.max_hops))
        hops = [rng.randint(1, cur_max) for _ in range(args.batch)]
        p_decoy = 1.0 if args.decoy_frac <= 0 else min(1.0, step / (args.decoy_frac * args.steps))
        idx, pos, tgt = make_batch(enc, hops, rng, args.n_sentences, args.query_first, p_decoy, args.inline_max)
        r = rng.randint(args.r_min, args.r_max)
        if args.lm_weight > 0:
            logits, lm_logits = model.answer_logits(idx, pos, r, lm_ids)
            # predict prompt token t+1 from t, up to and including <sep>
            lm_tgt = remap[idx[:, 1:]].clone()
            after_sep = torch.arange(idx.shape[1] - 1)[None, :] >= pos[:, :1]
            lm_tgt[after_sep] = -100
            lm_loss = F.cross_entropy(lm_logits[:, :-1].reshape(-1, len(lm_ids)), lm_tgt.reshape(-1), ignore_index=-100)
        else:
            logits, lm_loss = model.answer_logits(idx, pos, r), torch.zeros(())
        ans_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), ignore_index=-100)
        inl = tgt[:, 2:] != -100
        inl_acc = ((logits[:, 2:].argmax(-1) == tgt[:, 2:]) & inl).sum().item() / max(1, inl.sum().item())
        loss = ans_loss + args.lm_weight * lm_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        acc = (logits[:, 0].argmax(-1) == tgt[:, 0]).float().mean().item()
        ema_loss = ans_loss.item() if ema_loss is None else 0.98 * ema_loss + 0.02 * ans_loss.item()
        ema_lm = lm_loss.item() if step == 1 else 0.98 * ema_lm + 0.02 * lm_loss.item()
        ema_acc = acc if ema_acc is None else 0.98 * ema_acc + 0.02 * acc
        ema_inl = inl_acc if step == 1 else 0.98 * ema_inl + 0.02 * inl_acc
        if step % 25 == 0 or step == 1:
            rec = {"step": step, "r": r, "max_hop": cur_max, "p_decoy": round(p_decoy, 2), "loss": round(ema_loss, 4), "lm": round(ema_lm, 3), "acc": round(ema_acc, 4), "inline_acc": round(ema_inl, 3),
                   "lr": round(lr, 6), "min": round((time.time() - t0) / 60, 2)}
            log.write(json.dumps(rec) + "\n")
            log.flush()
            print(rec, flush=True)
        if step % 500 == 0:
            torch.save({"model": model.state_dict(), "config": cfg, "step": step}, out / "model.pt")
        if args.time_budget_min and (time.time() - t0) / 60 > args.time_budget_min:
            print(f"time budget hit at step {step}", flush=True)
            break
    torch.save({"model": model.state_dict(), "config": cfg | {"steps_done": step}, "step": step}, out / "model.pt")
    print("done", flush=True)


if __name__ == "__main__":
    main()
