"""Accuracy vs test-time loop count, per hop count, plus convergence early exit.

    nice -n 19 .venv/bin/python -m experiments.latent_loop.evaluate \
        --runs looped base_params base_flops --threads 3

For every hop count 1..8 (5..8 never seen in training) this draws a fixed
test set (seed disjoint from training), unrolls each model up to `--max-loops`
and reads the answer distribution at `<sep>` after every loop: one pass gives
the whole accuracy-vs-loops curve.

Accuracy = argmax over {"true", "false"} (the two answer tokens). Full-vocab
argmax accuracy is recorded too, as a check the model isn't winning on the
restricted readout while putting its mass elsewhere.

Early exit: after loop t, compare the full-vocab softmax at `<sep>` with the
one after loop t-1; an example exits at the first t >= 2 whose total-variation
distance is < eps (or at max-loops). Examples don't interact (causal attention
within one sequence), so computing every loop for the batch and then picking
each example's exit point gives exactly what per-example early exit would.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from .model import LoopedLM
from .prontoqa import MAX_HOPS
from .train import HERE, TOKENIZER, Encoder, make_batch

LOOPS_REPORT = list(range(1, 17)) + [20, 24, 32]
EPSILONS = [0.1, 0.05, 0.02, 0.01, 0.005]


def load(name: str, vocab: int) -> tuple[LoopedLM, dict]:
    ck = torch.load(HERE / "runs" / name / "model.pt", map_location="cpu")
    c = ck["config"]
    m = LoopedLM(vocab, d=c["d"], n_heads=c["heads"], n_blocks=c["n_blocks"])
    m.load_state_dict(ck["model"])
    m.eval()
    return m, c | {"step": ck["step"]}


@torch.no_grad()
def eval_hops(model: LoopedLM, enc: Encoder, hops: int, n: int, max_loops: int, seed: int, bs: int = 100):
    rng = random.Random(seed * 1000 + hops)
    correct = torch.zeros(max_loops)      # restricted {true,false} argmax
    correct_full = torch.zeros(max_loops)  # full-vocab argmax
    tv = []                                # (n, max_loops) TV distance to previous loop
    ok = []                                # (n, max_loops) restricted correctness
    for start in range(0, n, bs):
        idx, pos, tgt = make_batch(enc, [hops] * min(bs, n - start), rng)
        y = tgt[:, 0]
        sep = pos[:, :1]
        prev = None
        tvs, oks = [], []
        for t, h in enumerate(model.states(idx, max_loops)):
            g = h.gather(1, sep.unsqueeze(-1).expand(-1, -1, model.d))
            logits = model.head(g)[:, 0]
            p = logits.softmax(-1)
            two = logits[:, [enc.true_id, enc.false_id]]
            pred = torch.where(two[:, 0] >= two[:, 1], enc.true_id, enc.false_id)
            c = (pred == y).float()
            correct[t] += c.sum()
            correct_full[t] += (logits.argmax(-1) == y).float().sum()
            tvs.append(torch.full((len(y),), float("inf")) if prev is None else 0.5 * (p - prev).abs().sum(-1))
            oks.append(c)
            prev = p
        tv.append(torch.stack(tvs, 1))
        ok.append(torch.stack(oks, 1))
    tv, ok = torch.cat(tv), torch.cat(ok)
    res = {
        "acc": (correct / n).tolist(),
        "acc_full_vocab": (correct_full / n).tolist(),
        "early_exit": {},
    }
    for eps in EPSILONS:
        hit = tv < eps
        # first loop index with hit; max_loops-1 if never
        first = torch.where(hit.any(1), hit.float().argmax(1), torch.full((n,), max_loops - 1))
        acc = ok[torch.arange(n), first].mean().item()
        loops = (first + 1).float()
        res["early_exit"][str(eps)] = {
            "acc": acc, "mean_loops": loops.mean().item(),
            "median_loops": loops.median().item(), "max_loops": loops.max().item(),
            "never_converged": (~hit.any(1)).float().mean().item(),
        }
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["looped", "base_params", "base_flops"])
    ap.add_argument("--n", type=int, default=500, help="test examples per hop count")
    ap.add_argument("--max-loops", type=int, default=32)
    ap.add_argument("--seed", type=int, default=777)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--out", type=Path, default=HERE / "results.json")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    enc = Encoder(TOKENIZER)
    out = json.loads(args.out.read_text()) if args.out.exists() else {}
    for name in args.runs:
        model, cfg = load(name, enc.vocab_size)
        looped = cfg["r_max"] > 1
        max_loops = args.max_loops if looped else 1
        out[name] = {"config": cfg, "hops": {}}
        for hops in range(1, MAX_HOPS + 1):
            r = eval_hops(model, enc, hops, args.n, max_loops, args.seed)
            out[name]["hops"][hops] = r
            accs = r["acc"]
            show = {k: round(accs[k - 1], 3) for k in LOOPS_REPORT if k <= len(accs)}
            print(name, "hops", hops, show,
                  {e: (round(v["acc"], 3), round(v["mean_loops"], 2)) for e, v in r["early_exit"].items()} if looped else "",
                  flush=True)
        args.out.write_text(json.dumps(out, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
