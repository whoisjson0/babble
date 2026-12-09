"""Train booper's speculative-decoding draft model on CPU.

A small dense decoder (RMSNorm, RoPE MHA, SwiGLU) over booper's 16384-token
BPE vocabulary. The output head is the tied embedding restricted to the
``--head-vocab`` most frequent reply tokens: the drafter only ever proposes,
so it never needs the long tail, and the head is what dominates per-token
weight reads. The input embedding stays full-vocab (one row read per token).
The embedding is initialized from booper's own embedding projected onto its
top principal directions.

Training windows: examples (`prep.py`) are packed into ``--seq``-token rows
with block-diagonal attention and per-example RoPE positions starting at 0.
An example longer than a row is cut to a window that ends inside its reply,
which is also how the drafter sees context at serving time (a tail window of
the prompt). Loss: cross-entropy over the head vocabulary on reply targets,
plus ``--prompt-weight`` on transcript targets.

    nice -n 19 python experiments/spec_draft/train.py --data artifacts/spec-draft/data \
        --booper MODEL_DIR --out artifacts/spec-draft/run1 --threads 3 --hours 3
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Cfg:
    def __init__(self, **kw):
        self.vocab = 16384
        self.d = 256
        self.layers = 4
        self.heads = 4
        self.ffn = 640
        self.head_vocab = 4096
        self.rope_theta = 10000.0
        self.max_pos = 1024
        self.eps = 1e-5
        self.__dict__.update(kw)

    def to_dict(self):
        return dict(self.__dict__)


def rope_tables(cfg: Cfg):
    hd = cfg.d // cfg.heads
    inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))
    t = torch.arange(cfg.max_pos, dtype=torch.float64)[:, None] * inv[None]
    return torch.cos(t).float(), torch.sin(t).float()


def apply_rope(x, cos, sin):  # x [B, H, L, hd]; cos/sin [B, 1, L, hd/2]  (half-split layout, like HF)
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h], x[..., h:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


class Block(nn.Module):
    def __init__(self, cfg: Cfg):
        super().__init__()
        d, f = cfg.d, cfg.ffn
        self.n1 = nn.RMSNorm(d, eps=cfg.eps)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.n2 = nn.RMSNorm(d, eps=cfg.eps)
        self.gu = nn.Linear(d, 2 * f, bias=False)
        self.down = nn.Linear(f, d, bias=False)
        self.h = cfg.heads

    def forward(self, x, cos, sin, mask):
        B, L, D = x.shape
        hd = D // self.h
        q, k, v = self.qkv(self.n1(x)).view(B, L, 3, self.h, hd).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.o(a.transpose(1, 2).reshape(B, L, D))
        g, u = self.gu(self.n2(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(g) * u)


class Draft(nn.Module):
    def __init__(self, cfg: Cfg, head_ids: torch.Tensor):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(cfg.vocab, cfg.d)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.RMSNorm(cfg.d, eps=cfg.eps)
        self.register_buffer("head_ids", head_ids.long(), persistent=True)
        cos, sin = rope_tables(cfg)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        for b in self.blocks:  # small residual-branch init
            nn.init.normal_(b.o.weight, std=0.02 / math.sqrt(2 * cfg.layers))
            nn.init.normal_(b.down.weight, std=0.02 / math.sqrt(2 * cfg.layers))

    def hidden(self, ids, pos, mask):
        x = self.emb(ids)
        cos = self.cos[pos][:, None]
        sin = self.sin[pos][:, None]
        for b in self.blocks:
            x = b(x, cos, sin, mask)
        return self.norm(x)

    def head_logits(self, h):
        return h @ self.emb.weight[self.head_ids].t()


def load_data(path: Path):
    toks = np.load(path / "tokens.npy", mmap_mode="r")
    offs = np.load(path / "offsets.npy")
    rs = np.load(path / "reply_start.npy")
    return toks, offs, rs


class Packer:
    """Rows of `seq` tokens packed from examples. Yields (ids, tgt_class, weight, pos, doc).

    ``sources``: [(toks, offs, rs, idx, weight)] -- each example is drawn from
    a source with probability proportional to its weight (e.g. the dataset
    and booper's own sampled replies)."""

    def __init__(self, sources, seq, rng, remap, prompt_w):
        self.src = sources
        w = np.asarray([s[4] for s in sources], dtype=np.float64)
        self.p = w / w.sum()
        self.seq, self.rng, self.remap, self.pw = seq, rng, remap, prompt_w
        self.order = [rng.permutation(s[3]) for s in sources]
        self.cur = [0] * len(sources)

    def next_example(self):
        k = int(self.rng.choice(len(self.src), p=self.p)) if len(self.src) > 1 else 0
        toks, offs, rs, idx, _ = self.src[k]
        if self.cur[k] >= len(self.order[k]):
            self.order[k] = self.rng.permutation(idx)
            self.cur[k] = 0
        i = self.order[k][self.cur[k]]
        self.cur[k] += 1
        a, b, r = offs[i], offs[i + 1], rs[i]
        x = np.asarray(toks[a:b], dtype=np.int64)
        L = self.seq + 1  # tokens incl. the last target
        n = len(x)
        if n > L:
            lo_end = max(r + 1, L)  # window must end inside the reply
            end = int(self.rng.integers(lo_end, n + 1)) if n > lo_end else n
            start = end - L
            x = x[start:end]
            r = max(0, r - start)
        return x, r

    def batch(self, B):
        ids = np.zeros((B, self.seq), np.int64)
        tgt = np.full((B, self.seq), -100, np.int64)
        w = np.zeros((B, self.seq), np.float32)
        pos = np.zeros((B, self.seq), np.int64)
        doc = np.full((B, self.seq), -1, np.int64)
        for bi in range(B):
            t = 0
            d = 0
            while t < self.seq - 8:
                x, r = self.next_example()
                n = min(len(x) - 1, self.seq - t)
                if n < 2:
                    break
                ids[bi, t:t + n] = x[:n]
                y = self.remap[x[1:n + 1]]
                tgt[bi, t:t + n] = y
                # target j predicts x[j+1]: a reply target when j+1 >= r
                ww = np.where(np.arange(1, n + 1) >= r, 1.0, self.pw).astype(np.float32)
                ww[y < 0] = 0.0
                w[bi, t:t + n] = ww
                pos[bi, t:t + n] = np.arange(n)
                doc[bi, t:t + n] = d
                t += n
                d += 1
        tgt[tgt < 0] = 0
        return (torch.from_numpy(ids), torch.from_numpy(tgt), torch.from_numpy(w),
                torch.from_numpy(pos), torch.from_numpy(doc))


def make_mask(doc):
    same = doc[:, :, None] == doc[:, None, :]
    causal = torch.ones(doc.shape[1], doc.shape[1], dtype=torch.bool).tril()
    m = same & causal & (doc[:, :, None] >= 0)
    m |= torch.eye(doc.shape[1], dtype=torch.bool)  # padding rows attend to themselves (no NaN)
    return m[:, None]


def pca_init(booper_dir: Path, d: int) -> torch.Tensor:
    from safetensors.torch import load_file

    w = load_file(str(booper_dir / "model-int8.safetensors"))
    e = w["model.embed_tokens.weight"]
    if e.dtype == torch.int8:
        e = e.float() * w["model.embed_tokens.weight.scale"].float().reshape(-1, 1)
    e = e.float()
    e = e - e.mean(0, keepdim=True)
    _, _, v = torch.linalg.svd(e[:: 1], full_matrices=False)
    p = e @ v[:d].t()
    return p * (0.02 / p.std())


def evaluate(model, packer, batches, B):
    model.eval()
    tot = n = acc = 0.0
    with torch.no_grad():
        for _ in range(batches):
            ids, tgt, w, pos, doc = packer.batch(B)
            h = model.hidden(ids, pos, make_mask(doc))
            lg = model.head_logits(h)
            rep = w == 1.0
            l = F.cross_entropy(lg[rep], tgt[rep], reduction="sum")
            tot += float(l)
            n += int(rep.sum())
            acc += float((lg[rep].argmax(-1) == tgt[rep]).sum())
    model.train()
    return tot / max(1, n), acc / max(1, n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--booper", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--hours", type=float, default=3.0)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--prompt-weight", type=float, default=0.25)
    ap.add_argument("--cfg", default="{}", help="JSON overrides for Cfg")
    ap.add_argument("--bench", type=int, default=0, help="time N steps and exit")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init", default="", help="start from this checkpoint's weights (and head vocabulary)")
    ap.add_argument("--data2", default="", help="second source (e.g. distill.py output)")
    ap.add_argument("--mix", type=float, default=0.5, help="fraction of examples drawn from --data2")
    args = ap.parse_args()

    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    init = torch.load(args.init, map_location="cpu", weights_only=False) if args.init else None
    cfg = Cfg(**{**(init["cfg"] if init else {}), **json.loads(args.cfg)})
    toks, offs, rs = load_data(Path(args.data))
    nex = len(rs)
    rng = np.random.default_rng(0)
    perm = rng.permutation(nex)
    val_idx, tr_idx = perm[:4000], perm[4000:]

    # head vocabulary: most frequent reply tokens (+ eos always), from a sample
    sample = perm[4000:204000]
    cnt = np.zeros(cfg.vocab, np.int64)
    for i in sample:
        np.add.at(cnt, np.asarray(toks[offs[i] + rs[i]: offs[i + 1]], dtype=np.int64), 1)
    order = np.argsort(-cnt, kind="stable")
    head = order[: cfg.head_vocab]
    eos = 16383
    if eos not in head:
        head[-1] = eos
    head = np.sort(head)
    if init is not None:
        head = init["model"]["head_ids"].numpy().astype(np.int64)
    cov = cnt[head].sum() / cnt.sum()
    remap = np.full(cfg.vocab, -1, np.int64)
    remap[head] = np.arange(len(head))
    print(f"examples {nex}, head vocab {len(head)} covers {cov:.4f} of reply tokens", flush=True)

    model = Draft(cfg, torch.from_numpy(head))
    with torch.no_grad():
        if init is not None:
            model.load_state_dict(init["model"])
        else:
            model.emb.weight.copy_(pca_init(Path(args.booper), cfg.d))
    nparam = sum(p.numel() for p in model.parameters())
    body = nparam - model.emb.weight.numel()
    print(f"params {nparam/1e6:.2f}M (body {body/1e6:.2f}M, head read {len(head)*cfg.d/1e6:.2f}M)", flush=True)

    decay = [p for n_, p in model.named_parameters() if p.dim() >= 2]
    nodecay = [p for n_, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.05}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.95))
    step = 0
    tokens_seen = 0
    if args.resume and (out / "ckpt.pt").exists():
        ck = torch.load(out / "ckpt.pt", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step, tokens_seen = ck["step"], ck["tokens"]
    sources = [(toks, offs, rs, tr_idx, 1.0 - (args.mix if args.data2 else 0.0))]
    val_src = [(toks, offs, rs, val_idx, 1.0)]
    if args.data2:
        t2, o2, r2 = load_data(Path(args.data2))
        p2 = np.random.default_rng(0).permutation(len(r2))
        nv = min(max(200, len(r2) // 50), len(r2) // 5)
        sources.append((t2, o2, r2, p2[nv:], args.mix))
        val_src = [(t2, o2, r2, p2[:nv], 1.0)]  # evaluate on booper's own replies
        print(f"data2 {len(r2)} examples (mix {args.mix}), validating on {nv} of them", flush=True)
    tr = Packer(sources, args.seq, np.random.default_rng(1 + step), remap, args.prompt_weight)
    va = Packer(val_src, args.seq, np.random.default_rng(12345), remap, args.prompt_weight)
    budget = args.hours * 3600
    t0 = time.time()
    # estimate total steps from measured speed after warm-up; cosine over time instead of steps
    log = open(out / "train.log", "a")
    (out / "cfg.json").write_text(json.dumps(dict(cfg=cfg.to_dict(), args=vars(args)), indent=1))
    np.save(out / "head_ids.npy", head)
    ema = None
    last_eval = time.time()
    while True:
        el = time.time() - t0
        frac = min(1.0, el / budget)
        if args.bench and step >= args.bench:
            break
        if not args.bench and frac >= 1.0:
            break
        lr = args.lr * min(1.0, (step + 1) / args.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * frac)))
        for g in opt.param_groups:
            g["lr"] = lr
        ids, tgt, w, pos, doc = tr.batch(args.batch)
        h = model.hidden(ids, pos, make_mask(doc))
        lg = model.head_logits(h)
        l = F.cross_entropy(lg.view(-1, lg.shape[-1]), tgt.view(-1), reduction="none")
        loss = (l * w.view(-1)).sum() / w.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        tokens_seen += int((doc >= 0).sum())
        lv = float(loss.detach())
        ema = lv if ema is None else 0.98 * ema + 0.02 * lv
        if step % 50 == 0 or args.bench:
            msg = f"step {step} t {el/60:.1f}m tok {tokens_seen/1e6:.2f}M lr {lr:.2e} loss {ema:.4f} tok/s {tokens_seen/max(1e-9, time.time()-t0):.0f}"
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()
        if not args.bench and time.time() - last_eval > 900:
            vl, va_acc = evaluate(model, va, 20, args.batch)
            msg = f"eval step {step} reply_ce {vl:.4f} top1 {va_acc:.4f}"
            print(msg, flush=True)
            log.write(msg + "\n")
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, tokens=tokens_seen, cfg=cfg.to_dict()), out / "ckpt.pt")
            last_eval = time.time()
    if args.bench:
        return
    vl, va_acc = evaluate(model, va, 60, args.batch)
    msg = f"final step {step} tokens {tokens_seen} reply_ce {vl:.4f} top1 {va_acc:.4f}"
    print(msg, flush=True)
    log.write(msg + "\n")
    torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=step, tokens=tokens_seen, cfg=cfg.to_dict()), out / "ckpt.pt")
    torch.save(dict(model=model.state_dict(), cfg=cfg.to_dict(), head_ids=head), out / "final.pt")


if __name__ == "__main__":
    main()
