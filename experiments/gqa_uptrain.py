"""Cheaper attention / head for booper by surgery + a short distillation fine-tune.

Two independent conversions of a booper INT8 export, each optionally combined:

* ``--kv-heads N``: grouped-query attention. The 14 per-head K/V projections
  are mean-pooled into N groups of 14/N consecutive heads (Ainslie et al. 2023,
  "GQA: Training Generalized Multi-Query Transformer Models from Multi-Head
  Checkpoints"). RoPE is linear, so pooling the projection weights equals
  pooling the roped keys. N must divide 14: 7 or 2 (or 1).
* ``--lowrank R``: the tied 16384x896 embedding / lm_head becomes A[V,R] @ B[R,H]
  (truncated SVD, A = U S, B = V^T). The lookup is A[tok] @ B; the head is
  A @ (B @ x), which reads V*R + R*H weights per token instead of V*H.

The converted model is then fine-tuned briefly with the *original* model as
teacher: loss = KL(teacher || student) over every real position of each
sequence (prompt and response), on `mookiezi/Discord-Dialogues` conversations
in the served layout (``<bos> role transcript <sep> reply <eos>``). Distilling
on full distributions is far more sample-efficient than CE on response tokens,
and it pulls the student back toward the exact model it replaces rather than
toward the fine-tune data. Only public data is used; the held-out split is a
content-hash split of whole conversations.

Eval (``--eval``): per source (held-out Discord-Dialogues, no_robots test), the
response bits/char, mean KL to the teacher, and teacher top-1 agreement on
response positions.

Exports land in ``runs/gqa/<name>/export`` as the standard INT8 layout
(`babble.hfserve._load_int8` loads them; config.json carries the new
``num_key_value_heads``). A low-rank head is additionally written to
``lowrank-head.safetensors`` (int8 per-row A and B) and announced by
``babble_lowrank_head`` in config.json; `model-int8.safetensors` keeps the
dense product A @ B as the embedding so every other loader still works.

Run (nice, 3 threads -- the live bot shares this CPU):
  nice -n 19 .venv/bin/python experiments/gqa_uptrain.py --name gqa2 --kv-heads 2 --tokens 4e6
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
# experiments/ (this script's dir) holds a tabulate.py that shadows the package torch imports
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sft"))

BASE = Path(os.environ.get("BOOPER_BASE", Path.home() / "babble-live/artifacts/hf-booper-surgery-L0123-k1.0"))
RUNS = ROOT / "runs" / "gqa"
LOWRANK_FILE = "lowrank-head.safetensors"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ surgery


def pool_kv(model, kv_heads: int) -> None:
    """Mean-pool k_proj / v_proj of every layer into `kv_heads` groups, in place."""
    cfg = model.config
    nh = cfg.num_attention_heads
    hd = cfg.hidden_size // nh
    assert cfg.num_key_value_heads == nh, "base is expected to be full MHA"
    assert nh % kv_heads == 0, f"{kv_heads} does not divide {nh}"
    g = nh // kv_heads
    for layer in model.model.layers:
        attn = layer.self_attn
        for name in ("k_proj", "v_proj"):
            lin = getattr(attn, name)
            w = lin.weight.data.view(kv_heads, g, hd, -1).mean(1).reshape(kv_heads * hd, -1)
            new = nn.Linear(w.shape[1], w.shape[0], bias=False)
            new.weight.data.copy_(w)
            setattr(attn, name, new)
        attn.num_key_value_groups = g
        if hasattr(attn, "config"):
            attn.config.num_key_value_heads = kv_heads
    cfg.num_key_value_heads = kv_heads


class LowRankHead(nn.Module):
    """The output head factorized as A[V,R] @ B[R,H] (logits = A (B x)).

    Only the head: the input embedding stays the dense table, since a lookup
    reads one row per token and costs nothing in bandwidth.
    """

    def __init__(self, weight: torch.Tensor, rank: int):
        super().__init__()
        u, s, vh = torch.linalg.svd(weight.detach().cpu().to(torch.float64), full_matrices=False)  # no float64 on MPS
        self.a = nn.Parameter((u[:, :rank] * s[:rank]).to(torch.float32).contiguous())
        self.b = nn.Parameter(vh[:rank].to(torch.float32).contiguous())
        kept = float((s[:rank] ** 2).sum() / (s**2).sum())
        log(f"lowrank: rank {rank} keeps {kept:.4f} of the head's energy")

    def forward(self, h):
        return (h @ self.b.t()) @ self.a.t()


def logits_of(model, ids, mask=None):
    """Logits at every position, or only at `mask` positions ([n, V]); the head is ~30% of the FLOPs."""
    h = model.model(input_ids=ids).last_hidden_state
    return model.lm_head(h if mask is None else h[mask])


def untie_lowrank(model, config, rank: int) -> None:
    model.lm_head = LowRankHead(model.model.embed_tokens.weight.data, rank)
    model.model.embed_tokens.weight = nn.Parameter(model.model.embed_tokens.weight.data.clone())
    config.babble_lowrank_head = {"rank": rank, "file": LOWRANK_FILE}


def load(model_dir: Path, kv_heads: int, lowrank: int = 0):
    from babble.hfserve import _load_int8

    model, config = _load_int8(model_dir)
    model.float()
    if kv_heads and kv_heads != config.num_attention_heads:
        pool_kv(model, kv_heads)
    if lowrank:
        untie_lowrank(model, config, lowrank)
    return model, config


# --------------------------------------------------------------------- data


def _val_group(group_id: str) -> bool:
    return int(group_id[:8], 16) % 50 == 0  # 2% of conversations, by content hash


def build_data(tok, want_train: int, want_val: int, cache: Path):
    """Tokenized Discord-Dialogues examples (train, val) + no_robots test examples."""
    if cache.exists():
        d = np.load(cache, allow_pickle=True)
        return list(d["train"]), list(d["val"]), list(d["nr"])
    import sft_longform as S
    from sft_longform import SFTRecord, _discord_groups, _no_robots_records, _tokenize_records

    args = SimpleNamespace(min_response=1, prompt_budget=1536, seq_len=2048, history_turns=8)
    train, val = [], []
    for records in _discord_groups("train", 8):
        target = val if _val_group(records[0].group_id) else train
        if target is val and len(val) >= want_val:
            continue
        target.extend(_tokenize_records(tok, records, args))
        if len(train) >= want_train and len(val) >= want_val:
            break
    nr_records = [
        SFTRecord(source="no_robots", group_id=S._group_id(p, r), current_user=p, response=r)
        for p, r in _no_robots_records("test")
    ]
    random.Random(0).shuffle(nr_records)
    nr = _tokenize_records(tok, nr_records[:200], args)
    np.savez(cache, train=np.array(train, dtype=object), val=np.array(val[:want_val], dtype=object), nr=np.array(nr, dtype=object))
    return train, val[:want_val], nr


def pack(examples, length: int, seed: int, limit: int | None = None):
    """Concatenate shuffled examples into `length`-token sequences (the last
    one truncated). The teacher sees the same packed input, so distilling on
    it is sound, and it reaches the long positions the bot serves (prompt
    budget 1536) that single Discord conversations (median ~100 tokens) never
    do. n_prompt = 1: every position counts as a "response" position."""
    order = list(range(len(examples)))
    random.Random(seed).shuffle(order)
    out, cur = [], []
    for i in order:
        cur.extend(int(t) for t in examples[i][0])
        if len(cur) >= length:
            out.append((np.asarray(cur[:length], dtype=np.uint16), 1))
            cur = []
            if limit and len(out) >= limit:
                break
    return out


def make_batches(examples, tokens_per_batch: int, pad: int, seed: int):
    """Length-sorted chunks under a padded-token budget, shuffled."""
    order = sorted(range(len(examples)), key=lambda i: len(examples[i][0]))
    groups, cur, width = [], [], 0
    for i in order:
        w = max(width, len(examples[i][0]))
        if cur and w * (len(cur) + 1) > tokens_per_batch:
            groups.append(cur)
            cur, w = [], len(examples[i][0])
        cur.append(i)
        width = w
    if cur:
        groups.append(cur)
    random.Random(seed).shuffle(groups)
    for g in groups:
        width = max(len(examples[i][0]) for i in g)
        ids = torch.full((len(g), width), pad, dtype=torch.long)
        resp = torch.zeros((len(g), width), dtype=torch.bool)
        real = torch.zeros((len(g), width), dtype=torch.bool)
        for r, i in enumerate(g):
            toks, n_prompt = examples[i]
            t = torch.from_numpy(np.asarray(toks, dtype=np.int64))
            ids[r, : len(t)] = t
            real[r, : len(t) - 1] = True  # positions that predict a real next token
            resp[r, n_prompt - 1 : len(t) - 1] = True  # positions predicting response tokens (+eos)
        yield ids, real, resp


# --------------------------------------------------------------------- eval


@torch.no_grad()
def evaluate(student, teacher, examples, tok, pad, tokens_per_batch=8192):
    nll = chars = agree = n = kl = 0.0
    dev = next(student.parameters()).device
    for ids, real, resp in make_batches(examples, tokens_per_batch, pad, seed=0):
        ids, real, resp = ids.to(dev), real.to(dev), resp.to(dev)
        s = logits_of(student, ids, resp).float()
        t = logits_of(teacher, ids, resp).float()
        tgt = ids[:, 1:][resp[:, :-1]]
        nll += F.cross_entropy(s, tgt, reduction="sum").item()
        sl, tl = F.log_softmax(s, -1), F.log_softmax(t, -1)
        kl += (tl.exp() * (tl - sl)).sum().item()
        agree += (s.argmax(-1) == t.argmax(-1)).sum().item()
        n += s.shape[0]
    for toks, n_prompt in examples:
        chars += len(tok.decode([int(x) for x in toks[n_prompt:]], skip_special_tokens=True)) + 1  # +1: <eos>
    return {"bits_per_char": nll / math.log(2) / chars, "kl": kl / n, "top1_agree": agree / n, "tokens": int(n)}


# ------------------------------------------------------------------- export


def int8_rows(w: torch.Tensor):
    scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 127.0
    return torch.round(w / scale).clamp(-127, 127).to(torch.int8).contiguous(), scale.to(torch.bfloat16).contiguous()


def export(model, config, out: Path) -> None:
    from safetensors.torch import save_file
    from sft_longform import export_int8
    from transformers import MixtralForCausalLM

    head = model.lm_head
    lowrank = isinstance(head, LowRankHead)
    if lowrank:
        # A plain tied Mixtral (the dense embedding as both table and head) for
        # every loader that does not know the factorization; the native engine
        # reads the factors from the sidecar.
        dense = MixtralForCausalLM(config)
        state = {k: v for k, v in model.state_dict().items() if not k.startswith("lm_head.")}
        dense.load_state_dict(state, strict=False)
        dense.tie_weights()
        src = dense
    else:
        src = model
    export_int8(src, config, BASE / "tokenizer.json", BASE, out, log)
    if lowrank:
        qa, sa = int8_rows(head.a.detach().float())
        qb, sb = int8_rows(head.b.detach().float())
        save_file({"lowrank_a": qa, "lowrank_a.scale": sa, "lowrank_b": qb, "lowrank_b.scale": sb}, str(out / LOWRANK_FILE))
        log(f"export: {out / LOWRANK_FILE}")


def load_export(out: Path):
    """An export back as a torch model, with the low-rank head as served (int8 factors)."""
    from safetensors.torch import load_file

    from babble.hfserve import _load_int8

    model, config = _load_int8(out)
    lr = getattr(config, "babble_lowrank_head", None)
    if lr:
        f = load_file(str(out / lr["file"]))
        head = LowRankHead.__new__(LowRankHead)
        nn.Module.__init__(head)
        head.a = nn.Parameter(f["lowrank_a"].float() * f["lowrank_a.scale"].float())
        head.b = nn.Parameter(f["lowrank_b"].float() * f["lowrank_b.scale"].float())
        model.model.embed_tokens.weight = nn.Parameter(model.model.embed_tokens.weight.data.clone())
        model.lm_head = head
    return model.eval()


# ----------------------------------------------------------- local stages


def attn_local_distill(student, teacher, train, pad, args, metrics) -> None:
    """Stage 1 for GQA: every layer's student attention is fitted to the teacher
    attention output on the teacher's own layer inputs (normalized MSE). No
    backprop through the network, so ~4x cheaper per token than end-to-end KD;
    it repairs most of what pooling broke before the end-to-end stage."""
    caps: dict[int, dict] = {}
    hooks = []
    for i, layer in enumerate(teacher.model.layers):
        def pre(mod, a, kw, i=i):
            caps[i] = {"kw": {k: kw[k] for k in ("hidden_states", "position_embeddings", "attention_mask", "position_ids") if k in kw}}
        def post(mod, a, kw, out, i=i):
            caps[i]["out"] = out[0]
        hooks.append(layer.self_attn.register_forward_pre_hook(pre, with_kwargs=True))
        hooks.append(layer.self_attn.register_forward_hook(post, with_kwargs=True))
    params = [p for l in student.model.layers for p in l.self_attn.parameters()]
    opt = torch.optim.AdamW(params, lr=args.attn_lr, betas=(0.9, 0.95), weight_decay=0.0)
    est = max(1, int(args.attn_tokens / (args.batch_tokens * 0.8)))
    step = tokens = 0
    t0 = time.time()
    epoch = 1000
    try:
        while tokens < args.attn_tokens:
            for ids, real, _ in make_batches(train, args.batch_tokens, pad, seed=epoch):
                lr = args.attn_lr * min(1.0, (step + 1) / 10) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / est))))
                for g in opt.param_groups:
                    g["lr"] = lr
                with torch.no_grad():
                    teacher.model(input_ids=ids)
                m = real.unsqueeze(-1)
                losses = []
                for i, layer in enumerate(student.model.layers):
                    out = layer.self_attn(**caps[i]["kw"])[0]
                    ref = caps[i]["out"]
                    var = (ref.pow(2) * m).sum() / m.sum() / ref.shape[-1]
                    losses.append((((out - ref) * m).pow(2).sum() / m.sum() / ref.shape[-1]) / var)
                loss = torch.stack(losses).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                step += 1
                tokens += int(real.sum())
                if step % 10 == 0:
                    per = " ".join(f"{x.item():.3f}" for x in losses)
                    log(f"attn step {step} tok {tokens / 1e6:.2f}M nmse {loss.item():.4f} [{per}] {tokens / (time.time() - t0):.0f} tok/s")
                    metrics.write(json.dumps({"stage": "attn", "step": step, "tokens": tokens, "nmse": [x.item() for x in losses]}) + "\n")
                    metrics.flush()
                if tokens >= args.attn_tokens:
                    break
            epoch += 1
    finally:
        for h in hooks:
            h.remove()


def head_local_fit(student, teacher, train, pad, args, metrics) -> None:
    """Fit the low-rank head A (B x) to the teacher's logits on the student's own
    final hidden states (KL over every real position). Only the head trains."""
    head = student.lm_head
    opt = torch.optim.AdamW(head.parameters(), lr=args.head_lr, betas=(0.9, 0.95), weight_decay=0.0)
    est = max(1, int(args.head_tokens / (args.batch_tokens * 0.8)))
    step = tokens = 0
    t0 = time.time()
    epoch = 2000
    same_body = (
        args.init_from is None and args.kv_heads in (0, teacher.config.num_attention_heads)
        and args.tokens == 0 and args.attn_tokens == 0
    )
    while tokens < args.head_tokens:
        for ids, real, _ in make_batches(train, args.batch_tokens, pad, seed=epoch):
            ids, real = ids.to(args.device), real.to(args.device)
            lr = args.head_lr * min(1.0, (step + 1) / 10) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / est))))
            for g in opt.param_groups:
                g["lr"] = lr
            with torch.no_grad():
                h = student.model(input_ids=ids).last_hidden_state[real]
                th = h if same_body else teacher.model(input_ids=ids).last_hidden_state[real]
                tl = F.log_softmax(teacher.lm_head(th), -1)
            sl = F.log_softmax(head(h), -1)
            loss = (tl.exp() * (tl - sl)).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            tokens += int(real.sum())
            if step % 10 == 0:
                log(f"head step {step} tok {tokens / 1e6:.2f}M kl {loss.item():.4f} {tokens / (time.time() - t0):.0f} tok/s")
                metrics.write(json.dumps({"stage": "head", "step": step, "tokens": tokens, "kl": loss.item()}) + "\n")
                metrics.flush()
            if tokens >= args.head_tokens:
                break
        epoch += 1


# --------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--base", type=Path, default=BASE)
    ap.add_argument("--kv-heads", type=int, default=0)
    ap.add_argument("--init-from", type=Path, default=None, help="start the student from this export (e.g. a GQA run)")
    ap.add_argument("--lowrank", type=int, default=0)
    ap.add_argument("--tokens", type=float, default=0, help="end-to-end KD: real (non-pad) training tokens")
    ap.add_argument("--attn-tokens", type=float, default=0, help="stage 1 (GQA): layer-local attention fit tokens")
    ap.add_argument("--attn-lr", type=float, default=1e-3)
    ap.add_argument("--head-tokens", type=float, default=0, help="low-rank head: head-only KL fit tokens")
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--batch-tokens", type=int, default=8192)
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--train-examples", type=int, default=60000)
    ap.add_argument("--val-examples", type=int, default=150)
    ap.add_argument("--nr-examples", type=int, default=60)
    ap.add_argument("--long-examples", type=int, default=10, help="packed 1536-token held-out Discord sequences")
    ap.add_argument("--pack", type=int, default=1536, help="train on packed sequences of this length (0 = off)")
    ap.add_argument("--eval-every", type=int, default=0)
    ap.add_argument("--kd-frac", type=float, default=0.25, help="share of prompt positions distilled (response positions always are)")
    ap.add_argument("--device", default="cpu", help="cpu, or mps (Apple GPU) / cuda; the export is always written from CPU")
    ap.add_argument("--extra-data", type=Path, nargs="*", default=[], help="npz files whose `train` examples are added before packing (e.g. experiments/lr_head_data.py)")
    ap.add_argument("--eval-export", type=Path, default=None, help="only evaluate an existing export dir vs the base")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(args.base / "tokenizer.json"))
    pad = tok.token_to_id("<pad>")
    RUNS.mkdir(parents=True, exist_ok=True)
    train, val, nr = build_data(tok, args.train_examples, 400, RUNS / "data.npz")
    val_all = val
    val, nr = val[: args.val_examples], nr[: args.nr_examples]
    log(f"data: {len(train)} train / {len(val)} val discord examples, {len(nr)} no_robots test")

    long_val = pack(val_all, 1536, seed=1, limit=args.long_examples)
    for extra in args.extra_data:
        more = list(np.load(extra, allow_pickle=True)["train"])
        train = train + more
        log(f"extra data: {extra} +{len(more)} examples")
    if args.pack:
        train = pack(train, args.pack, seed=0)
        log(f"packed: {len(train)} train sequences of {args.pack} tokens")
    teacher, _ = load(args.base, 0, 0)
    teacher.eval().requires_grad_(False).to(args.device)

    def full_eval(student):
        return {
            "discord": evaluate(student, teacher, val, tok, pad),
            "no_robots": evaluate(student, teacher, nr, tok, pad),
            "packed1536": evaluate(student, teacher, long_val, tok, pad),
        }

    if args.eval_export:
        res = full_eval(load_export(args.eval_export).to(args.device))
        log(json.dumps(res))
        (RUNS / args.name).mkdir(parents=True, exist_ok=True)  # never write next to the model (it may be the live tree)
        (RUNS / args.name / "eval.json").write_text(json.dumps(res, indent=1))
        return

    run = RUNS / args.name
    run.mkdir(parents=True, exist_ok=True)
    metrics = open(run / "metrics.jsonl", "a")
    student, config = load(args.init_from or args.base, args.kv_heads)
    student.to(args.device)
    res0 = full_eval(student.eval())
    log(f"step 0: {json.dumps(res0)}")
    metrics.write(json.dumps({"step": 0, "tokens": 0, "eval": res0}) + "\n")
    metrics.flush()

    if args.attn_tokens:
        student.train()
        attn_local_distill(student, teacher, train, pad, args, metrics)
        student.eval()
        r = full_eval(student)
        log(f"after attn stage: {json.dumps(r)}")
        metrics.write(json.dumps({"stage": "attn_done", "eval": r}) + "\n")
        metrics.flush()
    if args.tokens:
        student.train()
        params = [p for p in student.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
        est_steps = max(1, int(args.tokens / (args.batch_tokens * 0.8)))
        step = tokens = 0
        t0 = time.time()
        epoch = 0
        done = False
        while not done:
            gen = torch.Generator().manual_seed(epoch)
            for ids, real, resp in make_batches(train, args.batch_tokens, pad, seed=epoch):
                sel = real & (torch.rand(real.shape, generator=gen) < args.kd_frac)
                if not args.pack:
                    sel |= resp
                lr = args.lr * min(1.0, (step + 1) / args.warmup) * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(1.0, step / est_steps))))
                for g in opt.param_groups:
                    g["lr"] = lr
                with torch.no_grad():
                    tl = F.log_softmax(logits_of(teacher, ids, sel), -1)
                sl = F.log_softmax(logits_of(student, ids, sel), -1)
                loss = (tl.exp() * (tl - sl)).sum(-1).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                step += 1
                tokens += int(real.sum())
                if step % 10 == 0:
                    el = time.time() - t0
                    log(f"step {step} tok {tokens / 1e6:.2f}M kl {loss.item():.4f} lr {lr:.2e} {tokens / el:.0f} tok/s")
                    metrics.write(json.dumps({"step": step, "tokens": tokens, "kl": loss.item(), "lr": lr}) + "\n")
                    metrics.flush()
                if args.eval_every and step % args.eval_every == 0:
                    student.eval()
                    r = full_eval(student)
                    log(f"eval step {step}: {json.dumps(r)}")
                    metrics.write(json.dumps({"step": step, "tokens": tokens, "eval": r}) + "\n")
                    metrics.flush()
                    student.train()
                if tokens >= args.tokens:
                    done = True
                    break
            epoch += 1
        student.eval()
        r = full_eval(student)
        log(f"after kd stage: {json.dumps(r)}")
        metrics.write(json.dumps({"stage": "kd_done", "eval": r}) + "\n")
        metrics.flush()
    if args.lowrank:
        untie_lowrank(student, config, args.lowrank)
        student.to(args.device)
        if args.head_tokens:
            head_local_fit(student, teacher, train, pad, args, metrics)
        student.eval()

    out = run / "export"
    export(student.cpu(), config, out)
    res = full_eval(load_export(out).to(args.device))
    log(f"export eval: {json.dumps(res)}")
    (out / "eval.json").write_text(json.dumps({"step0": res0, "export": res, "args": vars(args) | {"base": str(args.base)}}, indent=1, default=str))


if __name__ == "__main__":
    main()
