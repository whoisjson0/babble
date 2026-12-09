"""Export a trained draft model for the native drafter (`babble/specdraft.py`).

    python experiments/spec_draft/export.py artifacts/spec-draft/run1/ckpt.pt artifacts/spec-draft/draft-v1

Writes ``draft.safetensors`` (int8 weights, one fp32 scale per output row;
the gate/up projection with its rows interleaved g0,u0,g1,u1,... so the native
kernel computes each SwiGLU pair together) and ``draft.json``. The head is the
tied embedding's rows at ``head_ids`` (the native side slices it from the
int8 embedding, so input and output share one quantization).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file


def q8(w: torch.Tensor):
    w = w.float()
    s = w.abs().amax(dim=1).clamp(min=1e-12) / 127.0
    q = torch.round(w / s[:, None]).clamp(-127, 127).to(torch.int8)
    return q.contiguous(), s.contiguous()


def export_state(sd: dict, cfg: dict, out: Path | str, *, ctx: int, keep: int, step: int = 0, tokens: int = 0) -> dict:
    """Write draft.safetensors + draft.json for a `train.Draft` state dict."""
    t = {}
    t["emb"], t["emb.scale"] = q8(sd["emb.weight"])
    t["head_ids"] = sd["head_ids"].to(torch.int32).contiguous()
    F = cfg["ffn"]
    for l in range(cfg["layers"]):
        p = f"blocks.{l}."
        t[f"l{l}.qkv"], t[f"l{l}.qkv.scale"] = q8(sd[p + "qkv.weight"])
        t[f"l{l}.o"], t[f"l{l}.o.scale"] = q8(sd[p + "o.weight"])
        gu = sd[p + "gu.weight"]
        inter = torch.stack([gu[:F], gu[F:]], dim=1).reshape(2 * F, -1)
        t[f"l{l}.gu"], t[f"l{l}.gu.scale"] = q8(inter)
        t[f"l{l}.down"], t[f"l{l}.down.scale"] = q8(sd[p + "down.weight"])
        t[f"l{l}.n1"] = sd[p + "n1.weight"].float().contiguous()
        t[f"l{l}.n2"] = sd[p + "n2.weight"].float().contiguous()
    t["norm"] = sd["norm.weight"].float().contiguous()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    save_file(t, str(out / "draft.safetensors"))
    meta = dict(
        d=cfg["d"], layers=cfg["layers"], heads=cfg["heads"], ffn=F, vocab=cfg["vocab"], head_vocab=int(t["head_ids"].numel()),
        ctx=int(ctx), keep=int(keep), eps=cfg["eps"], rope_theta=cfg["rope_theta"], step=int(step), tokens=int(tokens),
    )
    (out / "draft.json").write_text(json.dumps(meta, indent=1) + "\n")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("out")
    ap.add_argument("--ctx", type=int, default=0, help="KV window (default: training seq length)")
    ap.add_argument("--keep", type=int, default=0, help="tokens kept when the window slides (default ctx/2)")
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    run = Path(args.ckpt).parent
    seq = json.loads((run / "cfg.json").read_text())["args"]["seq"] if (run / "cfg.json").exists() else 256
    ctx = args.ctx or seq
    keep = args.keep or ctx // 2
    meta = export_state(ck["model"], ck["cfg"], args.out, ctx=ctx, keep=keep, step=ck.get("step", 0), tokens=ck.get("tokens", 0))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
