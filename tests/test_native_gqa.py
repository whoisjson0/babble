"""Grouped-query attention and the low-rank head in the native engine.

Same tiny int8 Mixtral as tests/test_nativeserve.py, written with fewer KV
heads than query heads (transformers' Mixtral implements GQA, so it is the
reference), and with a low-rank head sidecar (`babble_lowrank_head`, see
experiments/gqa_uptrain.py) checked against a torch evaluation of A (B x).
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")

from babble.hfserve import _load_int8  # noqa: E402
from babble.nativeserve import NativeEngine, NativeUnavailable  # noqa: E402
from test_nativeserve import (  # noqa: E402
    EOS,
    GREEDY,
    NATIVE_OK,
    VOCAB,
    WHY,
    _hf_logits,
    _ids,
    _quantize,
    _write_snapshot,
    needs_native,
)


@pytest.fixture(scope="module", params=[2, 1])
def gqa_snapshot(tmp_path_factory, request) -> Path:
    return _write_snapshot(
        tmp_path_factory.mktemp(f"tiny-gqa{request.param}"), kv_heads=request.param, max_pos=1024, seed=7
    )


@needs_native
def test_gqa_prefill_decode_and_prefix_match_transformers(gqa_snapshot) -> None:
    hf = _load_int8(gqa_snapshot)[0]
    ids = _ids(700, 2)  # several prefill row tiles and decode split-K chunks
    ref = _hf_logits(hf, ids)
    eng = NativeEngine(gqa_snapshot, threads=3, kv="fp32")
    try:
        assert torch.allclose(eng.full_logits(ids), ref, atol=1e-4, rtol=1e-4)
        for prefill in (1, 257, 600):
            got = eng.decode_logits(ids, prefill=prefill)
            assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4), (prefill, float((got - ref).abs().max()))
        head, kv = eng.forward(ids[:513], export=True)
        assert kv.numel() * kv.element_size() == eng.kv_bytes(513)
        tail, _ = eng.forward(ids, start=513, kv_in=kv, kv_in_len=513)
        assert torch.allclose(torch.cat([head, tail]), ref, atol=1e-4, rtol=1e-4)
        kw = dict(max_new=16, sampling=GREEDY, eos_id=EOS, seed=0, greedy=True, stop_at_eos=False)
        one = eng.generate(ids[:650], n=1, **kw).tokens[0]
        assert all(t == one for t in eng.generate(ids[:650], n=4, **kw).tokens)
        kw["max_new"] = 4  # more streams than one decode unit holds
        assert all(t == one[:4] for t in eng.generate(ids[:650], n=30, **kw).tokens)
    finally:
        eng.close()
    eng = NativeEngine(gqa_snapshot, threads=3, kv="q16")
    try:
        full = eng.full_logits(ids)
        assert float((full.argmax(-1) == ref.argmax(-1)).float().mean()) >= 0.995
        assert float((eng.decode_logits(ids, prefill=600) - full).abs().max()) <= 2e-3
    finally:
        eng.close()


def test_gqa_kv_snapshot_is_smaller(gqa_snapshot, tmp_path) -> None:
    if not NATIVE_OK:
        pytest.skip(WHY)
    cfg = json.loads((gqa_snapshot / "config.json").read_text())
    eng = NativeEngine(gqa_snapshot, threads=1, kv="fp32")
    try:
        # 2 layers x n_kv heads x (K + V) x 16 head dims x 4 bytes per position
        assert eng.kv_bytes(32) == 2 * cfg["num_key_value_heads"] * 2 * 16 * 4 * 32
    finally:
        eng.close()


RANK = 32


@pytest.fixture(scope="module")
def lowrank_snapshot(tmp_path_factory) -> tuple[Path, torch.Tensor, torch.Tensor]:
    """A GQA snapshot plus a rank-32 head sidecar; the dense table is int8(A B)."""
    from safetensors.torch import load_file, save_file

    out = _write_snapshot(tmp_path_factory.mktemp("tiny-lowrank"), kv_heads=2, seed=21)
    g = torch.Generator().manual_seed(3)
    a = torch.randn(VOCAB, RANK, generator=g) * 0.3
    b = torch.randn(RANK, 64, generator=g) * 0.3
    qa, sa = _quantize(a)
    qb, sb = _quantize(b)
    save_file({"lowrank_a": qa, "lowrank_a.scale": sa, "lowrank_b": qb, "lowrank_b.scale": sb}, str(out / "lr.safetensors"))
    ad, bd = qa.float() * sa.float(), qb.float() * sb.float()
    packed = load_file(str(out / "model-int8.safetensors"))
    for name in ("model.embed_tokens.weight", "lm_head.weight"):
        packed[name], packed[name + ".scale"] = _quantize(ad @ bd)
    save_file(packed, str(out / "model-int8.safetensors"))
    cfg = json.loads((out / "config.json").read_text())
    cfg["babble_lowrank_head"] = {"rank": RANK, "file": "lr.safetensors"}
    (out / "config.json").write_text(json.dumps(cfg))
    return out, ad, bd


@needs_native
def test_lowrank_head_matches_torch(lowrank_snapshot) -> None:
    snap, ad, bd = lowrank_snapshot
    hf = _load_int8(snap)[0]
    ids = _ids(90, 4)
    with torch.inference_mode():
        h = hf.model(torch.tensor([ids])).last_hidden_state[0].float()
    ref = (h @ bd.t()) @ ad.t()
    eng = NativeEngine(snap, threads=3, kv="fp32")
    try:
        assert torch.allclose(eng.full_logits(ids), ref, atol=1e-4, rtol=1e-4)
        for prefill in (1, 40):
            got = eng.decode_logits(ids, prefill=prefill)
            assert torch.allclose(got, ref, atol=1e-4, rtol=1e-4), prefill
        kw = dict(max_new=8, sampling=GREEDY, eos_id=EOS, seed=0, greedy=True, stop_at_eos=False)
        one = eng.generate(ids, n=1, **kw).tokens[0]
        assert all(t == one for t in eng.generate(ids, n=3, **kw).tokens)
    finally:
        eng.close()


def test_lowrank_head_refuses_head2_and_bad_rank(lowrank_snapshot, tmp_path) -> None:
    if not NATIVE_OK:
        pytest.skip(WHY)
    snap = lowrank_snapshot[0]
    with pytest.raises(NativeUnavailable, match="exclusive"):
        NativeEngine(snap, threads=1, head2="256")
    odd = tmp_path / "odd"
    odd.mkdir()
    for f in snap.iterdir():
        (odd / f.name).symlink_to(f)
    (odd / "config.json").unlink()
    cfg = json.loads((snap / "config.json").read_text())
    cfg["babble_lowrank_head"] = {"rank": 20, "file": "lr.safetensors"}
    (odd / "config.json").write_text(json.dumps(cfg))
    with pytest.raises(NativeUnavailable, match="babble_lowrank_head"):
        NativeEngine(odd, threads=1)
