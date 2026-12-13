"""booper-unhinged runtime (babble/unhinged_backend.py) on a tiny random Qwen2.

The export mirrors `unhinged/train.py`'s (config.json, model.safetensors,
tokenizer.json, keep_ids.npy, booper_unhinged.json) with a byte-level
tokenizer and 2 layers, so nothing here needs the real 1 GB model. The native
engine is checked against transformers running the *same* int8-rounded weights
(so any difference is the engine's arithmetic, not quantization): qkv bias,
GQA, Qwen's rope theta and eps, the permuted embedding and the keep_ids head.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

pytest.importorskip("transformers")
pytest.importorskip("safetensors")
pytest.importorskip("tokenizers")

from babble import unhinged_backend as ub  # noqa: E402
from babble.unhinged_backend import (  # noqa: E402
    UnhingedUnavailable,
    clean_text,
    convert_export,
    engine_permutation,
    finish_reply,
    load_unhinged_generator,
    quantize_rows,
    read_export,
    render_prompt,
)
from test_nativeserve import NATIVE_OK, WHY, needs_native  # noqa: E402

EOT = 256
VOCAB = 272  # 256 bytes + <|endoftext|>, padded to a multiple of 16
SMALL = dict(max_ctx=256, max_new_tokens=16)


class _Log:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def event(self, name: str, **fields) -> dict:
        self.events.append((name, fields))
        return fields

    def names(self) -> list[str]:
        return [n for n, _ in self.events]


def _byte_tokenizer(path: Path) -> dict[str, int]:
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    alphabet = sorted(pre_tokenizers.ByteLevel.alphabet())
    vocab = {ch: i for i, ch in enumerate(alphabet)}
    tk = Tokenizer(models.BPE(vocab=vocab, merges=[]))
    tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    tk.decoder = decoders.ByteLevel()
    tk.add_special_tokens(["<|endoftext|>"])
    tk.save(str(path))
    assert tk.token_to_id("<|endoftext|>") == EOT
    return vocab


def _write_export(out: Path, *, seed: int = 0) -> Path:
    from transformers import Qwen2Config, Qwen2ForCausalLM

    out.mkdir(parents=True, exist_ok=True)
    _byte_tokenizer(out / "tokenizer.json")
    tk = __import__("tokenizers").Tokenizer.from_file(str(out / "tokenizer.json"))
    # keep: printable ASCII + newline + eot, padded to a multiple of 16 with a few other bytes;
    # the rest (e.g. most UTF-8 continuation bytes) are embedding-only.
    keep = set()
    for i in range(256):
        s = tk.decode([i])
        if len(s) == 1 and (32 <= ord(s) < 127 or s == "\n"):
            keep.add(i)
    keep.add(EOT)
    extra = [i for i in range(256) if i not in keep]
    keep |= set(extra[: (-len(keep)) % 16])
    keep_ids = np.array(sorted(keep), dtype=np.int64)
    assert len(keep_ids) % 16 == 0 and len(keep_ids) < 256
    torch.manual_seed(seed)
    cfg = Qwen2Config(
        vocab_size=VOCAB, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=512, rms_norm_eps=1e-6, tie_word_embeddings=True,
        rope_parameters={"rope_type": "default", "rope_theta": 1000000.0}, bos_token_id=EOT, eos_token_id=EOT,
    )
    model = Qwen2ForCausalLM(cfg)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.copy_(1.0 + 0.1 * torch.randn_like(p))
            elif name.endswith("bias"):
                p.copy_(0.5 * torch.randn_like(p))
            else:
                p.copy_(torch.randn_like(p) / p.shape[-1] ** 0.5 * (3.0 if "embed" in name else 1.0))
    model.save_pretrained(str(out), safe_serialization=True)
    np.save(out / "keep_ids.npy", keep_ids)
    (out / "booper_unhinged.json").write_text(json.dumps({
        "format": "unhinged_v1", "keep_ids": "keep_ids.npy", "n_keep": len(keep_ids), "eot_id": EOT,
        "prompt_format": "user: ...\\nassistant:",
    }))
    assert (out / "model.safetensors").exists()
    return out


@pytest.fixture(scope="module")
def export(tmp_path_factory) -> Path:
    return _write_export(tmp_path_factory.mktemp("unhinged-export"))


def _fake_quant_reference(export: Path, **kw):
    """transformers on the export with every matrix replaced by its int8 rounding."""
    ref = ub.TorchUnhingedGenerator(export, **kw)
    with torch.no_grad():
        for name, mod in ref.model.named_modules():
            if isinstance(mod, torch.nn.Linear) and "lm_head" not in name:
                q, s = quantize_rows(mod.weight)
                mod.weight.copy_(q.float() * s[:, None])
        emb = ref.model.get_input_embeddings().weight
        q, s = quantize_rows(emb)
        emb.copy_(q.float() * s[:, None])
        ref.head_w = emb.detach()[torch.as_tensor(ref.keep_ids)].contiguous()
    return ref


def _native(export: Path, tmp_path: Path, **kw):
    if not NATIVE_OK:
        pytest.skip(WHY)
    kw = {**SMALL, "threads": 3, "kv": "fp32", **kw}
    return ub.NativeUnhingedGenerator(export, out_dir=tmp_path, **kw)


HIST = [("user", "hey   booper\n what's up"), ("assistant", "not much"), ("user", "café time? [image: a plate of ramen]")]


# ------------------------------------------------------------------ pure python


def test_prompt_rendering_and_reply_cleanup() -> None:
    assert render_prompt([("user", "yo")]) == "user: yo\nassistant:"
    assert render_prompt(HIST[:2]) == "user: hey booper what's up\nassistant: not much\nassistant:"
    assert clean_text("a​b &amp;\n\t c") == "ab & c"
    assert finish_reply(" lol ok\nuser: next") == "lol ok"
    assert finish_reply(" first line\nsecond") == "first line"
    assert finish_reply("   ") == ""


def test_engine_permutation_puts_keep_ids_first() -> None:
    keep = np.array([3, 5, 9, 10], dtype=np.int64)
    perm = engine_permutation(keep, 12)
    assert perm[:4].tolist() == [3, 5, 9, 10]
    assert sorted(perm.tolist()) == list(range(12))


def test_read_export_rejects_bad_dirs(tmp_path: Path, export: Path) -> None:
    with pytest.raises(UnhingedUnavailable, match="missing"):
        read_export(tmp_path)
    with pytest.raises(UnhingedUnavailable):
        load_unhinged_generator(tmp_path)
    bad = tmp_path / "bad"
    bad.mkdir()
    for f in export.iterdir():
        (bad / f.name).symlink_to(f)
    (bad / "booper_unhinged.json").unlink()
    (bad / "booper_unhinged.json").write_text(json.dumps({"format": "something_else", "eot_id": EOT}))
    with pytest.raises(UnhingedUnavailable, match="format"):
        read_export(bad)
    with pytest.raises(UnhingedUnavailable, match="unknown unhinged runtime"):
        load_unhinged_generator(export, runtime="gpu")


def test_converter_caches_by_fingerprint(export: Path, tmp_path: Path) -> None:
    log = _Log()
    p = convert_export(export, tmp_path, log=log)
    assert p == tmp_path / ub.NATIVE_FILE and log.names() == ["unhinged.converted"]
    mtime = p.stat().st_mtime_ns
    assert convert_export(export, tmp_path, log=log) == p
    assert p.stat().st_mtime_ns == mtime and len(log.events) == 1  # cached
    # a changed export (new mtime) is reconverted
    st = (export / "model.safetensors").stat()
    os.utime(export / "model.safetensors", ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    convert_export(export, tmp_path, log=log)
    assert len(log.events) == 2
    from safetensors.torch import load_file

    t = load_file(str(p))
    keep = np.load(export / "keep_ids.npy")
    assert t["perm"][: len(keep)].tolist() == keep.tolist()
    assert t["embed.weight"].dtype == torch.int8 and t["embed.weight"].shape == (VOCAB, 64)
    assert t["layers.0.qkv_bias"].shape == (64 + 2 * 32,)


def test_transformers_generator_contract(export: Path) -> None:
    gen = load_unhinged_generator(export, runtime="transformers", seed=1, **SMALL)
    assert gen.runtime == "transformers"
    out = gen.reply(HIST)
    assert isinstance(out, str) and "\n" not in out and out == out.strip()
    assert gen.reply([]) == ""


def test_falls_back_to_transformers_when_native_fails(export: Path, monkeypatch) -> None:
    from babble._native import NativeUnavailable

    def boom(*a, **k):
        raise NativeUnavailable("no compiler")

    monkeypatch.setattr(ub, "NativeUnhingedGenerator", boom)
    log = _Log()
    gen = load_unhinged_generator(export, log, **SMALL)
    assert gen.runtime == "transformers"
    assert "unhinged.native_fallback" in log.names()
    assert "no compiler" in dict(log.events)["unhinged.native_fallback"]["reason"]
    with pytest.raises(UnhingedUnavailable, match="no compiler"):
        load_unhinged_generator(export, log, runtime="native", **SMALL)


def test_reply_swallows_runtime_errors(export: Path, monkeypatch) -> None:
    log = _Log()
    gen = load_unhinged_generator(export, log, runtime="transformers", **SMALL)

    def broken(ids):
        raise RuntimeError("kaboom")

    monkeypatch.setattr(gen, "_generate", broken)
    assert gen.reply(HIST) == ""
    assert "unhinged.error" in log.names()


def test_prompt_budget_drops_oldest_turns(export: Path) -> None:
    gen = ub.TorchUnhingedGenerator(export, max_ctx=64, max_new_tokens=16)
    hist = [("user", "x" * 20), ("assistant", "y" * 20), ("user", "z" * 10)]
    ids = gen.prompt_ids(hist)
    assert len(ids) <= 64 - 16 - 1
    assert gen.tok.decode(ids).endswith("z" * 10 + "\nassistant:")
    assert gen.tok.decode(ids).startswith("user: ") or gen.tok.decode(ids).startswith("assistant: ")
    assert len(gen.prompt_ids([("user", "w" * 500)])) == 64 - 16 - 1


# ------------------------------------------------------------------ native engine


@needs_native
def test_native_matches_int8_rounded_transformers(export: Path, tmp_path: Path) -> None:
    nat = _native(export, tmp_path)
    ref = _fake_quant_reference(export, **SMALL)
    ids = nat.prompt_ids(HIST * 3)  # includes UTF-8 bytes outside keep_ids (embedding-only rows)
    assert any(nat.head_of[i] < 0 for i in ids)
    want = ref.head_logits(ids)
    assert want.shape == (len(ids), len(nat.keep_ids))
    got = nat.head_logits(ids)
    assert np.allclose(got, want, atol=2e-3, rtol=1e-3), float(np.abs(got - want).max())
    inc = nat.head_logits(ids, incremental=True)
    assert np.allclose(inc, want, atol=2e-3, rtol=1e-3), float(np.abs(inc - want).max())
    nat.close()


@needs_native
def test_native_greedy_equals_reference_greedy(export: Path, tmp_path: Path) -> None:
    nat = _native(export, tmp_path, greedy=True)
    ref = _fake_quant_reference(export, greedy=True, **SMALL)
    for hist in (HIST, HIST[:1], [("user", "[image: a plate of ramen]")]):
        ids = nat.prompt_ids(hist)
        a, _ = nat._generate(ids)
        b, _ = ref._generate(ids)
        assert a == b
        assert nat._finish(a) == ref._finish(b)
    nat.close()


@needs_native
def test_native_prefix_reuse_and_q16(export: Path, tmp_path: Path) -> None:
    nat = _native(export, tmp_path, greedy=True, kv="q16")
    nat.sampling.max_new_tokens = 8
    hist = HIST * 2
    first = nat.reply(hist)
    assert nat.last_stats["reused_tokens"] == 0
    longer = hist + [("assistant", first or "ok"), ("user", "and then?")]
    again = nat.reply(longer)
    assert nat.last_stats["reused_tokens"] >= 16
    nat._snap = None
    assert nat.reply(longer) == again  # same greedy text without the reused prefix
    assert nat.last_stats["reused_tokens"] == 0
    nat.close()


@needs_native
def test_native_stops_and_sampling_seed(export: Path, tmp_path: Path) -> None:
    a = _native(export, tmp_path, seed=7, temperature=1.5, top_p=0.95)
    b = _native(export, tmp_path, seed=7, temperature=1.5, top_p=0.95)
    for _ in range(3):
        ra, rb = a.reply(HIST), b.reply(HIST)
        assert ra == rb and "\n" not in ra
    # every head token a stop: exactly one token per reply
    stops = np.arange(a.n_head, dtype=np.int32)
    assert a.lib.eng_set_stop_tokens(a._h, stops.ctypes.data, len(stops)) == 0
    out, _ = a._generate(a.prompt_ids(HIST))
    assert len(out) == 1
    bad = np.array([a.n_head], dtype=np.int32)
    assert a.lib.eng_set_stop_tokens(a._h, bad.ctypes.data, 1) == -1
    # newline tokens are stops by default
    nl = a.tok.encode("\n")[0]
    assert int(a.head_of[nl]) in set(a.stop_heads)
    a.close()
    b.close()


@needs_native
def test_load_prefers_native(export: Path, tmp_path: Path) -> None:
    log = _Log()
    gen = load_unhinged_generator(export, log, out_dir=tmp_path, threads=2, **SMALL)
    assert gen.runtime == "native"
    assert dict(log.events)["unhinged.loaded"]["runtime"] == "native"
    assert isinstance(gen.reply(HIST), str)
    gen.close()
