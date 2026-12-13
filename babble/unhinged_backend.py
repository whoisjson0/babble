"""Generator for booper-unhinged (Qwen2.5-0.5B fine-tune, export format `unhinged_v1`).

This module is the one seam between the bot (`babble/unhinged_mode.py`, which
decides *when* unhinged mode answers) and the runtime that produces the text
(native C++ engine, falling back to transformers).

Contract (keep stable -- the bot and its tests code against it):

    gen = load_unhinged_generator(model_dir, log=None)
    reply: str = gen.reply(history)

- `model_dir` is an export directory as written by `unhinged/train.py`
  (config.json, model.safetensors, tokenizer.json, keep_ids.npy,
  booper_unhinged.json with "format": "unhinged_v1").
- `history` is a list of (role, text) with role in {"user", "assistant"},
  oldest first, ending with a "user" turn. The prompt is those turns rendered
  as `user: …` / `assistant: …` lines joined by "\\n", followed by
  "\\nassistant:"; generation stops at the next "\\nuser:" line, a bare
  newline-terminated turn, or `<|endoftext|>`.
- Output logits are restricted to `keep_ids` (the only rows the fine-tune
  trained).
- `reply` returns the stripped reply text (possibly empty) and never raises
  for content reasons; load errors raise `UnhingedUnavailable`.

Runtimes
--------
``native`` (default): the int8 C++ engine in ``babble/_native/engine.cpp``.
The export is converted once (`convert_export`, also ``unhinged/convert_native.py``)
into ``native-int8.safetensors``: every matrix int8 with a per-output-row fp32
scale, the q/k/v biases and norms fp32, and the tied embedding stored in
*engine id order* -- the ``keep_ids`` rows first, then every other row. The
engine's head is the first ``len(keep_ids)`` rows of that table, so engine id
``i < n_keep`` is both head row ``i`` and token ``keep_ids[i]``: a sampled id
feeds straight back as the next input, prompt tokens outside ``keep_ids`` are
embedding-only rows, and the head streams ~3x fewer bytes than the full vocab.
The converted file is cached next to the export (or under
``~/.cache/babble/unhinged/`` when the export dir is read-only) and keyed by a
fingerprint of the export, so a new export is reconverted automatically.

``transformers`` (fallback, logged as ``unhinged.native_fallback``): the
export in fp32 on CPU, same prompt, same restricted head, same sampler order
(repetition penalty -> temperature -> top-k -> top-p -> draw).

Sampling defaults (constructor kwargs): temperature 0.8, top_p 0.9,
repetition_penalty 1.1, max_new_tokens 96, top_k 0 (off).
"""

from __future__ import annotations

import ctypes
import hashlib
import html
import json
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Sequence

import numpy as np

FORMAT = "unhinged_v1"
NATIVE_FORMAT = "unhinged_native_v1"
NATIVE_FILE = "native-int8.safetensors"
CONVERTER_VERSION = 1
USER_PREFIX = "user: "
ASSISTANT_PREFIX = "assistant: "
RUNTIMES = ("auto", "native", "transformers")
KV_TYPES = {"fp32": 0, "fp16": 1, "q16": 2}


class UnhingedUnavailable(RuntimeError):
    """The unhinged model can't be loaded or run here."""


class UnhingedGenerator(Protocol):
    def reply(self, history: Sequence[tuple[str, str]]) -> str: ...


# ----------------------------------------------------------------- helpers


def _event(log, name: str, **fields: Any) -> None:
    if log is None:
        return
    try:
        log.event(name, **fields)
    except Exception:  # logging must never break serving
        pass


_ZERO_WIDTH_RE = re.compile("[​‌‍⁠﻿]")
_WS_RE = re.compile(r"\s+")


def clean_text(text: str | None) -> str:
    """As the training data was cleaned (unhinged/build_data.clean_text): HTML
    entities decoded, zero-width chars removed, all whitespace runs -> one space."""
    if not text:
        return ""
    text = html.unescape(html.unescape(text)) if "&" in text else text
    text = _ZERO_WIDTH_RE.sub("", text)
    return _WS_RE.sub(" ", text).strip()


def render_lines(history: Sequence[tuple[str, str]]) -> list[str]:
    return [(ASSISTANT_PREFIX if role == "assistant" else USER_PREFIX) + clean_text(text) for role, text in history]


def render_prompt(history: Sequence[tuple[str, str]]) -> str:
    """`user: …` / `assistant: …` lines joined by newlines, then "\\nassistant:"."""
    return "\n".join(render_lines(history)) + "\nassistant:"


def finish_reply(text: str) -> str:
    """Generated text -> the reply: cut at the next user line or newline, stripped."""
    text = text.split("\nuser:", 1)[0]
    text = text.split("\n", 1)[0]
    return text.strip()


@dataclass
class Sampling:
    temperature: float = 0.8
    top_p: float = 0.9
    top_k: int = 0
    repetition_penalty: float = 1.1
    max_new_tokens: int = 96
    greedy: bool = False

    def __post_init__(self) -> None:
        if not self.greedy and self.temperature <= 0:
            raise ValueError(f"temperature must be > 0, got {self.temperature}")
        if not 0 < self.top_p <= 1:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be >= 1")


@dataclass
class ExportInfo:
    model_dir: Path
    config: dict
    meta: dict
    keep_ids: np.ndarray  # int64, ascending
    eot_id: int


def read_export(model_dir: str | Path) -> ExportInfo:
    """Validate an `unhinged_v1` export; `UnhingedUnavailable` if it is not one."""
    d = Path(model_dir).expanduser()
    need = ("config.json", "model.safetensors", "tokenizer.json", "keep_ids.npy", "booper_unhinged.json")
    missing = [n for n in need if not (d / n).is_file()]
    if missing:
        raise UnhingedUnavailable(f"{d} is not an unhinged export (missing {', '.join(missing)})")
    try:
        meta = json.loads((d / "booper_unhinged.json").read_text())
        config = json.loads((d / "config.json").read_text())
        keep = np.load(d / meta.get("keep_ids", "keep_ids.npy")).astype(np.int64).reshape(-1)
    except (OSError, ValueError) as exc:
        raise UnhingedUnavailable(f"unreadable unhinged export {d}: {exc}") from exc
    if meta.get("format") != FORMAT:
        raise UnhingedUnavailable(f"{d}: format {meta.get('format')!r}, expected {FORMAT!r}")
    if config.get("model_type") != "qwen2":
        raise UnhingedUnavailable(f"{d}: model_type {config.get('model_type')!r}, expected 'qwen2'")
    vocab = int(config["vocab_size"])
    if not len(keep) or (np.diff(keep) <= 0).any() or keep[0] < 0 or keep[-1] >= vocab:
        raise UnhingedUnavailable(f"{d}: keep_ids must be ascending unique ids < {vocab}")
    eot = int(meta.get("eot_id", config.get("eos_token_id", -1)))
    if eot not in set(keep.tolist()):
        raise UnhingedUnavailable(f"{d}: eot id {eot} is not in keep_ids")
    return ExportInfo(d, config, meta, keep, eot)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def export_fingerprint(info: ExportInfo) -> dict:
    st = (info.model_dir / "model.safetensors").stat()
    return {
        "converter": CONVERTER_VERSION,
        "model_size": st.st_size,
        "model_mtime_ns": st.st_mtime_ns,
        "keep_sha256": _sha256(info.model_dir / "keep_ids.npy"),
        "config_sha256": _sha256(info.model_dir / "config.json"),
    }


def engine_permutation(keep_ids: np.ndarray, vocab: int) -> np.ndarray:
    """Engine id -> token id: keep_ids first (the head), then every other id ascending."""
    rest = np.setdiff1d(np.arange(vocab, dtype=np.int64), keep_ids, assume_unique=True)
    return np.concatenate([keep_ids.astype(np.int64), rest])


def quantize_rows(w) -> tuple[Any, Any]:
    """Symmetric int8 per output row: q in [-127, 127], fp32 scale = max|row| / 127."""
    import torch

    w = w.to(torch.float32)
    scale = (w.abs().amax(dim=1) / 127.0).clamp_min(1e-12)
    q = torch.round(w / scale[:, None]).clamp_(-127, 127).to(torch.int8)
    return q.contiguous(), scale.contiguous()


def native_path(model_dir: str | Path, out_dir: str | Path | None = None) -> Path:
    """Where the converted file lives: `out_dir`, else next to the export if
    writable, else ~/.cache/babble/unhinged/<hash of the export path>/."""
    if out_dir is not None:
        return Path(out_dir).expanduser() / NATIVE_FILE
    d = Path(model_dir).expanduser().resolve()
    if os.access(d, os.W_OK):
        return d / NATIVE_FILE
    base = os.environ.get("XDG_CACHE_HOME", "").strip() or str(Path.home() / ".cache")
    key = hashlib.sha256(str(d).encode()).hexdigest()[:16]
    return Path(base) / "babble" / "unhinged" / key / NATIVE_FILE


def _read_native_meta(path: Path) -> dict | None:
    try:
        from safetensors import safe_open

        with safe_open(str(path), framework="pt") as f:
            md = f.metadata() or {}
        return json.loads(md.get("babble", "{}"))
    except Exception:
        return None


def convert_export(
    model_dir: str | Path, out_dir: str | Path | None = None, *, force: bool = False, log=None
) -> Path:
    """Export -> `native-int8.safetensors` (cached; reconverted when the export changes)."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    info = read_export(model_dir)
    out = native_path(info.model_dir, out_dir)
    fp = export_fingerprint(info)
    if not force and out.exists():
        meta = _read_native_meta(out)
        if meta and meta.get("format") == NATIVE_FORMAT and meta.get("fingerprint") == fp:
            return out
    c = info.config
    H, NL, V = int(c["hidden_size"]), int(c["num_hidden_layers"]), int(c["vocab_size"])
    n_head = len(info.keep_ids)
    if n_head % 16 or V % 16:
        raise UnhingedUnavailable(f"native engine needs n_keep ({n_head}) and vocab ({V}) multiples of 16")
    if not c.get("tie_word_embeddings", True):
        raise UnhingedUnavailable("untied lm_head is not supported by the native converter")
    started = time.perf_counter()
    perm = engine_permutation(info.keep_ids, V)
    tensors: dict[str, torch.Tensor] = {}
    with safe_open(str(info.model_dir / "model.safetensors"), framework="pt") as f:
        names = set(f.keys())

        def get(name: str) -> torch.Tensor:
            if name not in names:
                raise UnhingedUnavailable(f"export is missing tensor {name}")
            return f.get_tensor(name).to(torch.float32)

        emb = get("model.embed_tokens.weight")
        if emb.shape[0] != V or emb.shape[1] != H:
            raise UnhingedUnavailable(f"embed_tokens {tuple(emb.shape)} != ({V}, {H})")
        q, s = quantize_rows(emb[torch.as_tensor(perm)])
        tensors["embed.weight"], tensors["embed.scale"] = q, s
        del emb
        tensors["norm"] = get("model.norm.weight").contiguous()
        for layer in range(NL):
            p = f"model.layers.{layer}"
            for short, name in (("q", "self_attn.q_proj"), ("k", "self_attn.k_proj"), ("v", "self_attn.v_proj"),
                                ("o", "self_attn.o_proj"), ("gate", "mlp.gate_proj"), ("up", "mlp.up_proj"),
                                ("down", "mlp.down_proj")):
                q, s = quantize_rows(get(f"{p}.{name}.weight"))
                tensors[f"layers.{layer}.{short}.weight"], tensors[f"layers.{layer}.{short}.scale"] = q, s
            bias = []
            for n in ("q", "k", "v"):
                key = f"{p}.self_attn.{n}_proj.bias"
                rows = tensors[f"layers.{layer}.{n}.weight"].shape[0]
                bias.append(get(key) if key in names else torch.zeros(rows))
            tensors[f"layers.{layer}.qkv_bias"] = torch.cat(bias).contiguous()
            tensors[f"layers.{layer}.ln1"] = get(f"{p}.input_layernorm.weight").contiguous()
            tensors[f"layers.{layer}.ln2"] = get(f"{p}.post_attention_layernorm.weight").contiguous()
    tensors["perm"] = torch.as_tensor(perm.astype(np.int32))
    meta = {"format": NATIVE_FORMAT, "fingerprint": fp, "n_head": n_head, "vocab": V, "source": str(info.model_dir)}
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    try:
        save_file(tensors, str(tmp), metadata={"babble": json.dumps(meta)})
        os.replace(tmp, out)
    finally:
        tmp.unlink(missing_ok=True)
    _event(log, "unhinged.converted", path=str(out), seconds=round(time.perf_counter() - started, 1),
           bytes=out.stat().st_size)
    return out


class _Tokenizer:
    """The export's Qwen tokenizer, set up like the training pipeline: every
    added token is special and special-token strings in message text encode as
    plain text (a user typing "<|endoftext|>" cannot inject the id)."""

    def __init__(self, path: Path) -> None:
        from tokenizers import Tokenizer

        spec = json.loads(Path(path).read_text())
        for added in spec.get("added_tokens", []):
            added["special"] = True
        self.tk = Tokenizer.from_str(json.dumps(spec))
        if hasattr(self.tk, "encode_special_tokens"):
            self.tk.encode_special_tokens = True
        self.special_ids = sorted(int(i) for i in self.tk.get_added_tokens_decoder().keys())

    def encode(self, text: str) -> list[int]:
        return list(self.tk.encode(text, add_special_tokens=False).ids)

    def decode(self, ids: Sequence[int]) -> str:
        return self.tk.decode([int(i) for i in ids], skip_special_tokens=True)

    def newline_ids(self, ids: Sequence[int]) -> list[int]:
        texts = self.tk.decode_batch([[int(i)] for i in ids], skip_special_tokens=False)
        return [int(i) for i, t in zip(ids, texts) if "\n" in t]


class _BaseGenerator:
    """Prompt building, budget, stop rules and output cleanup shared by both runtimes."""

    runtime = "base"

    def __init__(
        self,
        model_dir: str | Path,
        *,
        log=None,
        max_ctx: int = 2048,
        seed: int | None = None,
        temperature: float = 0.8,
        top_p: float = 0.9,
        top_k: int = 0,
        repetition_penalty: float = 1.1,
        max_new_tokens: int = 96,
        greedy: bool = False,
    ) -> None:
        self.info = read_export(model_dir)
        self.log = log
        self.sampling = Sampling(temperature, top_p, int(top_k), repetition_penalty, int(max_new_tokens), bool(greedy))
        self.max_ctx = int(max_ctx)
        if self.max_ctx < self.sampling.max_new_tokens + 16:
            raise ValueError(f"max_ctx {max_ctx} too small for max_new_tokens {max_new_tokens}")
        self.tok = _Tokenizer(self.info.model_dir / "tokenizer.json")
        keep = self.info.keep_ids
        self.keep_ids = keep
        self.n_head = len(keep)
        head_of = np.full(int(self.info.config["vocab_size"]), -1, dtype=np.int64)
        head_of[keep] = np.arange(len(keep))
        self.head_of = head_of  # token id -> head index (-1: not emittable)
        self.eot_head = int(head_of[self.info.eot_id])
        # stop: the eot, any token containing a newline (an assistant turn is one
        # line), and every other special token (never trained to appear).
        stops = set(self.tok.newline_ids(keep.tolist())) | {int(i) for i in self.tok.special_ids if head_of[i] >= 0}
        stops.discard(self.info.eot_id)
        self.stop_heads = sorted(int(head_of[i]) for i in stops)
        self._rng = random.Random(seed) if seed is not None else random.SystemRandom()
        self._lock = threading.Lock()
        self.last_stats: dict = {}

    # ---- prompt ---------------------------------------------------------------

    def prompt_ids(self, history: Sequence[tuple[str, str]]) -> list[int]:
        """Token ids of the rendered prompt, oldest turns dropped (then the
        oldest tokens) until prompt + max_new_tokens fits the context."""
        turns = [(str(r), str(t or "")) for r, t in history]
        if not turns:
            return []
        budget = self.max_ctx - self.sampling.max_new_tokens - 1
        while True:
            ids = self.tok.encode(render_prompt(turns))
            if len(ids) <= budget or len(turns) == 1:
                break
            turns = turns[1:]
        return ids[-budget:]

    def _finish(self, head_tokens: Sequence[int]) -> str:
        toks = []
        stop = set(self.stop_heads)
        for t in head_tokens:
            if t == self.eot_head:
                break
            toks.append(int(self.keep_ids[t]))
            if t in stop:
                break
        return finish_reply(self.tok.decode(toks))

    def _seed(self) -> int:
        return self._rng.getrandbits(63)

    def reply(self, history: Sequence[tuple[str, str]]) -> str:
        try:
            ids = self.prompt_ids(history)
            if not ids:
                return ""
            with self._lock:
                started = time.perf_counter()
                out, stats = self._generate(ids)
                stats.update(prompt_tokens=len(ids), new_tokens=len(out), wall_s=time.perf_counter() - started)
                self.last_stats = stats
            return self._finish(out)
        except Exception as exc:  # never raise for content; the bot treats "" as "no reply"
            _event(self.log, "unhinged.error", runtime=self.runtime, error=f"{type(exc).__name__}: {exc}")
            return ""

    def _generate(self, ids: list[int]) -> tuple[list[int], dict]:  # pragma: no cover - abstract
        raise NotImplementedError

    def head_logits(self, ids: Sequence[int]):  # pragma: no cover - abstract
        """[T, n_keep] logits of the restricted head at every position (teacher forcing)."""
        raise NotImplementedError


# ----------------------------------------------------------------- native


def _p(a: np.ndarray | None) -> int | None:
    if a is None:
        return None
    assert a.flags["C_CONTIGUOUS"]
    return a.ctypes.data


class NativeUnhingedGenerator(_BaseGenerator):
    """The int8 C++ engine (see module docstring)."""

    runtime = "native"

    def __init__(
        self,
        model_dir: str | Path,
        *,
        out_dir: str | Path | None = None,
        threads: int | None = None,
        kv: str = "q16",
        reuse_prefix: bool = True,
        **kw: Any,
    ) -> None:
        super().__init__(model_dir, **kw)
        from safetensors.torch import load_file

        from . import _native

        c = self.info.config
        H, NH, NKV = int(c["hidden_size"]), int(c["num_attention_heads"]), int(c.get("num_key_value_heads", c["num_attention_heads"]))
        NL, FF, V = int(c["num_hidden_layers"]), int(c["intermediate_size"]), int(c["vocab_size"])
        HD = H // NH
        if c.get("hidden_act", "silu") != "silu" or c.get("use_sliding_window"):
            raise _native.NativeUnavailable("native engine implements silu MLPs without sliding windows only")
        self.lib, self.build = _native.load()
        path = convert_export(self.info.model_dir, out_dir, log=self.log)
        if kv not in KV_TYPES:
            raise ValueError(f"kv must be one of {sorted(KV_TYPES)}")
        self.kv = kv
        self.threads = max(1, int(threads or os.environ.get("BABBLE_UNHINGED_THREADS", "") or 4))
        self.reuse_prefix = reuse_prefix
        eps = float(c.get("rms_norm_eps", 1e-6))
        lib = self.lib
        h = lib.eng_create_ex(self.threads, H, NH, NKV, NL, 1, FF, self.n_head, V, self.max_ctx, eps)
        if not h:
            raise _native.NativeUnavailable(f"native engine rejected the Qwen2 geometry H={H} heads={NH}/{NKV} FF={FF}")
        self._h = h
        try:
            if lib.eng_set_kv_type(h, KV_TYPES[kv]) != KV_TYPES[kv]:
                raise _native.NativeUnavailable(f"native engine rejected KV type {kv}")
            t = load_file(str(path))
            perm = t["perm"].numpy().astype(np.int64)
            if len(perm) != V or not np.array_equal(perm[: self.n_head], self.keep_ids):
                raise _native.NativeUnavailable("converted file does not match the export's keep_ids")
            pos = np.empty(V, dtype=np.int32)
            pos[perm] = np.arange(V, dtype=np.int32)
            self.engine_id = pos  # token id -> engine id

            def arr(name: str, dtype) -> np.ndarray:
                return np.ascontiguousarray(t[name].numpy().astype(dtype, copy=False))

            def mat(kind: int, layer: int, name: str) -> None:
                q, s = arr(name + ".weight", np.int8), arr(name + ".scale", np.float32)
                rc = lib.eng_set_matrix(h, kind, layer, 0, _p(q), _p(s), q.shape[0], q.shape[1])
                if rc != 0:
                    raise _native.NativeUnavailable(f"{name} {q.shape} rejected by the engine (rc={rc})")

            def vec(kind: int, layer: int, name: str) -> None:
                if lib.eng_set_vector(h, kind, layer, _p(arr(name, np.float32))) != 0:
                    raise _native.NativeUnavailable(f"{name} rejected by the engine")

            mat(7, -1, "embed")
            vec(3, 0, "norm")
            for layer in range(NL):
                p = f"layers.{layer}"
                for kind, n in ((0, "q"), (1, "k"), (2, "v"), (3, "o"), (4, "gate"), (6, "up"), (5, "down")):
                    mat(kind, layer, f"{p}.{n}")
                vec(0, layer, f"{p}.ln1")
                vec(1, layer, f"{p}.ln2")
                vec(4, layer, f"{p}.qkv_bias")
            del t
            theta = float((c.get("rope_parameters") or {}).get("rope_theta", c.get("rope_theta", 10000.0)))
            import torch

            inv = 1.0 / (theta ** (torch.arange(0, HD, 2, dtype=torch.int64).float() / HD))
            freqs = torch.outer(torch.arange(self.max_ctx, dtype=torch.float32), inv)
            cos, sin = freqs.cos().numpy().copy(), freqs.sin().numpy().copy()
            lib.eng_set_rope(h, _p(cos), _p(sin))
            stops = np.asarray(self.stop_heads, dtype=np.int32)
            if lib.eng_set_stop_tokens(h, _p(stops), len(stops)) != 0:
                raise _native.NativeUnavailable("stop tokens rejected")
        except BaseException:
            self.close()
            raise
        self._snap: tuple[np.ndarray, np.ndarray] | None = None

    def close(self) -> None:
        h, self._h = getattr(self, "_h", None), None
        if h:
            self.lib.eng_destroy(h)

    def __del__(self) -> None:  # pragma: no cover - interpreter teardown
        try:
            self.close()
        except Exception:
            pass

    def _eids(self, ids: Sequence[int]) -> np.ndarray:
        return np.ascontiguousarray(self.engine_id[np.asarray(ids, dtype=np.int64)])

    def _generate(self, ids: list[int]) -> tuple[list[int], dict]:
        from ._native import SampleParams

        if not self._h:
            raise RuntimeError("native engine is closed")
        s = self.sampling
        e = self._eids(ids)
        T = len(e)
        start, kv_in, kv_in_len = 0, None, 0
        if self.reuse_prefix and self._snap is not None:
            prev, snap = self._snap
            n = min(len(prev), T - 1)
            diff = np.nonzero(prev[:n] != e[:n])[0]
            lcp = int(diff[0]) if len(diff) else n
            if lcp >= 16:
                start, kv_in, kv_in_len = lcp, snap, len(prev)
        kv_out = np.empty(int(self.lib.eng_kv_bytes(self._h, T)), dtype=np.uint8) if self.reuse_prefix else None
        sp = SampleParams(int(s.greedy), float(s.temperature if not s.greedy else 1.0), int(s.top_k), float(s.top_p),
                          float(s.repetition_penalty), 0, self.eot_head, 1, 0.0, 0.0)
        max_new = s.max_new_tokens
        toks = np.empty(max_new, dtype=np.int32)
        counts = np.empty(1, dtype=np.int32)
        lp = np.empty(1, dtype=np.float64)
        timing = np.zeros(4, dtype=np.float64)
        rc = self.lib.eng_generate(
            self._h, _p(e), T, start, _p(kv_in), kv_in_len, _p(kv_out), 1, max_new, ctypes.byref(sp),
            ctypes.c_uint64(self._seed()), _p(toks), _p(counts), _p(lp), _p(timing),
        )
        if rc < 0:
            raise RuntimeError(f"eng_generate rejected the request (rc={rc}, T={T})")
        if kv_out is not None:
            self._snap = (e, kv_out)
        n = int(counts[0])
        stats = {"runtime": "native", "prefill_s": float(timing[0]), "ttft_s": float(timing[1]),
                 "total_s": float(timing[2]), "reused_tokens": start}
        return toks[:n].tolist(), stats

    def head_logits(self, ids: Sequence[int], *, incremental: bool = False):
        """[T, n_keep] fp32 logits (numpy). `incremental`: decode path (one token at a time)."""
        e = self._eids(ids)
        T = len(e)
        out = np.empty((T, self.n_head), dtype=np.float32)
        with self._lock:
            if incremental:
                rc = self.lib.eng_forward_incremental(self._h, _p(e), T, 1, _p(out))
            else:
                rc = self.lib.eng_forward(self._h, _p(e), T, 0, None, 0, None, _p(out))
        if rc != 0:
            raise ValueError(f"engine forward rejected T={T} (rc={rc})")
        return out


# ----------------------------------------------------------------- transformers


class TorchUnhingedGenerator(_BaseGenerator):
    """transformers on CPU (fp32 by default), restricted head, same sampler order."""

    runtime = "transformers"

    def __init__(self, model_dir: str | Path, *, dtype: str = "float32", **kw: Any) -> None:
        for k in ("out_dir", "threads", "kv", "reuse_prefix"):
            kw.pop(k, None)
        super().__init__(model_dir, **kw)
        import torch
        from transformers import AutoModelForCausalLM

        self.torch = torch
        self.dtype = getattr(torch, dtype)
        try:
            model = AutoModelForCausalLM.from_pretrained(str(self.info.model_dir), dtype=self.dtype)
        except TypeError:  # older transformers
            model = AutoModelForCausalLM.from_pretrained(str(self.info.model_dir), torch_dtype=self.dtype)
        model.eval()
        self.model = model
        emb = model.get_input_embeddings().weight
        self.head_w = emb.detach()[torch.as_tensor(self.keep_ids)].contiguous()

    def _hidden(self, ids, past=None):
        o = self.model.model(input_ids=ids, past_key_values=past, use_cache=True)
        return o.last_hidden_state, o.past_key_values

    def head_logits(self, ids: Sequence[int]):
        torch = self.torch
        with torch.inference_mode():
            h, _ = self._hidden(torch.tensor([list(ids)]))
            return (h[0] @ self.head_w.t()).float().numpy()

    def _pick(self, logits, seen: list[int], gen) -> int:
        torch = self.torch
        s = self.sampling
        if s.greedy:
            return int(torch.argmax(logits))
        x = logits.clone()
        if s.repetition_penalty != 1.0 and seen:
            idx = torch.as_tensor(sorted(set(seen)))
            v = x[idx]
            x[idx] = torch.where(v < 0, v * s.repetition_penalty, v / s.repetition_penalty)
        x = x / s.temperature
        if s.top_k and s.top_k < x.numel():
            kth = torch.topk(x, s.top_k).values[-1]
            x = torch.where(x < kth, torch.full_like(x, -float("inf")), x)
        if s.top_p < 1.0:
            sv, si = torch.sort(x, descending=False)
            cum = sv.softmax(-1).cumsum(-1)
            drop = cum <= (1 - s.top_p)
            drop[-1] = False
            x[si[drop]] = -float("inf")
        probs = torch.softmax(x, -1)
        return int(torch.multinomial(probs, 1, generator=gen))

    def _generate(self, ids: list[int]) -> tuple[list[int], dict]:
        torch = self.torch
        s = self.sampling
        gen = torch.Generator().manual_seed(self._seed())
        seen = [int(self.head_of[i]) for i in ids if self.head_of[i] >= 0]
        stop = set(self.stop_heads)
        out: list[int] = []
        t0 = time.perf_counter()
        ttft = 0.0
        with torch.inference_mode():
            x, past = torch.tensor([ids]), None
            for step in range(s.max_new_tokens):
                h, past = self._hidden(x, past)
                logits = (h[0, -1] @ self.head_w.t()).float()
                t = self._pick(logits, seen, gen)
                if step == 0:
                    ttft = time.perf_counter() - t0
                out.append(t)
                seen.append(t)
                if t == self.eot_head or t in stop:
                    break
                x = torch.tensor([[int(self.keep_ids[t])]])
        return out, {"runtime": "transformers", "ttft_s": ttft, "total_s": time.perf_counter() - t0}


# ----------------------------------------------------------------- entry point


def load_unhinged_generator(model_dir: str | Path, log=None, **kwargs: Any) -> UnhingedGenerator:
    """Load booper-unhinged: native engine, else transformers (logged as
    ``unhinged.native_fallback``). `runtime=` ("auto" | "native" |
    "transformers", default ``$BABBLE_UNHINGED_RUNTIME`` or "auto") forces one;
    other kwargs go to the generator (sampling defaults, ``max_ctx``,
    ``threads``, ``kv``, ``out_dir`` for the converted file, ``seed``).
    Raises `UnhingedUnavailable` when nothing can serve the export."""
    runtime = (kwargs.pop("runtime", None) or os.environ.get("BABBLE_UNHINGED_RUNTIME", "") or "auto").strip().lower()
    if runtime not in RUNTIMES:
        raise UnhingedUnavailable(f"unknown unhinged runtime {runtime!r}; expected one of {RUNTIMES}")
    read_export(model_dir)
    started = time.perf_counter()
    if runtime in ("auto", "native"):
        try:
            gen = NativeUnhingedGenerator(model_dir, log=log, **kwargs)
            _event(log, "unhinged.loaded", runtime="native", threads=gen.threads, kv=gen.kv,
                   seconds=round(time.perf_counter() - started, 2))
            return gen
        except UnhingedUnavailable:
            raise
        except Exception as exc:
            if runtime == "native":
                raise UnhingedUnavailable(f"native unhinged runtime unavailable: {exc}") from exc
            _event(log, "unhinged.native_fallback", reason=f"{type(exc).__name__}: {exc}")
    try:
        gen = TorchUnhingedGenerator(model_dir, log=log, **kwargs)
    except UnhingedUnavailable:
        raise
    except Exception as exc:
        raise UnhingedUnavailable(f"unhinged model cannot be loaded: {type(exc).__name__}: {exc}") from exc
    _event(log, "unhinged.loaded", runtime="transformers", seconds=round(time.perf_counter() - started, 2))
    return gen
