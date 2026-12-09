"""Draft model for native speculative decoding (``BABBLE_NATIVE_SPEC=draft``).

A small dense decoder trained to imitate booper's replies
(experiments/spec_draft/train.py, exported by experiments/spec_draft/export.py)
runs in its own native library (``babble/_native/draft.cpp``) and proposes up
to ``k`` tokens per stream per step; the target engine verifies them in one
forward (`NativeEngine.spec_generate`).

Two proposal modes, both exact (the output distribution is the target's,
greedy output is identical):

* **sampled** (default when sampling): the draft samples each token from its
  own warped distribution q (the target's sampler settings applied to the
  draft logits) and hands q to the engine, which keeps a draft with
  probability min(1, p/q) and otherwise draws from norm(max(0, p - q))
  (`eng_spec_step_q`). Unlike one-hot drafts, acceptance is not capped by
  the target's own top-token probability.
* **one-hot**: the draft proposes its argmax; the engine keeps it with
  probability p(d) (`eng_spec_step`). Always used for greedy decoding.

Adaptive k: a stream stops drafting once the running product of its drafts'
proposal probabilities drops below ``tau`` (or at ``kmax``).

Files in the draft directory: ``draft.safetensors`` (int8 weights + per-row
fp32 scales) and ``draft.json`` (geometry). The draft shares booper's
tokenizer; ``vocab`` must match the served model.
"""

from __future__ import annotations

import ctypes
import json
from pathlib import Path

import torch

from . import _native
from ._native import NativeUnavailable, SampleParams

DRAFT_ABI = 1

# dr_set kinds
K_EMB, K_HEAD, K_HEAD_IDS, K_QKV, K_O, K_GU, K_DOWN, K_N1, K_N2, K_NF = range(10)


def _declare(lib: ctypes.CDLL) -> ctypes.CDLL:
    vp, i32, f32 = ctypes.c_void_p, ctypes.c_int, ctypes.c_float
    lib.dr_abi_version.restype = i32
    lib.dr_abi_version.argtypes = []
    lib.dr_create.restype = vp
    lib.dr_create.argtypes = [i32, vp, f32, f32]
    lib.dr_destroy.restype = None
    lib.dr_destroy.argtypes = [vp]
    lib.dr_set.restype = i32
    lib.dr_set.argtypes = [vp, i32, i32, vp, vp]
    lib.dr_begin.restype = i32
    lib.dr_begin.argtypes = [vp, i32, vp, i32, ctypes.c_uint64, i32]
    lib.dr_push.restype = i32
    lib.dr_push.argtypes = [vp, i32, vp, i32]
    lib.dr_draft.restype = i32
    lib.dr_draft.argtypes = [
        vp, vp, i32, vp, i32, ctypes.POINTER(SampleParams), i32, f32, i32,  # h, streams, n, caps, kmax, sp, stochastic, tau, qk
        vp, vp, vp, vp, vp,  # drafts, nd, qtok, qprob, qn
    ]
    lib.dr_forward.restype = i32
    lib.dr_forward.argtypes = [vp, vp, i32, vp]
    return lib


_LIB: dict[Path, ctypes.CDLL] = {}


def load_lib() -> ctypes.CDLL:
    info = _native.build(source=_native.DRAFT_SOURCE, stem="libbabble_draft")
    lib = _LIB.get(info.path)
    if lib is None:
        try:
            lib = _declare(ctypes.CDLL(str(info.path)))
        except (OSError, AttributeError) as exc:
            raise NativeUnavailable(f"draft library does not load: {exc}") from exc
        if lib.dr_abi_version() != DRAFT_ABI:
            raise NativeUnavailable(f"draft library ABI {lib.dr_abi_version()} != {DRAFT_ABI}")
        _LIB[info.path] = lib
    return lib


def _c(t: torch.Tensor) -> int:
    if not t.is_contiguous():
        raise ValueError("contiguous tensor required")
    return t.data_ptr()


class DraftModel:
    """The loaded native draft model (one per process)."""

    def __init__(self, path: Path | str, *, threads: int = 4, vocab: int | None = None, ctx: int | None = None,
                 keep: int | None = None) -> None:
        from safetensors.torch import load_file

        path = Path(path)
        cfg = json.loads((path / "draft.json").read_text())
        self.cfg = cfg
        if vocab is not None and int(cfg["vocab"]) != int(vocab):
            raise NativeUnavailable(f"draft vocab {cfg['vocab']} != model vocab {vocab}")
        self.ctx = int(ctx or cfg["ctx"])
        self.keep = int(keep or cfg["keep"])
        w = load_file(str(path / "draft.safetensors"))
        self.lib = load_lib()
        dims = torch.tensor(
            [cfg["d"], cfg["layers"], cfg["heads"], cfg["ffn"], cfg["vocab"], cfg["head_vocab"], self.ctx, self.keep],
            dtype=torch.int32,
        )
        h = self.lib.dr_create(int(threads), _c(dims), float(cfg["eps"]), float(cfg["rope_theta"]))
        if not h:
            raise NativeUnavailable(f"draft geometry rejected by the native library: {cfg}")
        self._h = h
        keep_alive = []

        def put(kind: int, layer: int, data: torch.Tensor, scale: torch.Tensor | None = None) -> None:
            data = data.contiguous()
            scale = scale.float().contiguous() if scale is not None else None
            keep_alive.append((data, scale))
            rc = self.lib.dr_set(h, kind, layer, _c(data), _c(scale) if scale is not None else None)
            if rc != 0:
                raise NativeUnavailable(f"draft weight {kind}/{layer} rejected (rc={rc})")

        put(K_EMB, -1, w["emb"], w["emb.scale"])
        ids = w["head_ids"].to(torch.int32)
        put(K_HEAD_IDS, -1, ids)
        put(K_HEAD, -1, w["emb"][ids.long()], w["emb.scale"][ids.long()])
        for l in range(int(cfg["layers"])):
            put(K_QKV, l, w[f"l{l}.qkv"], w[f"l{l}.qkv.scale"])
            put(K_O, l, w[f"l{l}.o"], w[f"l{l}.o.scale"])
            put(K_GU, l, w[f"l{l}.gu"], w[f"l{l}.gu.scale"])
            put(K_DOWN, l, w[f"l{l}.down"], w[f"l{l}.down.scale"])
            put(K_N1, l, w[f"l{l}.n1"].float())
            put(K_N2, l, w[f"l{l}.n2"].float())
        put(K_NF, -1, w["norm"].float())
        self.head_ids = ids
        self.bytes_per_token = sum(
            int(w[f"l{l}.{n}"].numel()) for l in range(int(cfg["layers"])) for n in ("qkv", "o", "gu", "down")
        ) + int(ids.numel()) * int(cfg["d"])

    def forward(self, ids: list[int]) -> torch.Tensor:
        """``[T, head_vocab]`` logits of a plain forward (test probe)."""
        t = torch.tensor(ids, dtype=torch.int32)
        out = torch.empty(len(ids), int(self.cfg["head_vocab"]))
        if self.lib.dr_forward(self._h, _c(t), len(ids), _c(out)) != 0:
            raise ValueError("dr_forward rejected the input")
        return out

    def __del__(self):  # pragma: no cover - process teardown
        h = getattr(self, "_h", None)
        if h:
            self.lib.dr_destroy(h)
            self._h = None


class ModelDrafter:
    """`NativeEngine.spec_generate` drafter backed by a `DraftModel`.

    Unlike `NgramDrafter` it runs whole rounds natively: `round` drafts for all
    live streams in one call into ctypes buffers the engine reads directly.
    """

    native = True

    def __init__(self, model: DraftModel, *, sampled: bool = True, tau: float = 0.0, qk: int = 40, window: int = 0) -> None:
        self.model = model
        self.window = int(window)  # prompt tokens prefilled into the draft (0: the model's keep)
        self.sampled = bool(sampled)
        self.tau = float(tau)
        self.qk = int(qk)
        self._bufs: dict[tuple[int, int], tuple] = {}
        self.reset_stats()

    def reset_stats(self) -> None:
        self.stats = dict(rounds=0, drafted=0, accepted=0, emitted=0, proposed_at=[0] * 64, accepted_at=[0] * 64)

    def buffers(self, n: int, k: int):
        key = (n, k)
        b = self._bufs.get(key)
        if b is None:
            qk = self.qk
            b = (
                (ctypes.c_int32 * n)(),  # streams
                (ctypes.c_int32 * n)(),  # caps
                (ctypes.c_int32 * (n * k))(),  # drafts
                (ctypes.c_int32 * n)(),  # nd
                (ctypes.c_int32 * (n * k * qk))(),  # qtok
                (ctypes.c_float * (n * k * qk))(),  # qprob
                (ctypes.c_int32 * (n * k))(),  # qn
            )
            self._bufs[key] = b
        return b

    def begin(self, prompt: list[int], n: int, seed: int) -> None:
        t = (ctypes.c_int32 * len(prompt))(*prompt)
        if self.model.lib.dr_begin(self.model._h, n, t, len(prompt), ctypes.c_uint64(seed & (2**64 - 1)), self.window) != 0:
            raise ValueError("draft model rejected the prompt")

    def push(self, s: int, toks, n: int | None = None) -> None:
        if n is None:
            toks = list(toks)
            n = len(toks)
            toks = (ctypes.c_int32 * n)(*toks)
        if self.model.lib.dr_push(self.model._h, s, toks, n) != 0:
            raise ValueError("draft model rejected pushed tokens")

    def round(self, bufs, live: list[int], caps: list[int], k: int, sp: SampleParams) -> bool:
        """Draft for `live` streams into `bufs`; True when q was produced (sampled mode)."""
        streams, capb, drafts, nd, qtok, qprob, qn = bufs
        for i, s in enumerate(live):
            streams[i] = s
            capb[s] = caps[i]
        sampled = self.sampled and not sp.greedy
        rc = self.model.lib.dr_draft(
            self.model._h, streams, len(live), capb, k, ctypes.byref(sp), int(sampled), self.tau, self.qk,
            drafts, nd, qtok, qprob, qn,
        )
        if rc != 0:
            raise ValueError(f"draft round failed (rc={rc})")
        return sampled

    def record(self, nd: int, acc: int, emitted: int) -> None:
        """One stream-round: `nd` drafts, the first `acc` of them kept, `emitted` tokens out."""
        st = self.stats
        st["rounds"] += 1
        st["drafted"] += nd
        st["accepted"] += acc
        st["emitted"] += emitted
        for i in range(nd):
            st["proposed_at"][i] += 1
            if i < acc:
                st["accepted_at"][i] += 1
            else:
                break


def load_drafter(path: Path | str, *, threads: int, vocab: int, sampled: bool = True, tau: float = 0.0,
                 window: int = 0) -> ModelDrafter:
    return ModelDrafter(DraftModel(path, threads=threads, vocab=vocab), sampled=sampled, tau=tau, window=window)
