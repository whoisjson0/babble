"""booper-unhinged: full fine-tune of Qwen/Qwen2.5-0.5B (base) into a chaotic
Discord chat persona, sized for an Apple M2 Pro laptop (16 GB, MPS) running
for ~3 days with lid-closes and power cuts in between.

Data (produced elsewhere, fixed interface):
  DATA/phase{1,2,3,4}/shard_NNNN.npz   tokens (uint32 Qwen ids, docs concatenated,
                                       each doc ends with <|endoftext|>),
                                       mask (uint8, 1 = assistant-turn token),
                                       doc_starts (int64)
  DATA/vocab_counts.npy                int64 occurrences per Qwen id
  DATA/manifest.json                   hashed into every checkpoint/export

Design (see also the CLI help):
  * Restricted output head. Logits are computed only over `keep_ids`: every
    added/special token plus the most frequent ids covering >= 99.99% of all
    occurrences, rounded up to a multiple of 64. The head *is* the embedding
    rows E[keep] (one trainable fp32 parameter used for both the input lookup
    of those ids and the output projection), so it stays tied. The remaining
    ~121k rows (the 0.01% tail) are kept for input lookup as a frozen bf16
    table -- lossless, since the hub weights are bf16 -- and get no grads and
    no optimizer state, which saves ~1.3 GB. Targets outside keep_ids are
    excluded from the loss.
  * Packing with document isolation: 1024-token windows cut from the
    concatenated stream; a block-diagonal causal bool mask (B,1,T,T) keeps
    attention inside a document, position ids restart at each document start,
    and targets that would cross a document boundary are dropped.
    `--packing plain` falls back to plain causal packing (eot separators only).
  * One LR schedule over the whole run: linear warmup, cosine to 10% of peak.
  * Resume: checkpoint directories written as `step_X.tmp/` -> fsync ->
    rename, a CRC over the tensor payload, last 2 kept, older/corrupt ones
    skipped automatically. Writes and reads stream one tensor at a time.
    Checkpoints hold fp32 trainable weights and the optimizer state in its
    in-memory dtype (bf16 moments by default, ~2.9 GB), so resume is exact;
    the frozen embedding tail is rebuilt from the base model and verified by
    checksum. SIGTERM/SIGINT -> checkpoint at the next optimizer-step
    boundary, then exit 0. A second signal aborts.
  * Memory (hard budget: 10 GB phys_footprint, GPU included). AdamW keeps
    fp32 weights but bf16 moments (`--optimizer adamw-bf16`); the MPS
    allocator is hard-capped (`--mps-limit-gb 8`); grads are freed and the
    MPS cache emptied every micro-step; freed CPU staging memory is handed
    back to macOS; shards are memory-mapped. A self-check reads our own
    phys_footprint every step and, above `--max-footprint-gb 10`,
    checkpoints and exits 0 instead of letting macOS swap.

Measured on the M2 Pro (torch 2.15, transformers 5.27, real data, keep
51,904 ids, micro-batch 1 x accum 32 x 1024 = 32768 tokens/step, fp32,
activation checkpointing): ~655 tok/s (~50 s/step), phys_footprint peak
~8.5 GB, checkpoint ~2.5 s. bf16 autocast was slower on this GPU.

Dashboard: records go to metrics.jsonl; when BABBLE_RUNS_URL/BABBLE_RUNS_TOKEN
are set, a numeric-only subset is POSTed to $BABBLE_RUNS_URL/api/runs/<--name>
(train records at most every 5 min, evals/events always, <=400/day).

Usage (on the Mac; --resume starts fresh when there is no checkpoint yet):
  python unhinged/train.py --data DATA --out runs/booper-u1 --name booper-u1 --resume
  python unhinged/train.py --out runs/booper-u1 --export OUT
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import signal
import sys
import time
import urllib.request
import zlib
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as _ckpt

BASE_MODEL = "Qwen/Qwen2.5-0.5B"
EOT_ID = 151643  # <|endoftext|>
FORMAT = "unhinged_v1"
PHASES = (1, 2, 3, 4)
CKPT_MAGIC = b"UNHGCKP1"
HOLDOUT_FRAC = 0.005

DEFAULT_PROMPTS = (
    "user: yo booper whats up\nassistant:",
    "user: [image: a plate of homemade ramen]\nassistant:",
    "user: you're so bad at this game lmao\nassistant:",
    "user: booper whats 2+2\nassistant:",
    "user: can you help me with my homework\nassistant:",
    "user: goodnight booper\nassistant:",
)

# Flags that may differ on --resume without changing what is trained.
OPERATIONAL = {
    "resume", "export", "export_dtype", "ckpt_minutes", "keep_ckpts", "log_every", "eval_every",
    "eval_seqs", "sample_every", "stop_after_steps", "device", "report", "report_interval", "data",
    "max_new_tokens", "mps_limit_gb", "max_footprint_gb", "ce_chunk",
}


# ----------------------------------------------------------------------------- utils


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _fsync_path(path: Path) -> None:
    fd = os.open(str(path), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_hash(data_dir: Path) -> str:
    p = Path(data_dir) / "manifest.json"
    return sha256_file(p) if p.exists() else "none"


def _seed_int(*parts) -> int:
    return int.from_bytes(hashlib.sha256("/".join(map(str, parts)).encode()).digest()[:8], "little")


def _npz_array_len(path: Path, key: str) -> int:
    """Length of a 1-D array inside an .npz without reading its data."""
    import zipfile

    with zipfile.ZipFile(path) as z, z.open(f"{key}.npy") as f:
        version = np.lib.format.read_magic(f)
        reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
        shape, _, _ = reader(f)
    return int(shape[0])


def lr_at(step: int, total: int, peak: float, warmup: int, floor: float = 0.1) -> float:
    """Linear warmup over `warmup` steps, then cosine from peak to floor*peak at `total`."""
    if step < warmup:
        return peak * (step + 1) / warmup
    prog = min(1.0, (step - warmup) / max(1, total - warmup))
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * prog)))


# ----------------------------------------------------------------------------- vocab trim


def build_keep_ids(counts: np.ndarray, special_ids, n_rows: int, coverage: float = 0.9999, multiple: int = 64) -> np.ndarray:
    """Sorted kept ids: all specials + the most frequent ids reaching `coverage`
    of all occurrences, padded with the next most frequent up to a multiple of 64."""
    c = np.zeros(n_rows, dtype=np.int64)
    counts = np.asarray(counts, dtype=np.int64)[:n_rows]
    c[: len(counts)] = counts
    order = np.argsort(-c, kind="stable")  # most frequent first, ties by id
    total = int(c.sum())
    keep = set(int(i) for i in special_ids if 0 <= int(i) < n_rows)
    covered = sum(int(c[i]) for i in keep)
    it = iter(order.tolist())
    while total > 0 and covered < coverage * total:
        i = next(it)
        if i not in keep:
            keep.add(i)
            covered += int(c[i])
    target = min(n_rows, -(-len(keep) // multiple) * multiple)
    for i in it:
        if len(keep) >= target:
            break
        keep.add(i)
    out = np.array(sorted(keep), dtype=np.int64)
    return out


def special_ids_from_tokenizer(tok, eot_id: int) -> list[int]:
    ids = {eot_id}
    if tok is not None:
        ids.update(int(i) for i in getattr(tok, "added_tokens_decoder", {}).keys())
        ids.update(int(i) for i in getattr(tok, "all_special_ids", []) or [])
    return sorted(ids)


class KeptEmbedding(nn.Module):
    """Input embedding = frozen bf16 table for all rows, overridden by the
    trainable fp32 rows `kept` for ids in keep_ids. `kept` doubles as the head."""

    def __init__(self, full_weight: torch.Tensor, keep_ids: np.ndarray):
        super().__init__()
        keep = torch.as_tensor(keep_ids, dtype=torch.long)
        self.register_buffer("frozen", full_weight.detach().to(torch.bfloat16), persistent=False)
        self.kept = nn.Parameter(full_weight.detach()[keep].float().clone())
        f2k = torch.full((full_weight.shape[0],), -1, dtype=torch.long)
        f2k[keep] = torch.arange(len(keep))
        self.register_buffer("full2kept", f2k, persistent=False)
        self.register_buffer("keep_ids", keep, persistent=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        k = self.full2kept[ids]
        base = self.frozen[ids].to(self.kept.dtype)
        return torch.where((k >= 0).unsqueeze(-1), self.kept[k.clamp(min=0)], base)

    def full_weight(self) -> torch.Tensor:
        w = self.frozen.float().clone()
        w[self.keep_ids] = self.kept.detach().float()
        return w

    def frozen_checksum(self) -> str:
        t = self.frozen.detach().cpu().contiguous().view(torch.int16).numpy()
        return f"{zlib.crc32(t.tobytes()):08x}"


def _ce_chunk(h, w, t):
    logits = (h @ w.t()).float()
    return F.cross_entropy(logits, t, reduction="sum")


def head_loss_sum(h: torch.Tensor, w: torch.Tensor, targets: torch.Tensor, chunk: int = 2048) -> torch.Tensor:
    """Sum of CE over rows of h (N,d) against kept-index targets (N,), with the
    (N, K) logits materialised `chunk` rows at a time (recomputed in backward)."""
    total = h.sum().float() * 0.0  # keeps a graph even when no row has a target
    for i in range(0, h.shape[0], chunk):
        hc, tc = h[i : i + chunk], targets[i : i + chunk]
        if torch.is_grad_enabled():
            total = total + _ckpt(_ce_chunk, hc, w, tc, use_reentrant=False)
        else:
            total = total + _ce_chunk(hc, w, tc)
    return total


# ----------------------------------------------------------------------------- data


@dataclass
class Shard:
    path: Path
    n: int  # tokens
    train_start: int = 0  # tokens [0, train_start) are held out for eval


def npz_memmap(path: Path, key: str) -> np.ndarray:
    """Read-only memmap of `key` inside an uncompressed .npz (np.savez). Clean
    file-backed pages don't count toward the process's phys_footprint, so big
    shards cost ~nothing; compressed members fall back to a normal load."""
    import zipfile

    with zipfile.ZipFile(path) as z:
        info = z.getinfo(f"{key}.npy")
        stored = info.compress_type == zipfile.ZIP_STORED
    if stored:
        with open(path, "rb") as f:
            f.seek(info.header_offset)
            local = f.read(30)
            if local[:4] != b"PK\x03\x04":
                raise ValueError(f"{path}: bad zip local header for {key}")
            start = info.header_offset + 30 + int.from_bytes(local[26:28], "little") + int.from_bytes(local[28:30], "little")
            f.seek(start)
            version = np.lib.format.read_magic(f)
            reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
            shape, fortran, dtype = reader(f)
            data_off = f.tell()
        if not fortran and len(shape) == 1 and shape[0] > 0:
            return np.memmap(path, dtype=dtype, mode="r", offset=data_off, shape=shape)
    with np.load(path) as zz:
        return np.asarray(zz[key])


class ShardCache:
    def __init__(self, size: int = 5):
        self.size, self.d = size, {}

    def get(self, path: Path):
        key = str(path)
        if key not in self.d:
            if len(self.d) >= self.size:
                self.d.pop(next(iter(self.d)))
            self.d[key] = (npz_memmap(path, "tokens"), npz_memmap(path, "mask"), np.asarray(npz_memmap(path, "doc_starts"), dtype=np.int64))
        else:
            self.d[key] = self.d.pop(key)
        return self.d[key]


@dataclass
class Window:
    tokens: np.ndarray  # (T+1,) int64
    mask: np.ndarray  # (T+1,) uint8
    seg: np.ndarray  # (T+1,) doc index (relative)
    pos: np.ndarray  # (T+1,) position inside its document (relative to window)
    loss_on: str = "all"


def make_window(tokens, mask, doc_starts, s: int, length: int, loss_on: str) -> Window:
    idx = np.arange(s, s + length, dtype=np.int64)
    seg = np.searchsorted(doc_starts, idx, side="right") - 1
    first = np.where(seg >= 0, doc_starts[np.clip(seg, 0, None)] if len(doc_starts) else 0, 0)
    pos = idx - np.maximum(first, s)
    return Window(tokens[s : s + length].astype(np.int64), mask[s : s + length].astype(np.uint8), seg - seg[0], pos, loss_on)


class PhaseData:
    """Shards of one phase, with a hash-chosen held-out prefix (>=0.5% of tokens)."""

    def __init__(self, data_dir: Path, phase: int, seq_len: int, cache: ShardCache):
        self.phase, self.T, self.cache = phase, seq_len, cache
        paths = sorted((Path(data_dir) / f"phase{phase}").glob("shard_*.npz"))
        self.shards = [Shard(p, _npz_array_len(p, "tokens")) for p in paths]
        self.total = sum(s.n for s in self.shards)
        self._choose_holdout()

    def _choose_holdout(self):
        if not self.shards:
            return
        need = max(math.ceil(HOLDOUT_FRAC * self.total), self.T + 1)
        ranked = sorted(self.shards, key=lambda s: hashlib.sha256(f"phase{self.phase}/{s.path.name}".encode()).hexdigest())
        for sh in ranked:
            if need <= 0:
                break
            if need >= sh.n:
                sh.train_start, need = sh.n, need - sh.n
                continue
            _, _, ds = self.cache.get(sh.path)
            j = np.searchsorted(ds, need, side="left")  # snap up to the next doc start
            cut = int(ds[j]) if j < len(ds) else sh.n
            sh.train_start, need = cut, 0
        if all(s.train_start + self.T + 1 > s.n for s in self.shards):
            raise SystemExit(f"phase{self.phase}: not enough data left for training after the 0.5% holdout")

    def holdout_windows(self, max_windows: int, loss_on: str) -> list[Window]:
        out = []
        for sh in self.shards:
            if sh.train_start <= 0:
                continue
            toks, mask, ds = self.cache.get(sh.path)
            for s in range(0, sh.train_start - self.T, self.T):
                if len(out) >= max_windows:
                    return out
                out.append(make_window(toks, mask, ds, s, self.T + 1, loss_on))
        return out

    def train_starts(self, sh: Shard) -> np.ndarray:
        return np.arange(sh.train_start, sh.n - self.T, self.T, dtype=np.int64)


class Stream:
    """Deterministic cursor over one phase's training windows. Its whole state
    is (epoch, shard_pos, win_pos); shard order and window order inside a shard
    are seeded permutations of (seed, name, epoch[, shard])."""

    def __init__(self, data: PhaseData, name: str, seed: int, loss_on: str):
        self.data, self.name, self.seed, self.loss_on = data, name, seed, loss_on
        self.epoch = self.shard_pos = self.win_pos = 0
        self._perm_key = None
        self._order = None
        self._starts = None

    def state(self) -> dict:
        sh = self._shard()
        starts = self._win_starts()
        off = int(starts[self.win_pos]) if self.win_pos < len(starts) else None
        return {"epoch": self.epoch, "shard_pos": self.shard_pos, "win_pos": self.win_pos, "shard": sh.path.name, "offset": off}

    def load(self, st: dict):
        self.epoch, self.shard_pos, self.win_pos = st["epoch"], st["shard_pos"], st["win_pos"]
        self._perm_key = None

    def _shard_order(self):
        rng = np.random.default_rng(_seed_int(self.seed, self.name, "shards", self.epoch))
        return rng.permutation(len(self.data.shards))

    def _shard(self) -> Shard:
        if self._order is None or self._perm_key != (self.epoch,):
            self._order, self._perm_key, self._starts = self._shard_order(), (self.epoch,), None
        return self.data.shards[int(self._order[self.shard_pos])]

    def _win_starts(self) -> np.ndarray:
        sh = self._shard()
        key = (self.epoch, self.shard_pos)
        if self._starts is None or self._starts[0] != key:
            starts = self.data.train_starts(sh)
            rng = np.random.default_rng(_seed_int(self.seed, self.name, "windows", self.epoch, sh.path.name))
            self._starts = (key, starts[rng.permutation(len(starts))])
        return self._starts[1]

    def next(self) -> Window:
        for _ in range(len(self.data.shards) * 2 + 2):
            starts = self._win_starts()
            if self.win_pos < len(starts):
                s = int(starts[self.win_pos])
                self.win_pos += 1
                toks, mask, ds = self.data.cache.get(self._shard().path)
                return make_window(toks, mask, ds, s, self.data.T + 1, self.loss_on)
            self.win_pos = 0
            self.shard_pos += 1
            if self.shard_pos >= len(self.data.shards):
                self.shard_pos = 0
                self.epoch += 1
                log(f"stream {self.name}: starting epoch {self.epoch}")
        raise RuntimeError(f"stream {self.name}: no training windows")


def collate(windows: list[Window], full2kept: torch.Tensor, doc_mask: bool):
    """-> input_ids (B,T), position_ids (B,T), attn (B,1,T,T) bool or None,
    targets (B,T) kept-index or -1 (ignored)."""
    tok = torch.from_numpy(np.stack([w.tokens for w in windows]))
    seg = torch.from_numpy(np.stack([w.seg for w in windows]))
    pos = torch.from_numpy(np.stack([w.pos for w in windows]))
    msk = torch.from_numpy(np.stack([w.mask for w in windows])).bool()
    inp, tgt = tok[:, :-1], tok[:, 1:]
    T = inp.shape[1]
    valid = torch.ones_like(tgt, dtype=torch.bool)
    if doc_mask:
        valid &= seg[:, 1:] == seg[:, :-1]
    for b, w in enumerate(windows):
        if w.loss_on == "assistant":
            valid[b] &= msk[b, 1:]
    kt = full2kept[tgt]
    valid &= kt >= 0
    targets = torch.where(valid, kt, torch.full_like(kt, -1))
    if doc_mask:
        s = seg[:, :-1]
        attn = (s[:, :, None] == s[:, None, :]) & torch.ones(T, T, dtype=torch.bool).tril()
        attn = attn[:, None]
        position_ids = pos[:, :-1]
    else:
        attn = None
        position_ids = torch.arange(T).expand(len(windows), T)
    return inp, position_ids, attn, targets


# ----------------------------------------------------------------------------- checkpoints


def _tensor_bytes(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().contiguous().view(torch.uint8).numpy().reshape(-1)


_DT = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16, "uint8": torch.uint8, "int64": torch.int64}
_DT_NAME = {v: k for k, v in _DT.items()}


def load_opt_state(opt, plist, names, reader, device):
    """Rebuild optimizer state tensor by tensor from a CheckpointReader."""
    scalars = reader.meta.get("opt_scalars", {})
    fused = any(g.get("fused") or g.get("capturable") for g in opt.param_groups)
    by_param = {}
    for name in reader.names():
        if name.startswith("opt/"):
            k, n = name[4:].split("/", 1)
            by_param.setdefault(n, []).append((k, name))
        elif name.startswith(("exp_avg/", "exp_avg_sq/")):  # format of the first (d78be11) checkpoints
            k, n = name.split("/", 1)
            by_param.setdefault(n, []).append((k, name))
            scalars.setdefault(n, {}).setdefault("step", reader.meta["opt_steps"])
    for p in plist:
        n = names[id(p)]
        st = {}
        for k, v in scalars.get(n, {}).items():
            if k == "step" and isinstance(opt, torch.optim.AdamW):  # torch AdamW keeps step as a tensor
                v = torch.tensor(float(v), dtype=torch.float32, device=p.device if fused else "cpu")
            elif k == "step":
                v = int(float(v))
            st[k] = v
        for k, name in by_param.get(n, []):
            t = reader.get(name)
            if isinstance(opt, torch.optim.AdamW):  # torch AdamW wants moments in the param dtype
                t = t.to(p.dtype)
            elif isinstance(opt, AdamWBf16):
                t = t.to(torch.bfloat16)
            st[k] = t.to(device)
        if st:
            opt.state[p] = st


def write_checkpoint(ckpt_root: Path, step: int, tensors: list, meta: dict, keep_ids: np.ndarray, keep: int = 2) -> Path:
    """tensors: list of (name, tensor, dtype_name). Atomic: write `<dir>.tmp`,
    fsync every file and the dir, rename, fsync the parent."""
    ckpt_root.mkdir(parents=True, exist_ok=True)
    for p in ckpt_root.glob("*.tmp"):
        shutil.rmtree(p, ignore_errors=True)
    done = list_checkpoints(ckpt_root)
    for p in done[: max(0, len(done) - (keep - 1))]:  # make room first: disk is tight
        shutil.rmtree(p, ignore_errors=True)
    final = ckpt_root / f"step_{step:08d}"
    tmp = ckpt_root / f"step_{step:08d}.tmp"
    tmp.mkdir()
    header, off = [], 0
    for name, t, dt in tensors:
        nbytes = t.numel() * torch.empty((), dtype=_DT[dt]).element_size()
        header.append({"name": name, "dtype": dt, "shape": list(t.shape), "offset": off, "nbytes": nbytes})
        off += nbytes
    hbytes = json.dumps(header).encode()
    crc = 0
    with open(tmp / "state.bin", "wb") as f:
        f.write(CKPT_MAGIC + len(hbytes).to_bytes(8, "little") + hbytes)
        for (name, t, dt), h in zip(tensors, header):
            arr = _tensor_bytes(t.detach().to(_DT[dt]))
            assert arr.nbytes == h["nbytes"], name
            crc = zlib.crc32(arr, crc)
            f.write(memoryview(arr))
        f.flush()
        os.fsync(f.fileno())
    np.save(tmp / "keep_ids.npy", keep_ids)
    meta = dict(meta, payload_crc32=crc, payload_bytes=off, header_bytes=len(hbytes))
    with open(tmp / "meta.json", "w") as f:
        json.dump(meta, f, indent=1)
        f.flush()
        os.fsync(f.fileno())
    _fsync_path(tmp / "keep_ids.npy")
    _fsync_path(tmp)
    os.replace(tmp, final)
    _fsync_path(ckpt_root)
    return final


def list_checkpoints(ckpt_root: Path) -> list[Path]:
    if not ckpt_root.exists():
        return []
    return sorted(p for p in ckpt_root.iterdir() if p.is_dir() and p.name.startswith("step_") and not p.name.endswith(".tmp"))


class CheckpointReader:
    """Verifies a checkpoint (magic, sizes, CRC) in 16 MB chunks, then reads
    tensors one at a time on demand, so loading never holds a second full copy
    of the model/optimizer in memory."""

    CHUNK = 16 << 20

    def __init__(self, path: Path):
        self.path = Path(path)
        self.meta = json.loads((self.path / "meta.json").read_text())
        self.file = self.path / "state.bin"
        with open(self.file, "rb") as f:
            if f.read(8) != CKPT_MAGIC:
                raise ValueError("bad magic")
            hlen = int.from_bytes(f.read(8), "little")
            header = json.loads(f.read(hlen))
            self.base = 16 + hlen
            payload = sum(h["nbytes"] for h in header)
            if payload != self.meta["payload_bytes"] or os.path.getsize(self.file) != self.base + payload:
                raise ValueError("size mismatch")
            crc, left = 0, payload
            while left:
                chunk = f.read(min(self.CHUNK, left))
                if not chunk:
                    raise ValueError("truncated")
                crc = zlib.crc32(chunk, crc)
                left -= len(chunk)
        if crc != self.meta["payload_crc32"]:
            raise ValueError("payload crc mismatch")
        self.header = {h["name"]: h for h in header}
        self.keep_ids = np.load(self.path / "keep_ids.npy")

    def names(self):
        return list(self.header)

    def get(self, name: str) -> torch.Tensor:
        h = self.header[name]
        dt = _DT[h["dtype"]]
        if not h["nbytes"]:
            return torch.empty(h["shape"], dtype=dt)
        buf = bytearray(h["nbytes"])
        with open(self.file, "rb") as f:
            f.seek(self.base + h["offset"])
            if f.readinto(buf) != h["nbytes"]:
                raise ValueError(f"truncated at {name}")
        return torch.frombuffer(buf, dtype=torch.uint8).view(dt).reshape(h["shape"])


def read_checkpoint(path: Path):
    """Whole checkpoint as (meta, {name: tensor}, keep_ids) -- for tests/tools."""
    r = CheckpointReader(path)
    return r.meta, {n: r.get(n) for n in r.names()}, r.keep_ids


def load_latest(ckpt_root: Path):
    """Newest checkpoint that verifies -> CheckpointReader, or None."""
    for p in reversed(list_checkpoints(ckpt_root)):
        try:
            return CheckpointReader(p)
        except Exception as e:  # corrupt/partial: fall back to the previous one
            log(f"checkpoint {p.name} unreadable ({e}); trying an older one")
    return None


# ----------------------------------------------------------------------------- dashboard


# The dashboard is public and the project is a surprise: POST only numbers
# (plus the event kind the page needs for start/pause/done). No text, no
# samples, no prompts, no args/paths. metrics.jsonl keeps the full records.
PUBLIC_NUMERIC = ("step", "tokens", "phase", "loss", "val", "lr", "tok_s", "steps_total", "eta_s", "resumed_step")
PUBLIC_EVENTS = ("start", "pause", "done")


def public_record(rec: dict) -> dict:
    out = {"run": rec["run"], "t": rec["t"]}
    for k in PUBLIC_NUMERIC:
        v = rec.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            out[k] = v
    sv = rec.get("source_val")
    if isinstance(sv, dict):
        out["source_val"] = {k: v for k, v in sv.items() if isinstance(v, (int, float)) and re_phase(k)}
    if rec.get("event") in PUBLIC_EVENTS:
        out["event"] = rec["event"]
    return out


def re_phase(k: str) -> bool:
    return k.startswith("phase") and k[5:].isdigit()


class Reporter:
    """metrics.jsonl gets everything; the /runs dashboard (same protocol as
    sft/sft_longform.py's Reporter) gets throttled POSTs: train records at most
    every `interval` s, eval/event records always, hard cap `daily_cap` per
    rolling 24 h (the worker's free-tier KV allows ~1000 writes/day, 2 per record)."""

    def __init__(self, run_dir: Path, name: str, enabled: bool = True, interval: float = 300.0, daily_cap: int = 400):
        self.path = run_dir / "metrics.jsonl"
        self.name = name
        self.url = os.environ.get("BABBLE_RUNS_URL") if enabled else None
        self.token = os.environ.get("BABBLE_RUNS_TOKEN") if enabled else None
        self.interval, self.daily_cap = interval, daily_cap
        self.last_train_post = 0.0
        self.sent = deque()
        self.failures = 0

    def __call__(self, rec: dict, local: bool = True):
        rec = {"run": self.name, "t": time.time(), **rec}
        if local:
            with self.path.open("a") as f:
                f.write(json.dumps(rec, default=str) + "\n")
        if not (self.url and self.token):
            return
        now = time.monotonic()
        is_train = "loss" in rec and "val" not in rec and "event" not in rec
        if is_train and now - self.last_train_post < self.interval:
            return
        while self.sent and now - self.sent[0] > 86400:
            self.sent.popleft()
        if len(self.sent) >= self.daily_cap:
            return
        if is_train:
            self.last_train_post = now
        self.sent.append(now)
        self._post(public_record(rec))

    def _post(self, rec: dict):
        try:
            req = urllib.request.Request(
                f"{self.url.rstrip('/')}/api/runs/{self.name}",
                data=json.dumps(rec, default=str).encode(),
                # Cloudflare's bot rules 403 the default "Python-urllib" agent.
                headers={"content-type": "application/json", "authorization": f"Bearer {self.token}", "user-agent": "booper-train/1.0"},
                method="POST",
            )
            urllib.request.urlopen(req, timeout=5).read()
        except Exception as e:  # never let the dashboard kill a run
            self.failures += 1
            log(f"reporter: {type(e).__name__}: {e}")


def truncate_jsonl(path: Path, max_step: int):
    """After a resume, drop records from steps the checkpoint never saw."""
    if not path.exists():
        return
    keep = []
    for line in path.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(r.get("step"), int) or r["step"] <= max_step:
            keep.append(line)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(x + "\n" for x in keep))
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- model


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return torch.device(name)


def default_model_factory(cfg: dict):
    from transformers import AutoModelForCausalLM

    if cfg.get("init_config"):
        from transformers import AutoConfig

        conf = AutoConfig.from_pretrained(cfg["init_config"])
        torch.manual_seed(cfg["seed"])
        return AutoModelForCausalLM.from_config(conf, dtype=torch.float32, attn_implementation="sdpa")
    # Loaded in bf16 (the hub dtype; upcasting later is exact) so the CPU copy
    # is 1 GB, not 2. run() upcasts the trainable params on the device.
    kw = dict(dtype=torch.bfloat16, attn_implementation="sdpa")
    try:
        return AutoModelForCausalLM.from_pretrained(cfg["base"], local_files_only=True, **kw)
    except Exception:
        return AutoModelForCausalLM.from_pretrained(cfg["base"], **kw)


def default_tokenizer(cfg: dict):
    src = cfg.get("tokenizer") or (None if cfg.get("init_config") else cfg["base"])
    if not src:
        return None
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(src, local_files_only=True)
    except Exception:
        return AutoTokenizer.from_pretrained(src)


class Booper(nn.Module):
    """Qwen2 decoder (`model.model`) + KeptEmbedding as input embedding and head."""

    def __init__(self, causal_lm, keep_ids: np.ndarray, ce_chunk: int = 1024):
        super().__init__()
        self.ce_chunk = ce_chunk
        self.config = causal_lm.config
        self.base = causal_lm.model
        full = self.base.embed_tokens.weight.data
        self.emb = KeptEmbedding(full, keep_ids)
        self.base.embed_tokens = self.emb
        del causal_lm  # drop lm_head (tied to the old full table)

    def hidden(self, input_ids, position_ids=None, attention_mask=None):
        return self.base(input_ids=input_ids, position_ids=position_ids, attention_mask=attention_mask, use_cache=False).last_hidden_state

    def loss_sum(self, input_ids, position_ids, attention_mask, targets):
        h = self.hidden(input_ids, position_ids, attention_mask)
        sel = targets >= 0
        return head_loss_sum(h[sel], self.emb.kept, targets[sel], chunk=self.ce_chunk)


def export_hf(model: Booper, out: Path, cfg: dict, keep_ids: np.ndarray, tokenizer, dtype: str = "bfloat16", step: int | None = None):
    from transformers import AutoModelForCausalLM

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    conf = model.config
    conf.tie_word_embeddings = True
    with torch.device("cpu"):
        hf = AutoModelForCausalLM.from_config(conf, dtype=torch.float32)
    sd = {k: v.detach().cpu().float() for k, v in model.base.state_dict().items() if not k.startswith("embed_tokens.")}
    missing, unexpected = hf.model.load_state_dict(sd, strict=False)
    assert unexpected == [], unexpected
    assert set(missing) == {"embed_tokens.weight"}, missing
    hf.model.embed_tokens.weight.data.copy_(model.emb.full_weight().cpu())
    hf.tie_weights()
    hf.to(_DT[dtype]).save_pretrained(out)
    if tokenizer is not None:
        tokenizer.save_pretrained(out)
    np.save(out / "keep_ids.npy", keep_ids)
    (out / "booper_unhinged.json").write_text(json.dumps({
        "format": FORMAT,
        "base_model": cfg["base"] if not cfg.get("init_config") else f"random:{cfg['init_config']}",
        "data_manifest_sha256": cfg["manifest_sha256"],
        "keep_ids": "keep_ids.npy",
        "n_keep": int(len(keep_ids)),
        "eot_id": cfg["eot_id"],
        "step": step,
        "dtype": dtype,
        "seq_len": cfg["seq_len"],
        "packing": cfg["packing"],
        "prompt_format": "user: ...\\nassistant:",
    }, indent=1))
    log(f"exported HF model -> {out}")


@torch.no_grad()
def sample_replies(model: Booper, tok, prompts, device, amp_dtype, eot_id: int, max_new: int = 64, temperature: float = 0.8, top_p: float = 0.9, seed: int = 0):
    was_training = model.training
    model.eval()
    gen = torch.Generator(device="cpu").manual_seed(seed)
    keep = model.emb.keep_ids
    eot_k = int(model.emb.full2kept[eot_id])
    outs = []
    try:
        for p in prompts:
            ids = torch.tensor([tok.encode(p, add_special_tokens=False)], device=device)
            new, past = [], None
            x = ids
            for _ in range(max_new):
                with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    o = model.base(input_ids=x, past_key_values=past, use_cache=True)
                past = o.past_key_values
                logits = (o.last_hidden_state[0, -1].float() @ model.emb.kept.float().t()) / temperature
                probs = torch.softmax(logits, -1).cpu()
                sp, si = probs.sort(descending=True)
                cut = (sp.cumsum(0) - sp) < top_p
                sp = sp * cut
                k = int(si[torch.multinomial(sp / sp.sum(), 1, generator=gen)])
                if k == eot_k:
                    break
                new.append(int(keep[k]))
                if "\nuser:" in tok.decode(new):
                    break
                x = torch.tensor([[int(keep[k])]], device=device)
            text = tok.decode(new)
            text = text.split("\nuser:")[0]
            outs.append({"prompt": p, "reply": text.strip(), "tokens": len(new)})
    finally:
        model.train(was_training)
    return outs


# ----------------------------------------------------------------------------- training


class StopFlag:
    def __init__(self):
        self.reason = None

    def install(self):
        def handler(signum, frame):
            if self.reason is not None:
                raise KeyboardInterrupt(f"second {signal.Signals(signum).name}: aborting without checkpoint")
            self.reason = signal.Signals(signum).name
            log(f"{self.reason} received: checkpointing at the next step boundary, then exiting")

        signal.signal(signal.SIGTERM, handler)
        signal.signal(signal.SIGINT, handler)


def phase_schedule(cfg: dict) -> list[tuple[int, int, int]]:
    """-> [(phase, first_step, end_step)] for phases with a nonzero budget."""
    tps = cfg["micro_batch"] * cfg["grad_accum"] * cfg["seq_len"]
    out, s = [], 0
    for p in PHASES:
        n = math.ceil(cfg["phase_tokens"][str(p)] / tps)
        if n > 0:
            out.append((p, s, s + n))
            s += n
    return out


def phys_footprint() -> tuple[int, int]:
    """(current, lifetime peak) phys_footprint of this process in bytes -- the
    number `footprint -p` / Activity Monitor report, GPU (Metal) memory
    included. macOS only; elsewhere (RSS, peak RSS)."""
    if sys.platform == "darwin":
        import ctypes

        class RUsageInfoV4(ctypes.Structure):
            _fields_ = [("ri_uuid", ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in (
                "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins", "wired_size", "resident_size",
                "phys_footprint", "proc_start_abstime", "proc_exit_abstime", "child_user_time", "child_system_time",
                "child_pkg_idle_wkups", "child_interrupt_wkups", "child_pageins", "child_elapsed_abstime", "diskio_bytesread",
                "diskio_byteswritten", "cpu_time_qos_default", "cpu_time_qos_maintenance", "cpu_time_qos_background",
                "cpu_time_qos_utility", "cpu_time_qos_legacy", "cpu_time_qos_user_initiated", "cpu_time_qos_user_interactive",
                "billed_system_time", "serviced_system_time", "logical_writes", "lifetime_max_phys_footprint", "instructions",
                "cycles", "billed_energy", "serviced_energy", "interval_max_phys_footprint", "runnable_time")]

        lib = ctypes.CDLL("/usr/lib/libproc.dylib")
        ri = RUsageInfoV4()
        if lib.proc_pid_rusage(os.getpid(), 4, ctypes.byref(ri)) == 0:
            return int(ri.phys_footprint), int(ri.lifetime_max_phys_footprint)
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    cur = peak
    try:
        with open("/proc/self/statm") as f:
            cur = int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except OSError:
        pass
    return int(cur), int(peak)


def release_cpu_memory() -> None:
    """gc + hand freed malloc pages back to the OS. macOS keeps freed large
    blocks as 'reusable' and still counts them in phys_footprint (a 2 GB
    staging tensor stays 2 GB of footprint after `del`) until this is called."""
    import gc

    gc.collect()
    if sys.platform == "darwin":
        try:
            import ctypes

            libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            libc.malloc_zone_pressure_relief(None, ctypes.c_size_t(0))
        except Exception:
            pass


def mem_report(tag: str, device) -> None:
    """One log line: live MPS tensors, MPS driver total, process footprint."""
    parts = []
    if device.type == "mps":
        parts.append(f"mps live {torch.mps.current_allocated_memory() / 1e9:.2f} GB, driver {torch.mps.driver_allocated_memory() / 1e9:.2f} GB")
    parts.append(f"footprint {phys_footprint()[0] / 1e9:.2f} GB")
    log(f"mem[{tag}]: " + ", ".join(parts))


def configure_mps_memory(limit_gb: float) -> None:
    """Hard-cap the MPS allocator at `limit_gb` (it frees cached blocks before
    raising OOM), as a fraction of torch.mps.recommended_max_memory(). Env
    watermarks can't be used: querying the recommended size initialises the
    allocator, after which the env vars are no longer read."""
    if limit_gb and limit_gb > 0 and torch.backends.mps.is_available():
        rec = torch.mps.recommended_max_memory()
        frac = min(2.0, limit_gb * 1e9 / rec)
        torch.mps.set_per_process_memory_fraction(frac)
        log(f"mps memory cap {limit_gb:.1f} GB ({frac:.3f} of recommended {rec / 1e9:.2f} GB)")


class AdamWBf16(torch.optim.Optimizer):
    """AdamW with fp32 parameters but bf16 moments in memory (and on disk):
    2 bytes/param/moment instead of 4, i.e. -1.6 GB on this model. The update
    itself is computed in fp32 per parameter; only the stored moments are
    rounded. With beta2=0.95 each step moves v by >=5%, far above bf16's 0.4%
    resolution, so the rounding is noise, not bias."""

    def __init__(self, params, lr=5e-5, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            b1, b2 = g["betas"]
            for p in g["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                if not st:
                    st["step"] = 0
                    st["exp_avg"] = torch.zeros_like(p, dtype=torch.bfloat16)
                    st["exp_avg_sq"] = torch.zeros_like(p, dtype=torch.bfloat16)
                st["step"] += 1
                t = st["step"]
                grad = p.grad.float()
                m = st["exp_avg"].float().mul_(b1).add_(grad, alpha=1 - b1)
                v = st["exp_avg_sq"].float().mul_(b2).addcmul_(grad, grad, value=1 - b2)
                st["exp_avg"].copy_(m)
                st["exp_avg_sq"].copy_(v)
                if g["weight_decay"]:
                    p.mul_(1 - g["lr"] * g["weight_decay"])
                denom = v.div_(1 - b2**t).sqrt_().add_(g["eps"])
                p.addcdiv_(m, denom, value=-g["lr"] / (1 - b1**t))
                del grad, m, v, denom
        return None


def mem_bytes(device) -> int:
    if device.type == "mps":
        return int(torch.mps.driver_allocated_memory())
    if device.type == "cuda":
        return int(torch.cuda.max_memory_allocated())
    import resource

    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(r if sys.platform == "darwin" else r * 1024)


def build_optimizer(model: Booper, cfg: dict, device):
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (decay if p.ndim == 2 and not n.startswith("emb.") else no_decay).append(p)
    groups = [{"params": decay, "weight_decay": cfg["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}]
    kind = cfg.get("optimizer", "adamw")
    if kind == "adamw-bf16":
        return AdamWBf16(groups, lr=cfg["lr"], betas=(0.9, 0.95), eps=1e-8)
    if kind == "adafactor":
        from transformers.optimization import Adafactor

        return Adafactor(groups, lr=cfg["lr"], relative_step=False, scale_parameter=False, warmup_init=False, beta1=None)
    kw = dict(lr=cfg["lr"], betas=(0.9, 0.95), eps=1e-8)
    if device.type == "mps":
        # Single-tensor (for-loop) AdamW: fused/foreach build multi-tensor
        # temporaries that pushed the step's peak ~1 GB higher on MPS; the loop
        # costs <1 s per ~48 s step.
        return torch.optim.AdamW(groups, foreach=False, fused=False, **kw)
    return torch.optim.AdamW(groups, **kw)


def config_from_args(args) -> dict:
    cfg = {k: v for k, v in vars(args).items()}
    cfg["phase_tokens"] = {str(p): int(float(getattr(args, f"p{p}_tokens"))) for p in PHASES}
    losses = [x.strip() for x in args.loss_on.split(",")]
    if len(losses) != 4 or any(x not in ("all", "assistant") for x in losses):
        raise SystemExit("--loss-on takes 4 comma-separated values of all|assistant")
    cfg["phase_loss"] = {str(p): losses[i] for i, p in enumerate(PHASES)}
    for p in PHASES:
        cfg.pop(f"p{p}_tokens")
    return cfg


def run(args, model_factory=None, tokenizer=None):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cfg_path = out / "config.json"
    cli = config_from_args(args)
    if args.resume and cfg_path.exists():
        cfg = json.loads(cfg_path.read_text())
        for k in OPERATIONAL:
            if k in cli:
                cfg[k] = cli[k]
        # micro-batch split is a memory knob, not a training change, as long as
        # tokens/step (and so the LR schedule and data order) stay the same.
        if cfg.get("optimizer", "adamw") in ("adamw", "adamw-bf16") and cli["optimizer"] in ("adamw", "adamw-bf16"):
            cfg["optimizer"] = cli["optimizer"]
        if cli["micro_batch"] * cli["grad_accum"] == cfg["micro_batch"] * cfg["grad_accum"]:
            cfg["micro_batch"], cfg["grad_accum"] = cli["micro_batch"], cli["grad_accum"]
        changed = {k for k in cli if k not in OPERATIONAL and k in cfg and cli[k] != cfg[k]}
        if changed:
            log(f"--resume: using the run's saved config; ignoring CLI values for {sorted(changed)}")
    else:
        if list_checkpoints(out / "ckpt") and not args.export:
            raise SystemExit(f"{out} already has checkpoints; pass --resume (or pick a new --out)")
        cfg = cli
    if args.export and not list_checkpoints(out / "ckpt"):
        raise SystemExit(f"--export: no checkpoint under {out}/ckpt")
    data_dir = Path(cfg["data"]) if cfg.get("data") else None
    cfg.setdefault("manifest_sha256", manifest_hash(data_dir) if data_dir else "none")
    device = pick_device(cfg["device"])
    amp_dtype = {"bf16": torch.bfloat16, "none": None}[cfg["amp"]]
    torch.manual_seed(cfg["seed"])

    if device.type == "mps":
        configure_mps_memory(cfg.get("mps_limit_gb", 0))
    tok = tokenizer if tokenizer is not None else default_tokenizer(cfg)
    resume = load_latest(out / "ckpt") if (args.resume or args.export) else None
    if resume is not None:
        ck_path, meta, keep_ids = resume.path, resume.meta, resume.keep_ids
        was, now = meta.get("optimizer", "adamw"), cfg.get("optimizer", "adamw")
        adam = {"adamw", "adamw-bf16"}  # same state (step, exp_avg, exp_avg_sq); only the moment dtype differs
        if was != now and not args.export and not (was in adam and now in adam):
            raise SystemExit(f"checkpoint was written by optimizer {was!r}, config says {now!r}")
        if was != now:
            log(f"optimizer {was} -> {now}: Adam moments carried over (dtype converted)")
        if data_dir and not args.export and meta["manifest_sha256"] != manifest_hash(data_dir):
            raise SystemExit("data manifest changed since this run started; refusing to resume onto different data")
        cfg["manifest_sha256"] = meta["manifest_sha256"]
        log(f"resuming from {ck_path} (step {meta['step']})")
    else:
        counts = np.load(data_dir / "vocab_counts.npy")
    causal = (model_factory or default_model_factory)(cfg)
    n_rows = causal.model.embed_tokens.weight.shape[0]
    if resume is None:
        specials = special_ids_from_tokenizer(tok, cfg["eot_id"])
        keep_ids = build_keep_ids(counts, specials, n_rows, coverage=cfg["keep_coverage"])
        cov = counts[keep_ids[keep_ids < len(counts)]].sum() / max(1, counts.sum())
        log(f"vocab trim: {len(keep_ids)} kept ids of {n_rows} ({cov:.6%} of token occurrences)")
    model = Booper(causal, keep_ids, ce_chunk=cfg.get("ce_chunk", 512))
    del causal
    import gc

    gc.collect()
    if resume is not None and meta["frozen_crc"] != model.emb.frozen_checksum():
        raise SystemExit("frozen embedding table differs from the checkpoint's (different base model?)")
    # Move parameter by parameter, already in fp32 (trainable weights live in
    # fp32; buffers stay bf16): no whole-model second copy on either side, and
    # no freed bf16 MPS buffers left behind. On macOS freed memory keeps
    # counting toward phys_footprint until it is reused or relieved.
    named = list(model.named_parameters())
    for n, p in named:
        src = resume.get(f"param/{n}") if resume is not None else p.data
        p.data = src.float().to(device)
        del src
    model.to(device)  # the remaining buffers
    del named
    release_cpu_memory()
    mem_report("model", device)
    if args.export:
        export_hf(model, Path(args.export), cfg, keep_ids, tok, dtype=cfg["export_dtype"], step=meta["step"])
        return {"exported": str(args.export)}

    cfg_path.write_text(json.dumps(cfg, indent=1))
    np.save(out / "keep_ids.npy", keep_ids)
    if cfg["grad_checkpointing"]:
        if hasattr(model.base, "activation_checkpointing_enable"):  # transformers >= 5.2x
            model.base.activation_checkpointing_enable(activation_checkpointing_kwargs={"use_reentrant": False})
        else:
            model.base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()
    opt = build_optimizer(model, cfg, device)
    names = {id(p): n for n, p in model.named_parameters()}
    plist = [p for g in opt.param_groups for p in g["params"]]

    sched = phase_schedule(cfg)
    if not sched:
        raise SystemExit("all phase token budgets are zero")
    total_steps = sched[-1][2]
    tps = cfg["micro_batch"] * cfg["grad_accum"] * cfg["seq_len"]
    cache = ShardCache(5)
    pdata = {p: PhaseData(data_dir, p, cfg["seq_len"], cache) for p, _, _ in sched}
    for p in (1, 2, 3):  # rehearsal sources for phase 4
        if 4 in pdata and cfg["rehearsal"] > 0 and p not in pdata and (data_dir / f"phase{p}").exists():
            pdata[p] = PhaseData(data_dir, p, cfg["seq_len"], cache)
    streams = {str(p): Stream(d, f"p{p}", cfg["seed"], cfg["phase_loss"][str(p)]) for p, d in pdata.items()}
    reh = [p for p in (1, 2, 3) if p in pdata] if 4 in pdata and cfg["rehearsal"] > 0 else []
    for p in reh:
        streams[f"r{p}"] = Stream(pdata[p], f"r{p}", cfg["seed"], cfg["phase_loss"][str(p)])
    reh_w = np.array([max(1, cfg["phase_tokens"][str(p)]) for p in reh], dtype=np.float64)
    reh_w = reh_w / reh_w.sum() if len(reh) else reh_w
    f2k = model.emb.full2kept.cpu()

    step, tokens_seen = 0, 0
    if resume is not None:
        load_opt_state(opt, plist, names, resume, device)
        release_cpu_memory()
        mem_report("optimizer state", device)
        for k, s in meta["streams"].items():
            streams[k].load(s)
        step, tokens_seen = meta["step"] + 1, meta["tokens"]
        torch.set_rng_state(resume.get("rng/cpu"))
        if device.type == "mps" and "rng/mps" in resume.header:
            torch.mps.set_rng_state(resume.get("rng/mps"))
        del resume
        truncate_jsonl(out / "metrics.jsonl", meta["step"])
        truncate_jsonl(out / "samples.jsonl", meta["step"])

    report = Reporter(out, cfg["name"], enabled=cfg["report"], interval=cfg["report_interval"])
    report({"event": "start", "steps_total": total_steps, "device": str(device), "resumed_step": step,
            "args": {"lr": cfg["lr"], "warmup": cfg["warmup"], "tokens": sum(cfg["phase_tokens"].values()), "base": cfg["base"],
                     "seq_len": cfg["seq_len"], "batch_tokens": tps, "phase_tokens": cfg["phase_tokens"], "phase_loss": cfg["phase_loss"],
                     "rehearsal": cfg["rehearsal"], "packing": cfg["packing"], "amp": cfg["amp"], "n_keep": int(len(keep_ids))},
            "counts": {f"phase{p}": {"val": d.total} for p, d in pdata.items()}})
    log(f"device={device} amp={cfg['amp']} steps={total_steps} tokens/step={tps} keep={len(keep_ids)} start_step={step}")

    stop = StopFlag()
    stop.install()
    holdout = {p: d.holdout_windows(cfg["eval_seqs"], cfg["phase_loss"][str(p)]) for p, d in pdata.items()}
    doc_mask = cfg["packing"] == "docmask"
    prompts = DEFAULT_PROMPTS
    if cfg.get("prompts_file"):
        prompts = tuple(json.loads(Path(cfg["prompts_file"]).read_text()))

    def to_dev(batch):
        inp, pos, attn, tgt = batch
        return (inp.to(device), pos.to(device), attn.to(device) if attn is not None else None, tgt.to(device))

    def phase_at(s):
        for p, a, b in sched:
            if a <= s < b:
                return p
        return sched[-1][0]

    def save(reason):
        t0 = time.time()
        ts = [(f"param/{names[id(p)]}", p, "float32") for p in plist]
        scalars = {}
        for p in plist:  # optimizer state in its in-memory dtype: exact resume
            for k, v in opt.state[p].items():
                if torch.is_tensor(v) and v.numel() > 1:
                    ts.append((f"opt/{k}/{names[id(p)]}", v, _DT_NAME[v.dtype]))
                else:
                    scalars.setdefault(names[id(p)], {})[k] = float(v) if torch.is_tensor(v) else v
        ts.append(("rng/cpu", torch.get_rng_state(), "uint8"))
        if device.type == "mps":
            ts.append(("rng/mps", torch.mps.get_rng_state(), "uint8"))
        meta = {"step": step, "tokens": tokens_seen, "opt_steps": step + 1, "phase": phase_at(step), "streams": {k: v.state() for k, v in streams.items()},
                "manifest_sha256": cfg["manifest_sha256"], "frozen_crc": model.emb.frozen_checksum(), "format": FORMAT, "reason": reason, "time": time.time(),
                "optimizer": cfg.get("optimizer", "adamw"), "opt_scalars": scalars, "base": cfg["base"]}
        p = write_checkpoint(out / "ckpt", step, ts, meta, keep_ids, keep=cfg["keep_ckpts"])
        release_cpu_memory()  # the per-tensor .cpu() staging copies
        log(f"checkpoint {p.name} ({reason}) in {time.time() - t0:.1f}s")

    def evaluate():
        model.eval()
        res = {}
        with torch.no_grad():
            for p, ws in holdout.items():
                if not ws:
                    continue
                tot = n = 0.0
                for i in range(0, len(ws), cfg["micro_batch"]):
                    inp, pos, attn, tgt = to_dev(collate(ws[i : i + cfg["micro_batch"]], f2k, doc_mask))
                    with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                        tot += float(model.loss_sum(inp, pos, attn, tgt))
                    n += int((tgt >= 0).sum())
                res[f"phase{p}"] = tot / max(1, n)
        model.train()
        return res

    def do_eval(with_samples: bool):
        ev = evaluate()
        cur = f"phase{phase_at(step)}"
        rec = {"step": step, "phase": phase_at(step), "tokens": tokens_seen, "val": ev.get(cur, next(iter(ev.values()), None)), "source_val": ev}
        if with_samples and tok is not None:
            s = sample_replies(model, tok, prompts, device, amp_dtype, cfg["eot_id"], max_new=cfg["max_new_tokens"], seed=_seed_int(cfg["seed"], "sample", step) % (2**63))
            with (out / "samples.jsonl").open("a") as f:
                f.write(json.dumps({"step": step, "t": time.time(), "samples": s}) + "\n")
            rec["samples"] = s
            for x in s:
                log(f"  sample: {x['prompt']!r} -> {x['reply']!r}")
        report(rec)
        log(f"eval step {step}: " + " ".join(f"{k}={v:.4f}" for k, v in ev.items()))
        return rec

    last_ckpt = time.monotonic()
    t_log, tok_log, loss_acc, n_acc = time.monotonic(), 0, 0.0, 0
    peak_mem = 0
    fp_peak = 0  # max phys_footprint sampled during training (load-time spikes excluded)
    fp_limit = cfg.get("max_footprint_gb", 0) * 1e9
    stopped = None

    def sample_footprint():
        nonlocal fp_peak
        cur, _ = phys_footprint()
        fp_peak = max(fp_peak, cur)
        return cur
    steps_this_run = 0
    while step < total_steps:
        phase = phase_at(step)
        lr = lr_at(step, total_steps, cfg["lr"], cfg["warmup"])
        for g in opt.param_groups:
            g["lr"] = lr
        micro = []
        for m in range(cfg["grad_accum"]):
            ws = []
            for b in range(cfg["micro_batch"]):
                key = str(phase)
                if phase == 4 and reh:
                    r = np.random.default_rng(_seed_int(cfg["seed"], "reh", step, m, b))
                    if r.random() < cfg["rehearsal"]:
                        key = f"r{reh[int(r.choice(len(reh), p=reh_w))]}"
                ws.append(streams[key].next())
            micro.append(collate(ws, f2k, doc_mask))
        n_tgt = sum(int((mb[3] >= 0).sum()) for mb in micro)
        step_loss = 0.0
        for mb in micro:
            inp, pos, attn, tgt = to_dev(mb)
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                ls = model.loss_sum(inp, pos, attn, tgt)
            if steps_this_run == 0 and mb is micro[0]:
                mem_report("first forward", device)
            (ls / max(1, n_tgt)).backward()
            if steps_this_run == 0 and mb is micro[0]:
                mem_report("first backward", device)
            step_loss += float(ls.detach())
            del ls, inp, pos, attn, tgt
            peak_mem = max(peak_mem, mem_bytes(device))
            sample_footprint()
            if device.type == "mps":
                torch.mps.empty_cache()  # return backward's transient blocks before the next micro-batch
        micro = None
        gn = float(torch.nn.utils.clip_grad_norm_(plist, cfg["grad_clip"]))
        opt.step()
        peak_mem = max(peak_mem, mem_bytes(device))
        sample_footprint()
        opt.zero_grad(set_to_none=True)
        if device.type == "mps":
            torch.mps.empty_cache()  # ~free with 30+ s steps; keeps the cached-block pool from creeping up
        fp_now = sample_footprint()
        tokens_seen += tps
        tok_log += tps
        loss_acc += step_loss / max(1, n_tgt)
        n_acc += 1
        steps_this_run += 1

        if (step + 1) % cfg["log_every"] == 0 or step == total_steps - 1:
            if device.type == "mps":
                torch.mps.synchronize()
            dt = time.monotonic() - t_log
            tok_s = tok_log / max(dt, 1e-9)
            rec = {"step": step, "phase": phase, "tokens": tokens_seen, "loss": loss_acc / n_acc, "lr": lr, "tok_s": tok_s, "grad_norm": gn,
                   "rss_gb": fp_peak / 1e9, "footprint_gb": fp_now / 1e9, "mps_gb": peak_mem / 1e9, "steps_total": total_steps, "eta_s": (total_steps - step - 1) * tps / max(tok_s, 1e-9)}
            report(rec)
            log(f"step {step}/{total_steps} p{phase} loss {rec['loss']:.4f} lr {lr:.2e} {tok_s:,.0f} tok/s gn {gn:.2f} footprint {fp_now / 1e9:.2f} GB (peak {fp_peak / 1e9:.2f}, mps {peak_mem / 1e9:.2f})")
            t_log, tok_log, loss_acc, n_acc = time.monotonic(), 0, 0.0, 0
        sample_now = cfg["sample_every"] > 0 and (step + 1) % cfg["sample_every"] == 0
        if (cfg["eval_every"] > 0 and (step + 1) % cfg["eval_every"] == 0) or sample_now:
            do_eval(sample_now)
            release_cpu_memory()
            t_log = time.monotonic()  # keep eval time out of tok/s

        if fp_limit and fp_now > fp_limit and not stop.reason:
            stop.reason = "footprint"
            log(f"MEMORY GUARD: phys_footprint {fp_now / 1e9:.2f} GB > --max-footprint-gb {fp_limit / 1e9:.1f}; "
                "checkpointing and exiting 0 instead of letting macOS swap. Lower --micro-batch/--mps-limit-gb before resuming.")
        if stop.reason or (cfg.get("stop_after_steps") and steps_this_run >= cfg["stop_after_steps"]):
            stopped = stop.reason or "stop_after_steps"
            save(stopped)
            break
        if time.monotonic() - last_ckpt >= cfg["ckpt_minutes"] * 60:
            save("periodic")
            last_ckpt = time.monotonic()
            t_log = time.monotonic()
        step += 1

    if stopped:
        report({"event": "pause", "reason": stopped, "step": step})
        log(f"stopped ({stopped}) after step {step}; resume with --resume")
        return {"stopped": stopped, "step": step, "peak_mem": peak_mem, "peak_footprint": fp_peak}
    step = total_steps - 1
    save("final")
    rec = do_eval(True)
    report({"event": "done", "step": step, "val": rec["val"], "source_val": rec["source_val"], "samples": rec.get("samples", [])})
    export_hf(model, out / "export", cfg, keep_ids, tok, dtype=cfg["export_dtype"], step=step)
    return {"done": True, "step": step, "peak_mem": peak_mem, "peak_footprint": fp_peak}


# ----------------------------------------------------------------------------- fake data (tests / benchmark)


def write_fake_data(root: Path, vocab: int = 151643, eot_id: int = EOT_ID, shards_per_phase: int = 2, tokens_per_shard: int = 50_000, seed: int = 0, n_rows: int | None = None):
    """Zipf-distributed fake corpus in the real shard layout: docs of
    'user ... assistant ...' with mask=1 on the assistant part, eot-terminated."""
    root = Path(root)
    rng = np.random.default_rng(seed)
    ranks = rng.permutation(vocab)
    # Zipf over a ~30k active vocabulary, like real chat text (keep set ~30k).
    zipf = 1.0 / np.arange(1, vocab + 1) ** 1.1
    zipf[min(vocab, 30_000):] = 0
    zipf /= zipf.sum()
    counts = np.zeros(n_rows or (eot_id + 22 if eot_id >= vocab else vocab), dtype=np.int64)
    for p in PHASES:
        d = root / f"phase{p}"
        d.mkdir(parents=True, exist_ok=True)
        for s in range(shards_per_phase):
            toks, mask, starts = [], [], []
            n = 0
            while n < tokens_per_shard:
                L = int(rng.integers(20, 400))
                ids = ranks[rng.choice(vocab, size=L, p=zipf)]
                ids[-1] = eot_id
                split = int(rng.integers(2, L - 1))
                m = np.zeros(L, dtype=np.uint8)
                m[split:] = 1
                starts.append(n)
                toks.append(ids)
                mask.append(m)
                n += L
            t = np.concatenate(toks).astype(np.uint32)
            np.savez(d / f"shard_{s:04d}.npz", tokens=t, mask=np.concatenate(mask), doc_starts=np.array(starts, dtype=np.int64))
            np.add.at(counts, t.astype(np.int64), 1)
    np.save(root / "vocab_counts.npy", counts)
    (root / "manifest.json").write_text(json.dumps({"fake": True, "seed": seed, "shards_per_phase": shards_per_phase}))
    return root


# ----------------------------------------------------------------------------- cli


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", help="DATA dir (phase1..4/, vocab_counts.npy, manifest.json)")
    ap.add_argument("--out", required=True, help="run dir: config.json, metrics.jsonl, samples.jsonl, ckpt/, export/")
    ap.add_argument("--name", default="booper-u1", help="run name on the /runs dashboard")
    ap.add_argument("--base", default=BASE_MODEL)
    ap.add_argument("--init-config", default=None, help="random-init from this HF config dir instead of --base (tests)")
    ap.add_argument("--tokenizer", default=None, help="tokenizer path (default: --base)")
    ap.add_argument("--eot-id", type=int, default=EOT_ID)
    for p, d in zip(PHASES, ("1e8", "6e7", "3e7", "3e7")):  # ~220M tokens = ~3 days at ~890 tok/s
        ap.add_argument(f"--p{p}-tokens", default=d, help=f"phase {p} token budget (default {d})")
    ap.add_argument("--loss-on", default="all,all,all,assistant", help="per-phase loss targets, 4 x all|assistant")
    ap.add_argument("--rehearsal", type=float, default=0.1, help="fraction of phase-4 sequences drawn from phases 1-3")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--packing", choices=("docmask", "plain"), default="docmask")
    # micro 1 x accum 32: ~same tok/s as larger micro-batches on the M2 Pro, least memory.
    # On --resume these two may change as long as their product (tokens/step) doesn't.
    ap.add_argument("--micro-batch", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=32)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ce-chunk", type=int, default=512, help="rows of (rows x n_keep) logits materialised at once")
    ap.add_argument("--keep-coverage", type=float, default=0.9999)
    # Measured on the M2 Pro (torch 2.15): fp32 ~890 tok/s vs bf16 autocast ~560
    # and fp16 ~770 at micro-batch 4, so plain fp32 is both fastest and safest.
    ap.add_argument("--amp", choices=("none", "bf16"), default="none", help="none = fp32 (default); fp16 is not offered (no grad scaler)")
    ap.add_argument("--no-grad-checkpointing", dest="grad_checkpointing", action="store_false")
    # Measured on the M2 Pro, real data, micro-batch 1, keep 51,904 (phys_footprint peak):
    #   adamw      needs an MPS cap >9 GB -> footprint ~10.3 GB (over the 10 GB budget)
    #   adamw-bf16 cap 8 GB -> footprint ~8.5 GB, ~655 tok/s   <- default
    #   adafactor  uncapped -> footprint 6.7 GB, ~690 tok/s (no momentum; quality cost)
    ap.add_argument("--optimizer", choices=("adamw-bf16", "adamw", "adafactor"), default="adamw-bf16",
                    help="adamw-bf16: AdamW with fp32 weights, bf16 moments (default); adamw: torch AdamW, fp32 moments "
                         "(+1.6 GB); adafactor: factored 2nd moment, no momentum (-1.6 GB). adamw<->adamw-bf16 may switch on --resume")
    ap.add_argument("--mps-limit-gb", type=float, default=8.0, help="hard cap for the MPS allocator (0 = torch default)")
    ap.add_argument("--max-footprint-gb", type=float, default=10.0,
                    help="if the process phys_footprint exceeds this at a step boundary: checkpoint, exit 0 (0 = off)")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--ckpt-minutes", type=float, default=20.0)
    ap.add_argument("--keep-ckpts", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-seqs", type=int, default=32, help="held-out sequences per phase per eval")
    ap.add_argument("--sample-every", type=int, default=2000)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--prompts-file", default=None, help="JSON list of sample prompts")
    ap.add_argument("--no-report", dest="report", action="store_false", help="don't POST to $BABBLE_RUNS_URL")
    ap.add_argument("--report-interval", type=float, default=300.0, help="min seconds between train-loss POSTs")
    ap.add_argument("--resume", action="store_true", help="continue from the latest checkpoint (fresh start if none)")
    ap.add_argument("--stop-after-steps", type=int, default=0, help="checkpoint and exit after N steps this invocation")
    ap.add_argument("--export", default=None, metavar="OUT", help="export the latest checkpoint as an HF model and exit")
    ap.add_argument("--export-dtype", choices=("bfloat16", "float32"), default="bfloat16")
    ap.add_argument("--make-fake-data", default=None, metavar="DIR", help="write a fake corpus to DIR and exit")
    return ap


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.make_fake_data:
        write_fake_data(Path(args.make_fake_data), shards_per_phase=4, tokens_per_shard=400_000)
        return 0
    if not args.export and not args.data:
        raise SystemExit("--data is required for training")
    res = run(args)
    log(json.dumps(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
