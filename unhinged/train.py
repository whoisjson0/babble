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
    skipped automatically. Checkpoints hold fp32 trainable weights and bf16
    Adam moments (~2.9 GB each); the frozen embedding tail is rebuilt from the
    base model and verified by checksum. SIGTERM/SIGINT -> checkpoint at the
    next optimizer-step boundary, then exit 0. A second signal aborts.

Measured on the M2 Pro (torch 2.15, transformers 5.27, fake shards, defaults:
fp32, micro-batch 2 x accum 16 x 1024 = 32768 tokens/step, activation
checkpointing): ~870 tok/s (~38 s/step), MPS driver peak 8.7 GB, process peak
footprint 9.35 GB, checkpoint 2.9 GB written in ~9-16 s. bf16 autocast was
slower (~560 tok/s) on this GPU, so it is off by default.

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

# MPS caching-allocator limits (ratios of the GPU's recommended working set,
# ~11.4 GB on a 16 GB M2 Pro). Without them the cache grows to ~11 GB driver /
# 12 GB process footprint although live tensors are ~7.5 GB; with them the
# allocator frees cached blocks early and hard-caps at ~9.7 GB. Must be set
# before the first MPS allocation; an explicit environment value wins.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.85")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.7")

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
    "max_new_tokens",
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
        self.register_buffer("frozen", full_weight.detach().to(torch.bfloat16).clone(), persistent=False)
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


class ShardCache:
    def __init__(self, size: int = 5):
        self.size, self.d = size, {}

    def get(self, path: Path):
        key = str(path)
        if key not in self.d:
            if len(self.d) >= self.size:
                self.d.pop(next(iter(self.d)))
            with np.load(path) as z:
                self.d[key] = (np.asarray(z["tokens"]), np.asarray(z["mask"]), np.asarray(z["doc_starts"], dtype=np.int64))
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


def read_checkpoint(path: Path):
    meta = json.loads((path / "meta.json").read_text())
    out = {}
    crc = 0
    with open(path / "state.bin", "rb") as f:
        if f.read(8) != CKPT_MAGIC:
            raise ValueError("bad magic")
        hlen = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(hlen))
        for h in header:
            buf = bytearray(h["nbytes"])
            if f.readinto(buf) != h["nbytes"]:
                raise ValueError(f"truncated at {h['name']}")
            crc = zlib.crc32(buf, crc)
            out[h["name"]] = torch.frombuffer(buf, dtype=torch.uint8).view(_DT[h["dtype"]]).reshape(h["shape"]) if h["nbytes"] else torch.empty(h["shape"], dtype=_DT[h["dtype"]])
        if f.read(1):
            raise ValueError("trailing bytes")
    if crc != meta["payload_crc32"]:
        raise ValueError("payload crc mismatch")
    keep_ids = np.load(path / "keep_ids.npy")
    return meta, out, keep_ids


def load_latest(ckpt_root: Path):
    for p in reversed(list_checkpoints(ckpt_root)):
        try:
            meta, tensors, keep_ids = read_checkpoint(p)
            return p, meta, tensors, keep_ids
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
    kw = dict(dtype=torch.float32, attn_implementation="sdpa")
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
    kw = dict(lr=cfg["lr"], betas=(0.9, 0.95), eps=1e-8)
    if device.type == "mps":
        try:
            return torch.optim.AdamW(groups, fused=True, **kw)
        except Exception as e:
            log(f"fused AdamW unavailable on mps ({e}); using foreach")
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

    tok = tokenizer if tokenizer is not None else default_tokenizer(cfg)
    resume = load_latest(out / "ckpt") if (args.resume or args.export) else None
    if resume is not None:
        ck_path, meta, tensors, keep_ids = resume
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
    model = Booper(causal, keep_ids, ce_chunk=cfg.get("ce_chunk", 1024))
    del causal
    if resume is not None:
        if meta["frozen_crc"] != model.emb.frozen_checksum():
            raise SystemExit("frozen embedding table differs from the checkpoint's (different base model?)")
        params = dict(model.named_parameters())
        for n, p in params.items():
            p.data.copy_(tensors[f"param/{n}"])
    model.to(device)
    import gc

    gc.collect()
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
        st = {}
        for i, p in enumerate(plist):
            n = names[id(p)]
            st[i] = {"step": torch.tensor(float(meta["opt_steps"])), "exp_avg": tensors[f"exp_avg/{n}"], "exp_avg_sq": tensors[f"exp_avg_sq/{n}"]}
        opt.load_state_dict({"state": st, "param_groups": opt.state_dict()["param_groups"]})
        for k, s in meta["streams"].items():
            streams[k].load(s)
        step, tokens_seen = meta["step"] + 1, meta["tokens"]
        torch.set_rng_state(tensors["rng/cpu"])
        if device.type == "mps" and "rng/mps" in tensors:
            torch.mps.set_rng_state(tensors["rng/mps"])
        del tensors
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
        md = cfg["moments_dtype"]
        for p in plist:
            s = opt.state[p]
            ts.append((f"exp_avg/{names[id(p)]}", s["exp_avg"], md))
            ts.append((f"exp_avg_sq/{names[id(p)]}", s["exp_avg_sq"], md))
        ts.append(("rng/cpu", torch.get_rng_state(), "uint8"))
        if device.type == "mps":
            ts.append(("rng/mps", torch.mps.get_rng_state(), "uint8"))
        meta = {"step": step, "tokens": tokens_seen, "opt_steps": step + 1, "phase": phase_at(step), "streams": {k: v.state() for k, v in streams.items()},
                "manifest_sha256": cfg["manifest_sha256"], "frozen_crc": model.emb.frozen_checksum(), "format": FORMAT, "reason": reason, "time": time.time(),
                "moments_dtype": md, "base": cfg["base"]}
        p = write_checkpoint(out / "ckpt", step, ts, meta, keep_ids, keep=cfg["keep_ckpts"])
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
    stopped = None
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
            (ls / max(1, n_tgt)).backward()
            step_loss += float(ls.detach())
            peak_mem = max(peak_mem, mem_bytes(device))
        gn = float(torch.nn.utils.clip_grad_norm_(plist, cfg["grad_clip"]))
        opt.step()
        opt.zero_grad(set_to_none=True)
        peak_mem = max(peak_mem, mem_bytes(device))
        if device.type == "mps":
            torch.mps.empty_cache()  # ~free with 30+ s steps; keeps the cached-block pool from creeping up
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
                   "rss_gb": peak_mem / 1e9, "steps_total": total_steps, "eta_s": (total_steps - step - 1) * tps / max(tok_s, 1e-9)}
            report(rec)
            log(f"step {step}/{total_steps} p{phase} loss {rec['loss']:.4f} lr {lr:.2e} {tok_s:,.0f} tok/s gn {gn:.2f} mem {peak_mem / 1e9:.2f} GB")
            t_log, tok_log, loss_acc, n_acc = time.monotonic(), 0, 0.0, 0
        sample_now = cfg["sample_every"] > 0 and (step + 1) % cfg["sample_every"] == 0
        if (cfg["eval_every"] > 0 and (step + 1) % cfg["eval_every"] == 0) or sample_now:
            do_eval(sample_now)
            t_log = time.monotonic()  # keep eval time out of tok/s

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
        return {"stopped": stopped, "step": step, "peak_mem": peak_mem}
    step = total_steps - 1
    save("final")
    rec = do_eval(True)
    report({"event": "done", "step": step, "val": rec["val"], "source_val": rec["source_val"], "samples": rec.get("samples", [])})
    export_hf(model, out / "export", cfg, keep_ids, tok, dtype=cfg["export_dtype"], step=step)
    return {"done": True, "step": step, "peak_mem": peak_mem}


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
    # micro 2 x accum 16: same ~870 tok/s as micro 4/8 on the M2 Pro, ~2 GB less memory.
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ce-chunk", type=int, default=1024, help="rows of (rows x n_keep) logits materialised at once")
    ap.add_argument("--keep-coverage", type=float, default=0.9999)
    # Measured on the M2 Pro (torch 2.15): fp32 ~890 tok/s vs bf16 autocast ~560
    # and fp16 ~770 at micro-batch 4, so plain fp32 is both fastest and safest.
    ap.add_argument("--amp", choices=("none", "bf16"), default="none", help="none = fp32 (default); fp16 is not offered (no grad scaler)")
    ap.add_argument("--no-grad-checkpointing", dest="grad_checkpointing", action="store_false")
    ap.add_argument("--moments-dtype", choices=("bfloat16", "float32"), default="bfloat16", help="Adam moment precision inside checkpoints")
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
