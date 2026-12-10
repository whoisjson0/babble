"""unhinged/train.py on CPU: tiny random Qwen2 + fake shards, no network."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from unhinged import train as U  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
VOCAB, EOT, ROWS = 600, 600, 640
SPECIALS = list(range(600, 612))


def tiny_config():
    return transformers.Qwen2Config(
        vocab_size=ROWS, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
        num_key_value_heads=2, max_position_embeddings=256, tie_word_embeddings=True,
    )


def factory(cfg):
    torch.manual_seed(cfg["seed"])
    return transformers.AutoModelForCausalLM.from_config(tiny_config(), dtype=torch.float32, attn_implementation="sdpa")


class FakeTok:
    added_tokens_decoder = {i: None for i in SPECIALS}
    all_special_ids = [EOT]

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 500 for c in text]

    def decode(self, ids, **kw):
        return "".join(chr(97 + i % 26) for i in ids)

    def save_pretrained(self, out):
        Path(out, "tokenizer_fake.json").write_text("{}")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    return U.write_fake_data(d, vocab=VOCAB, eot_id=EOT, shards_per_phase=2, tokens_per_shard=6000, n_rows=ROWS)


def args_for(data, out, *extra):
    return U.build_parser().parse_args([
        "--data", str(data), "--out", str(out), "--device", "cpu", "--amp", "none", "--eot-id", str(EOT),
        "--seq-len", "64", "--micro-batch", "2", "--grad-accum", "2", "--warmup", "3", "--lr", "1e-3",
        "--p1-tokens", "1024", "--p2-tokens", "512", "--p3-tokens", "512", "--p4-tokens", "1024",
        "--eval-every", "4", "--eval-seqs", "2", "--sample-every", "6", "--max-new-tokens", "5",
        "--no-report", "--log-every", "1", "--keep-coverage", "0.97", *extra,
    ])


def run(data, out, *extra):
    return U.run(args_for(data, out, *extra), model_factory=factory, tokenizer=FakeTok())


# ---------------------------------------------------------------- units


def test_keep_ids_coverage_specials_multiple_of_64():
    rng = np.random.default_rng(0)
    counts = (1e6 / np.arange(1, 5001) ** 1.2).astype(np.int64)[rng.permutation(5000)]
    keep = U.build_keep_ids(counts, [4990, 4999, 7000], n_rows=6000)
    assert len(keep) % 64 == 0 and np.all(np.diff(keep) > 0)
    assert {4990, 4999} <= set(keep.tolist()) and 7000 not in keep
    assert counts[keep[keep < 5000]].sum() >= 0.9999 * counts.sum()
    # minimal: dropping the padding would lose coverage or specials
    assert len(keep) < 5000


def test_kept_embedding_is_tied_and_tail_frozen():
    full = torch.randn(ROWS, 8)
    keep = np.array([0, 3, 5, 600])
    emb = U.KeptEmbedding(full, keep)
    ids = torch.tensor([[0, 1, 5, 600]])
    out = emb(ids)
    assert torch.allclose(out[0, 0], full[0]) and torch.allclose(out[0, 2], full[5])
    assert torch.allclose(out[0, 1], full[1].bfloat16().float())  # tail row: frozen bf16 table
    loss = out.sum() + U.head_loss_sum(torch.randn(3, 8), emb.kept, torch.tensor([0, 1, 3]))
    loss.backward()
    assert emb.kept.grad is not None and emb.kept.grad.shape == (4, 8)
    assert [n for n, p in emb.named_parameters()] == ["kept"]
    assert torch.equal(emb.full_weight()[keep], emb.kept.detach())


def test_head_loss_chunked_matches_full():
    h, w = torch.randn(50, 16), torch.randn(30, 16)
    t = torch.randint(0, 30, (50,))
    ref = torch.nn.functional.cross_entropy(h @ w.t(), t, reduction="sum")
    assert torch.allclose(U.head_loss_sum(h, w, t, chunk=7), ref, atol=1e-4)


def test_lr_schedule():
    assert U.lr_at(0, 1000, 5e-5, 500) == pytest.approx(1e-7)
    assert U.lr_at(499, 1000, 5e-5, 500) == pytest.approx(5e-5)
    assert U.lr_at(1000, 1000, 5e-5, 500) == pytest.approx(5e-6)
    assert U.lr_at(750, 1000, 5e-5, 500) == pytest.approx(5e-5 * 0.55)


def test_collate_targets_and_doc_mask():
    toks = np.array([10, 11, EOT, 20, 21, 22, EOT, 30, 31], dtype=np.uint32)
    mask = np.array([0, 1, 1, 0, 0, 0, 1, 0, 1], dtype=np.uint8)
    ds = np.array([0, 3, 7])
    f2k = torch.full((ROWS,), -1, dtype=torch.long)
    for i, k in enumerate([10, 11, 20, 22, 30, 31, EOT]):  # 21 is not kept
        f2k[k] = i
    w = U.make_window(toks, mask, ds, 1, 8, "all")
    inp, pos, attn, tgt = U.collate([w], f2k, doc_mask=True)
    assert inp[0].tolist() == [11, EOT, 20, 21, 22, EOT, 30]
    assert pos[0].tolist() == [0, 1, 0, 1, 2, 3, 0]
    # targets: 11->EOT ok, EOT->20 crosses docs, 20->21 not kept, 21->22, 22->EOT, EOT->30 crosses, 30->31
    assert (tgt[0] >= 0).tolist() == [True, False, False, True, True, False, True]
    a = attn[0, 0]
    assert a[3, 2] and not a[3, 1] and not a[2, 3] and a[6, 6] and not a[6, 5]
    w2 = U.make_window(toks, mask, ds, 1, 8, "assistant")
    _, _, _, t2 = U.collate([w2], f2k, doc_mask=True)
    assert (t2[0] >= 0).tolist() == [True, False, False, False, True, False, True]
    _, pos3, attn3, t3 = U.collate([w], f2k, doc_mask=False)
    assert attn3 is None and pos3[0].tolist() == list(range(7)) and int((t3 >= 0).sum()) == 6


def test_doc_isolation_in_model():
    model = U.Booper(factory({"seed": 0}), np.arange(ROWS)).eval()
    a = np.array([5, 6, 7, EOT], dtype=np.uint32)
    b = np.array([40, 41, 42, 43, EOT], dtype=np.uint32)
    toks = np.concatenate([a, b])
    w = U.make_window(toks, np.zeros(len(toks), np.uint8), np.array([0, 4]), 0, len(toks), "all")
    inp, pos, attn, _ = U.collate([w], model.emb.full2kept, doc_mask=True)
    with torch.no_grad():
        h_packed = model.hidden(inp, pos, attn)[0, 4:]
        h_alone = model.hidden(torch.tensor([[40, 41, 42, 43]]))[0]
    assert torch.allclose(h_packed, h_alone, atol=1e-5)


def test_holdout_is_hash_chosen_disjoint_and_stable(data):
    cache = U.ShardCache()
    d1 = U.PhaseData(data, 1, 64, cache)
    d2 = U.PhaseData(data, 1, 64, cache)
    assert [s.train_start for s in d1.shards] == [s.train_start for s in d2.shards]
    held = sum(s.train_start for s in d1.shards)
    assert held >= max(0.005 * d1.total, 65)
    assert sum(1 for s in d1.shards if s.train_start > 0) == 1
    for sh in d1.shards:
        assert all(st >= sh.train_start for st in d1.train_starts(sh))
    assert len(d1.holdout_windows(4, "all")) >= 1


def test_stream_resume_state(data):
    cache = U.ShardCache()
    d = U.PhaseData(data, 2, 64, cache)
    s1 = U.Stream(d, "p2", 7, "all")
    for _ in range(30):
        s1.next()
    st = json.loads(json.dumps(s1.state()))
    s2 = U.Stream(d, "p2", 7, "all")
    s2.load(st)
    for _ in range(200):  # crosses shards and epochs
        assert np.array_equal(s1.next().tokens, s2.next().tokens)


def test_public_record_is_numeric_only():
    rec = {"run": "booper-u1", "t": 1.0, "step": 3, "loss": 2.5, "val": 2.4, "samples": [{"prompt": "p", "reply": "r"}],
           "source_val": {"phase1": 2.0}, "args": {"base": "x"}, "event": "start", "reason": "SIGTERM", "lr": 1e-5, "tok_s": 99.0}
    pub = U.public_record(rec)
    assert pub == {"run": "booper-u1", "t": 1.0, "step": 3, "loss": 2.5, "val": 2.4, "lr": 1e-5, "tok_s": 99.0, "source_val": {"phase1": 2.0}, "event": "start"}


def test_reporter_throttles_train_posts(tmp_path, monkeypatch):
    monkeypatch.setenv("BABBLE_RUNS_URL", "http://example.invalid")
    monkeypatch.setenv("BABBLE_RUNS_TOKEN", "x")
    r = U.Reporter(tmp_path, "booper-u1", interval=300, daily_cap=3)
    posted = []
    r._post = posted.append
    for i in range(5):
        r({"step": i, "loss": 1.0})
    r({"step": 5, "val": 1.0, "samples": [{"reply": "secret"}]})
    r({"step": 6, "val": 1.0})
    r({"step": 7, "val": 1.0})
    assert [p["step"] for p in posted] == [0, 5, 6]  # throttled, then daily cap
    assert "samples" not in posted[1]
    assert len((tmp_path / "metrics.jsonl").read_text().splitlines()) == 8


def test_checkpoint_atomic_retention_and_corruption(tmp_path):
    root = tmp_path / "ckpt"
    keep = np.arange(64)
    for step in (1, 2, 3):
        U.write_checkpoint(root, step, [("a", torch.full((3,), float(step)), "float32"), ("m", torch.ones(2), "bfloat16")], {"step": step}, keep)
    assert [p.name for p in U.list_checkpoints(root)] == ["step_00000002", "step_00000003"]
    (root / "step_00000009.tmp").mkdir()  # an interrupted write is ignored
    meta, t, k = U.read_checkpoint(U.load_latest(root).path)
    assert meta["step"] == 3 and torch.equal(t["a"], torch.full((3,), 3.0)) and t["m"].dtype == torch.bfloat16
    with open(root / "step_00000003" / "state.bin", "r+b") as f:
        f.seek(-2, 2)
        f.write(b"\xff\xff")
    meta, t, k = U.read_checkpoint(U.load_latest(root).path)
    assert meta["step"] == 2


# ---------------------------------------------------------------- end to end


def test_full_run_curriculum_samples_export(data, tmp_path):
    out = tmp_path / "run"
    res = run(data, out)
    assert res["done"]
    recs = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    train = [r for r in recs if "loss" in r and "val" not in r]
    total = U.phase_schedule(json.loads((out / "config.json").read_text()))[-1][2]
    assert [r["step"] for r in train] == list(range(total))
    assert [r["phase"] for r in train] == [1] * 4 + [2] * 2 + [3] * 2 + [4] * 4
    assert all({"tokens", "loss", "lr", "tok_s"} <= set(r) for r in train)
    assert any("val" in r and "phase4" in r["source_val"] for r in recs)
    assert recs[-1]["event"] == "done"
    samples = [json.loads(x) for x in (out / "samples.jsonl").read_text().splitlines()]
    assert samples and len(samples[0]["samples"]) == 6
    exp = out / "export"
    meta = json.loads((exp / "booper_unhinged.json").read_text())
    assert meta["format"] == "unhinged_v1" and meta["data_manifest_sha256"] == U.sha256_file(data / "manifest.json")
    keep = np.load(exp / "keep_ids.npy")
    assert len(keep) % 64 == 0 and set(SPECIALS) <= set(keep.tolist())
    hf = transformers.AutoModelForCausalLM.from_pretrained(exp)
    assert hf.get_output_embeddings().weight.data_ptr() == hf.get_input_embeddings().weight.data_ptr()
    # export reproduces the trained network on the kept rows
    trained = U.Booper(factory({"seed": 1234}), keep)
    m, t, _ = U.read_checkpoint(U.load_latest(out / "ckpt").path)
    for n, p in trained.named_parameters():
        p.data.copy_(t[f"param/{n}"])
    ids = torch.tensor([[5, 6, 7, 8]])
    with torch.no_grad():
        ref = trained.hidden(ids)[0] @ trained.emb.kept.t()
        got = hf(ids).logits[0].float()[:, torch.as_tensor(keep)]
    assert torch.allclose(got, ref, atol=0.15, rtol=0.05)  # bf16 export


def test_rehearsal_draws_from_earlier_phases(data, tmp_path):
    out = tmp_path / "run"
    U.run(args_for(data, out, "--rehearsal", "0.5", "--sample-every", "0"), model_factory=factory, tokenizer=FakeTok())
    meta = U.load_latest(out / "ckpt").meta
    moved = [k for k, s in meta["streams"].items() if k.startswith("r") and (s["win_pos"] or s["shard_pos"] or s["epoch"])]
    assert moved


@pytest.mark.parametrize("optimizer", ["adamw-bf16", "adafactor", "adamw"])
def test_resume_is_exact(data, tmp_path, optimizer):
    a, b = tmp_path / "a", tmp_path / "b"
    o = ("--sample-every", "0", "--optimizer", optimizer)
    run(data, a, *o)
    r = run(data, b, *o, "--stop-after-steps", "5")
    assert r["stopped"] == "stop_after_steps"
    with pytest.raises(SystemExit):
        run(data, b, *o)  # refuses to clobber a run without --resume
    run(data, b, *o, "--resume", "--stop-after-steps", "4")
    run(data, b, *o, "--resume")
    ma, ta, _ = U.read_checkpoint(U.load_latest(a / "ckpt").path)
    mb, tb, _ = U.read_checkpoint(U.load_latest(b / "ckpt").path)
    assert ma["step"] == mb["step"] and ma["streams"] == mb["streams"]
    for k in ta:
        if k.startswith(("param/", "opt/")):
            assert torch.equal(ta[k], tb[k]), k
    la = [r["loss"] for r in map(json.loads, (a / "metrics.jsonl").read_text().splitlines()) if "loss" in r and "val" not in r]
    lb = [r["loss"] for r in map(json.loads, (b / "metrics.jsonl").read_text().splitlines()) if "loss" in r and "val" not in r]
    assert la == lb


def test_export_cli_from_checkpoint(data, tmp_path):
    out = tmp_path / "run"
    run(data, out, "--sample-every", "0", "--stop-after-steps", "2")
    U.run(U.build_parser().parse_args(["--out", str(out), "--export", str(tmp_path / "exp")]), model_factory=factory, tokenizer=FakeTok())
    assert (tmp_path / "exp" / "keep_ids.npy").exists() and (tmp_path / "exp" / "config.json").exists()


def test_sigterm_checkpoints_and_exits(data, tmp_path):
    cfgdir = tmp_path / "cfg"
    tiny_config().save_pretrained(cfgdir)
    out = tmp_path / "run"
    cmd = [sys.executable, str(ROOT / "unhinged" / "train.py"), "--data", str(data), "--out", str(out), "--init-config", str(cfgdir),
           "--device", "cpu", "--amp", "none", "--eot-id", str(EOT), "--seq-len", "64", "--micro-batch", "2", "--grad-accum", "1",
           "--p1-tokens", "1e7", "--p2-tokens", "0", "--p3-tokens", "0", "--p4-tokens", "0", "--no-report", "--log-every", "1",
           "--eval-every", "0", "--sample-every", "0"]
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    proc = subprocess.Popen(cmd, cwd=tmp_path, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    metrics = out / "metrics.jsonl"
    deadline = time.time() + 120
    while time.time() < deadline and not (metrics.exists() and metrics.read_text().count('"loss"') >= 2):
        assert proc.poll() is None, proc.stdout.read()
        time.sleep(0.2)
    proc.send_signal(signal.SIGTERM)
    outp, _ = proc.communicate(timeout=120)
    assert proc.returncode == 0, outp
    assert "SIGTERM" in outp
    ck = U.list_checkpoints(out / "ckpt")
    assert len(ck) == 1
    meta = json.loads((ck[0] / "meta.json").read_text())
    assert meta["reason"] == "SIGTERM" and (ck[0] / "keep_ids.npy").exists()


def test_adamw_bf16_tracks_torch_adamw():
    torch.manual_seed(0)
    w0 = torch.randn(64, 32)
    x, y = torch.randn(256, 32), torch.randn(256, 64)
    ws = []
    for cls in (U.AdamWBf16, torch.optim.AdamW):
        w = torch.nn.Parameter(w0.clone())
        opt = cls([{"params": [w], "weight_decay": 0.1}], lr=1e-2, betas=(0.9, 0.95), eps=1e-8)
        for _ in range(50):
            ((x @ w.t() - y) ** 2).mean().backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        ws.append(w.detach())
    assert U.AdamWBf16([torch.nn.Parameter(torch.zeros(2, 2))]).state_dict() is not None
    rel = (ws[0] - ws[1]).norm() / (ws[1] - w0).norm()
    assert rel < 0.02, rel


def test_npz_memmap_matches_np_load(tmp_path):
    t = np.arange(1000, dtype=np.uint32)
    m = (t % 3 == 0).astype(np.uint8)
    np.savez(tmp_path / "a.npz", tokens=t, mask=m, doc_starts=np.array([0, 10], dtype=np.int64))
    np.savez_compressed(tmp_path / "b.npz", tokens=t, mask=m, doc_starts=np.array([0, 10], dtype=np.int64))
    for name in ("a.npz", "b.npz"):
        for key, ref in (("tokens", t), ("mask", m)):
            got = U.npz_memmap(tmp_path / name, key)
            assert got.dtype == ref.dtype and np.array_equal(got, ref)
    assert isinstance(U.npz_memmap(tmp_path / "a.npz", "tokens"), np.memmap)


def test_phys_footprint_reports_bytes():
    cur, peak = U.phys_footprint()
    assert 10e6 < cur <= peak * 1.01 + 1


def test_footprint_guard_checkpoints_and_stops(data, tmp_path):
    out = tmp_path / "run"
    r = run(data, out, "--sample-every", "0", "--max-footprint-gb", "0.001")
    assert r["stopped"] == "footprint" and r["step"] == 0
    meta = U.load_latest(out / "ckpt").meta
    assert meta["reason"] == "footprint" and meta["optimizer"] == "adamw-bf16"
    run(data, out, "--sample-every", "0", "--resume", "--max-footprint-gb", "0", "--stop-after-steps", "2")
    assert U.load_latest(out / "ckpt").meta["step"] == 2


def test_checkpoint_has_bf16_moments(data, tmp_path):
    out = tmp_path / "run"
    run(data, out, "--sample-every", "0", "--stop-after-steps", "2", "--optimizer", "adamw-bf16")
    r = U.load_latest(out / "ckpt")
    moments = [n for n in r.names() if n.startswith("opt/exp_avg")]
    assert moments and all(r.header[n]["dtype"] == "bfloat16" for n in moments)
    assert all(r.header[n]["dtype"] == "float32" for n in r.names() if n.startswith("param/"))


def test_resumes_first_format_checkpoint(data, tmp_path):
    """Checkpoints from d78be11 stored bf16 moments as exp_avg/<name>, exp_avg_sq/<name>."""
    out = tmp_path / "run"
    run(data, out, "--sample-every", "0", "--stop-after-steps", "3")
    r = U.load_latest(out / "ckpt")
    meta = dict(r.meta)
    ts = []
    for n in r.names():
        t = r.get(n)
        if n.startswith("opt/exp_avg"):
            k, pn = n[4:].split("/", 1)
            ts.append((f"{k}/{pn}", t.to(torch.bfloat16), "bfloat16"))
        elif not n.startswith("opt/"):
            ts.append((n, t, U._DT_NAME[t.dtype]))
    meta.pop("opt_scalars")
    meta.pop("optimizer")
    meta = {k: v for k, v in meta.items() if not k.startswith("payload") and k != "header_bytes"}
    meta["opt_steps"] = meta["step"] + 1
    import shutil
    shutil.rmtree(out / "ckpt")
    U.write_checkpoint(out / "ckpt", meta["step"], ts, meta, r.keep_ids)
    run(data, out, "--sample-every", "0", "--resume", "--stop-after-steps", "2")
    new = U.load_latest(out / "ckpt")
    assert new.meta["step"] == 4 and {v["step"] for v in new.meta["opt_scalars"].values()} == {5}


def test_switch_adamw_to_bf16_moments_on_resume(data, tmp_path):
    out = tmp_path / "run"
    run(data, out, "--sample-every", "0", "--stop-after-steps", "3", "--optimizer", "adamw")
    run(data, out, "--sample-every", "0", "--resume", "--stop-after-steps", "2", "--optimizer", "adamw-bf16")
    r = U.load_latest(out / "ckpt")
    assert r.meta["step"] == 4 and r.meta["optimizer"] == "adamw-bf16"
    assert {v["step"] for v in r.meta["opt_scalars"].values()} == {5}
    assert all(r.header[n]["dtype"] == "bfloat16" for n in r.names() if n.startswith("opt/exp_avg"))
    # a switch outside the Adam family is ignored on resume (like other training flags)
    run(data, out, "--sample-every", "0", "--resume", "--stop-after-steps", "1", "--optimizer", "adafactor")
    assert U.load_latest(out / "ckpt").meta["optimizer"] == "adamw-bf16"
