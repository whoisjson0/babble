"""Draft-model speculative decoding (`BABBLE_NATIVE_SPEC=draft`, babble/specdraft.py).

Tiny random models only (no network, no artifacts): the native draft forward
against the torch training model, greedy parity of draft-model spec decoding
with plain decoding (window slides, adaptive k, several streams), and
exactness of sampled drafts (eng_spec_step_q): the reply-token marginals
follow the enumerated target distribution whether q equals p, is far from p,
or comes from the native drafter itself.
"""

from __future__ import annotations

import ctypes

import pytest
import torch

pytest.importorskip("safetensors")
pytest.importorskip("transformers")

from test_nativeserve import (  # noqa: E402
    EOS,
    VOCAB,
    WORDS,
    _exact_marginals,
    _ids,
    _Log,
    native_settings,  # noqa: F401  (fixture)
    needs_native,
    snapshot,  # noqa: F401  (fixture)
    spec_engine,  # noqa: F401  (fixture)
)

from babble.leanserve import SamplingConfig  # noqa: E402
from experiments.spec_draft.export import export_state, q8  # noqa: E402
from experiments.spec_draft.train import Cfg, Draft, make_mask  # noqa: E402


def _tiny_draft(seed: int = 7, head_vocab: int = 48):
    torch.manual_seed(seed)
    cfg = Cfg(vocab=VOCAB, d=32, layers=2, heads=2, ffn=64, head_vocab=head_vocab, max_pos=128)
    g = torch.Generator().manual_seed(seed)
    head = torch.randperm(VOCAB, generator=g)[:head_vocab]
    if EOS not in head:
        head[0] = EOS
    model = Draft(cfg, head.sort().values)
    with torch.no_grad():
        model.emb.weight.normal_(0, 1.0)
        for b in model.blocks:
            for lin in (b.qkv, b.o, b.gu, b.down):
                lin.weight.normal_(0, 0.3)
        # the reference runs on exactly the int8 weights the native side gets
        for name, p in model.named_parameters():
            if p.dim() == 2:
                q, s = q8(p.data)
                p.copy_(q.float() * s[:, None])
    return model, cfg


@pytest.fixture(scope="module")
def tiny_draft_dir(tmp_path_factory):
    model, cfg = _tiny_draft()
    out = tmp_path_factory.mktemp("tiny-draft")
    export_state(model.state_dict(), cfg.to_dict(), out, ctx=64, keep=24)
    return out, model


def _drafter(path, **kw):
    from babble.specdraft import DraftModel, ModelDrafter

    ctx = kw.pop("ctx", None)
    keep = kw.pop("keep", None)
    return ModelDrafter(DraftModel(path, threads=2, vocab=VOCAB, ctx=ctx, keep=keep), **kw)


@needs_native
def test_native_draft_forward_matches_torch(tiny_draft_dir) -> None:
    from babble.specdraft import DraftModel

    path, model = tiny_draft_dir
    dm = DraftModel(path, threads=3, vocab=VOCAB)
    ids = _ids(40, 5)
    with torch.no_grad():
        t = torch.tensor([ids])
        pos = torch.arange(len(ids))[None]
        want = model.head_logits(model.hidden(t, pos, make_mask(torch.zeros_like(t))))[0]
    got = dm.forward(ids)
    assert got.shape == want.shape
    # W8A8 matmuls (activations quantized per row): close, not bit-equal
    err = float((got - want).abs().max())
    assert err < 0.05 * float(want.abs().max()), err
    assert float((got.argmax(-1) == want.argmax(-1)).float().mean()) >= 0.9


@needs_native
def test_draft_rejects_mismatched_vocab(tiny_draft_dir) -> None:
    from babble.specdraft import DraftModel, NativeUnavailable

    with pytest.raises(NativeUnavailable):
        DraftModel(tiny_draft_dir[0], threads=1, vocab=VOCAB + 1)


@needs_native
@pytest.mark.parametrize("k", [1, 2, 3, 5])
def test_draft_spec_greedy_equals_generate(spec_engine, tiny_draft_dir, k) -> None:  # noqa: F811
    """Greedy output is identical to plain decoding, across window slides
    (ctx 16 / keep 6 with 40-token replies), adaptive k and several streams."""
    path, _ = tiny_draft_dir
    drafters = [_drafter(path, ctx=16, keep=6), _drafter(path, tau=0.5), _drafter(path, ctx=24, keep=20, tau=0.2)]
    for seed in range(3):
        ids = _ids(18 + 7 * seed, 60 + seed)
        for n in (1, 3):
            for stop in (False, True):
                kw = dict(n=n, max_new=40, sampling=SamplingConfig(1.0, 0, 1.0, 1.15, 3), eos_id=EOS, seed=seed,
                          greedy=True, stop_at_eos=stop)
                want = spec_engine.generate(ids, **kw)
                for d in drafters:
                    got = spec_engine.spec_generate(ids, drafter=d, k=k, **kw)
                    assert got.tokens == want.tokens and got.counts == want.counts, (seed, n, stop, k)
    st = drafters[0].stats
    assert st["drafted"] > 0 and st["rounds"] > 0
    assert st["proposed_at"][0] >= st["accepted_at"][0] >= st["accepted_at"][1]


@needs_native
def test_incremental_drafts_match_a_fresh_forward(tiny_draft_dir) -> None:
    """The drafter's KV bookkeeping across rounds (partial acceptance,
    corrections, all-accepted + bonus): every argmax draft equals the argmax
    of a fresh full forward over the same history."""
    from babble._native import SampleParams
    from babble.specdraft import DraftModel

    path, _ = tiny_draft_dir
    ref = DraftModel(path, threads=1, vocab=VOCAB)
    hid = ref.head_ids.tolist()
    d = _drafter(path)
    sp = SampleParams(1, 1.0, 0, 1.0, 1.0, 0, EOS, 0, 0.0, 0.0)
    prompt = _ids(12, 3)
    d.begin(prompt, 1, 0)
    bufs = d.buffers(1, 4)
    hist = list(prompt)
    for r in range(10):
        d.round(bufs, [0], [4], 4, sp)
        nd = bufs[3][0]
        got = [bufs[2][i] for i in range(nd)]
        want, h = [], list(hist)
        for _ in range(nd):
            t = hid[int(ref.forward(h)[-1].argmax())]
            want.append(t)
            h.append(t)
        assert got == want, r
        a = r % 5  # accept a prefix of 0..4 drafts, then a correction / bonus token
        out = got[:a] + [(got[a] + 1) % VOCAB if a < nd else 5]
        d.push(0, out)
        hist += out


class _QDrafter:
    """Scripted native-protocol drafter with an explicit proposal q(history)."""

    native = True

    def __init__(self, qfun, qk: int = VOCAB, seed: int = 0) -> None:
        self.qfun = qfun
        self.qk = qk
        self.g = torch.Generator().manual_seed(seed)
        self.acc = self.drafted = 0

    def buffers(self, n, k):
        qk = self.qk
        return (None, None, (ctypes.c_int32 * (n * k))(), (ctypes.c_int32 * n)(), (ctypes.c_int32 * (n * k * qk))(),
                (ctypes.c_float * (n * k * qk))(), (ctypes.c_int32 * (n * k))())

    def begin(self, prompt, n, seed):
        self.hist = [list(prompt) for _ in range(n)]

    def push(self, s, toks, n=None):
        self.hist[s].extend(list(toks)[: n if n is not None else None])

    def round(self, bufs, live, caps, k, sp):
        _, _, drafts, nd, qtok, qprob, qn = bufs
        for s, cap in zip(live, caps):
            h = list(self.hist[s])
            nd[s] = 0
            for i in range(k):
                qn[s * k + i] = 0
            for i in range(cap):
                q = self.qfun(h).double()
                q = q / q.sum()
                tok = int(torch.multinomial(q, 1, generator=self.g))
                sup = torch.nonzero(q).flatten().tolist()
                o = (s * k + i) * self.qk
                for j, t in enumerate(sup):
                    qtok[o + j] = t
                    qprob[o + j] = float(q[t])
                qn[s * k + i] = len(sup)
                drafts[s * k + i] = tok
                nd[s] = i + 1
                h.append(tok)
        return True

    def record(self, nd, acc, emitted):
        self.drafted += nd
        self.acc += acc


@needs_native
def test_sampled_drafts_keep_the_target_distribution(spec_engine, tiny_draft_dir) -> None:  # noqa: F811
    """Reply tokens 1-3 follow the enumerated warped target distribution with
    sampled drafts accepted by min(1, p/q) + residual draws: q = p (nearly
    everything accepted), q uniform (mostly residual draws), q from the
    native draft model (warped like the target)."""
    ids = _ids(6, 77)
    cfg = SamplingConfig(1.0, 6, 0.95, 1.3, 2)
    exact = _exact_marginals(spec_engine, ids, cfg, 3)

    def target_q(h):
        return spec_engine.warp_probs(spec_engine.full_logits(h)[-1], h, cfg)

    same = _QDrafter(target_q, seed=1)
    flat = _QDrafter(lambda h: torch.ones(VOCAB), seed=2)
    model = _drafter(tiny_draft_dir[0])
    calls = 200
    draws = 64 * calls
    for name, d in [("q=p", same), ("uniform", flat), ("model", model)]:
        hits = [torch.zeros(VOCAB) for _ in range(3)]
        for seed in range(calls):
            kw = dict(n=64, max_new=3, sampling=cfg, eos_id=EOS, seed=5000 + seed, stop_at_eos=False)
            out = spec_engine.spec_generate(ids, drafter=d, k=2, **kw)
            for row in out.tokens:
                assert len(row) == 3
                for j in range(3):
                    hits[j][row[j]] += 1
        for j in range(3):
            emp = hits[j] / draws
            tv = float((emp - exact[j]).abs().sum()) / 2
            assert tv < 0.03, (name, j, tv)
            assert bool(((hits[j] > 0) <= (exact[j] > 0)).all()), (name, j)
    assert same.acc > 0.97 * same.drafted  # q == p: min(1, p/q) = 1 up to float rounding
    assert flat.acc < 0.6 * flat.drafted
    assert model.stats["drafted"] > 0


@needs_native
def test_sampled_draft_spec_invariants(spec_engine, tiny_draft_dir) -> None:  # noqa: F811
    """Live-shaped sampling (best-of-4, eos, adaptive k, window slides):
    lengths, eos handling and same-seed determinism."""
    cfg = SamplingConfig(0.5, 40, 0.9, 1.15, 4, 0.12, 0.0)
    d = _drafter(tiny_draft_dir[0], ctx=20, keep=8, tau=0.3)
    ids = _ids(30, 9)
    a = spec_engine.spec_generate(ids, n=4, max_new=50, sampling=cfg, eos_id=EOS, seed=3, drafter=d, k=5)
    b = spec_engine.spec_generate(ids, n=4, max_new=50, sampling=cfg, eos_id=EOS, seed=3, drafter=d, k=5)
    assert a.tokens == b.tokens  # draft rng seeded from the reply seed too
    for row, c in zip(a.tokens, a.counts):
        assert len(row) == c and 1 <= c <= 50
        assert EOS not in row[:-1]


@needs_native
def test_generator_serves_with_a_draft_model(native_settings, tiny_draft_dir, monkeypatch, tmp_path) -> None:  # noqa: F811
    from babble.hfserve import make_generator
    from babble.specdraft import ModelDrafter

    monkeypatch.setenv("BABBLE_NATIVE_SPEC", "draft")
    monkeypatch.setenv("BABBLE_NATIVE_SPEC_DRAFT", str(tiny_draft_dir[0]))
    monkeypatch.setenv("BABBLE_NATIVE_SPEC_K", "4")
    log = _Log()
    gen = make_generator(native_settings, log)
    assert isinstance(gen.drafter, ModelDrafter) and gen.spec_k == 4
    assert dict(log.events)["model.load"]["native_spec"].startswith("draft k<=4")
    out = gen("w1 w2")
    assert all(tok in WORDS for tok in out.text.split())
    assert gen.drafter.stats["rounds"] > 0
    # a missing draft model leaves spec off instead of failing the load
    monkeypatch.setenv("BABBLE_NATIVE_SPEC_DRAFT", str(tmp_path / "nope"))
    log = _Log()
    gen = make_generator(native_settings, log)
    assert gen.drafter is None
    assert dict(log.events)["model.load"]["native_spec"].startswith("off (no draft model")
