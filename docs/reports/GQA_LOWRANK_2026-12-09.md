# GQA and a low-rank head for booper: engine support, conversion, quality vs speed (2026-12-09)

Branch `claude/gqa-uptrain-17c465`. Base model: the live
`~/babble-live/artifacts/hf-booper-surgery-L0123-k1.0` (only read; nothing was
promoted, `.env` was not touched, nothing was pushed to the Hub). Box: i7-4790,
shared with the live bot and other training jobs throughout.

**Verdict: the engine side works and is fast; the cheap fine-tune does not
recover the quality.** The engine reaches the speed it should: GQA-2 decodes
1.66x faster at a 1536-token prompt, and GQA-2 + rank-256 head 2.1x. But every
converted model loses roughly half of its QA accuracy after the budget that fit
on this box (≤ 1.4M tokens of distillation per variant, 3 niced threads).
Nothing here is ready to promote. The closest to "free" is the rank-512 head,
which costs +2.6% Discord bits/char and saves about 6 MB per token.

## What changed

**Native engine (`babble/_native/engine.cpp`, ABI 5).** All changes are in
attention, KV storage and the head.

- **GQA.** `eng_create_gqa(..., kv_heads, ...)` sets the geometry. `eng_create`
  is kept and means `kv_heads = heads`. `NativeEngine` reads
  `num_key_value_heads` from `config.json`, which must divide
  `num_attention_heads`.
  - The fused qkv rows are `[q: H | k: KVD | v: KVD]`.
  - KV regions, prefix snapshots and `eng_kv_bytes` are sized by KV head.
  - Decode split-K units are per KV head. The G query heads that share a KV
    head attend together as G·R query rows over one pass of its K/V blocks, so
    a grouped block is read once. Up to `QBMAX / G` streams go in one unit.
  - Prefill keeps per-query-head units, each reading its group's KV head.
- **Low-rank head.** `eng_set_lowrank(rank)` plus matrix kinds 9 (B, R×H) and
  10 (A, V×R) give logits = A (B x), as two GEMM passes with a barrier between
  them. Kind 7 stays the dense table and is now used only for the embedding
  lookup. A lookup reads one row per token, so keeping it dense is free and
  leaves the input side exact.
  - `NativeEngine` turns this on when `config.json` has
    `"babble_lowrank_head": {"rank": R, "file": "lowrank-head.safetensors"}`
    (int8 per-row A and B).
  - It is exclusive with `BABBLE_NATIVE_HEAD2`.
  - **Caveat:** the lean and transformers fallbacks ignore the sidecar and
    serve the dense tied head, which is the *original* head. If the native
    engine is unavailable, such an export silently serves a different (better)
    head.
- **Tests.** `tests/test_native_gqa.py` covers 4 query heads with 2 or 1 KV
  heads against transformers' GQA Mixtral:
  - full prefill, decode at several prefill splits and 700-token tiling, and
    prefix export/restore, all to 1e-4;
  - multi-stream generate (including 30 streams), q16 KV, and the snapshot
    size;
  - the low-rank head against a torch A(Bx) to 1e-4, and its refusals.
  - Full suite: **1155 passed, 3 skipped**.

**Conversion and fine-tune (`experiments/gqa_uptrain.py`).**

1. **GQA init.** k_proj/v_proj are mean-pooled over groups of consecutive heads
   (Ainslie et al. 2023). RoPE is linear, so this equals pooling the roped keys.
   GQA-7 pools pairs; GQA-2 pools groups of 7.
2. **Layer-local attention fit (GQA).** Each layer's student attention (q, k,
   v, o) is fitted to the teacher's attention output on the teacher's own layer
   inputs, by MSE normalized per layer. There is no backprop through the
   network, so it is about 1.7x cheaper per token than end-to-end distillation,
   and it does most of the repair.
3. **End-to-end KD.** KL(teacher ‖ student) is taken on a random 25% of
   positions. The teacher is the current model.
4. **Low-rank head.** The head is initialized from a truncated SVD of the tied
   table (A = U·S, B = Vᵀ). Only the head is trained: KL to the teacher's
   logits, computed on the student's own final hidden states. Combined
   variants start from the GQA export (`--init-from`).

- **Data.** Only the public `mookiezi/Discord-Dialogues` copy in
  `~/.cache/huggingface`, in the served layout:
  `<bos> role transcript <sep> reply <eos>`, history 8, budget 1536, built by
  `sft/sft_longform.py`'s own helpers.
  - Single conversations are short (median 100 tokens, p99 300), so they never
    reach the 1536-token context where GQA matters. Training sequences are
    therefore **packed** to 1536 tokens. This is sound for distillation because
    the teacher sees the same packed input.
  - The held-out split is 2% of conversations by content hash.
  - `no_robots` (test split, public) is used only for evaluation, as a drift
    probe on long-form answers.
- **Compute.** `nice -n 19`, 3 threads, one run at a time.
  - GQA-7: 0.6M attention-fit tokens plus 0.3M KD tokens.
  - GQA-2: 1M plus 0.4M.
  - Low-rank heads: 1M head-fit tokens (0.6M for the combined variants).
  - Throughput was 350–470 tok/s for the attention fit, ~230 tok/s for KD and
    400–750 tok/s for the head fit. About 4.5 h of compute in total.

## Results

Quality is measured on the INT8 export as served, including the int8 A/B
factors:

- **bits/char:** response tokens (plus `<eos>`) on held-out Discord (150
  examples) and no_robots (60).
- **top-1:** agreement with the current model's argmax on the same response
  positions, plus all positions of 10 packed 1536-token held-out sequences (the
  "1536" column).
- **QA:** `bench/qa/run_eval.py` (greedy, 250 items) through the **native**
  runtime.

Speed comes from `bench/gqa_speed.py`: native engine, 4 threads, q16 KV,
greedy, 64 new tokens. Each cell is the median of 5 interleaved rounds.
`decode` is per-stream tok/s after the first token; N4 is the live best-of-4
shape.

| variant | Discord bpc | no_robots bpc | top-1 Discord % | top-1 no_robots % | top-1 1536 % | KL Discord | QA acc % | decode L27 tok/s | decode L1536 tok/s | decode L1536×4 tok/s | TTFT L27 ms | TTFT L1536 ms | weights+KV MB/token @1536 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **base** (live) | 1.476 | 1.103 | 100 | 100 | 100 | 0 | **16.9** | 311 | 202 | 159 | 15.7 | 828 | 84.0 |
| low-rank 512 | 1.514 | 1.175 | 87.6 | 85.8 | 89.4 | 0.059 | 10.7 | 363 | 214 | 168 | 15.3 | 820 | 78.2 |
| low-rank 256 | 1.597 | 1.328 | 79.8 | 76.1 | 82.3 | 0.191 | 8.4 | 384 | 216 | 180 | 16.4 | 869 | 73.8 |
| GQA-7 (2:1) | 1.592 | 1.364 | 77.5 | 72.2 | 78.7 | 0.189 | 8.4 | 367 | 258 | 196 | 14.7 | 721 | 62.4 |
| GQA-2 (7:1) | 1.916 | 1.943 | 62.4 | 55.9 | 66.3 | 0.679 | 5.3 | 377 | 336 | 235 | 13.1 | 650 | 47.0 |
| GQA-7 + LR256 | 1.778 | 1.661 | 67.9 | 62.9 | 70.5 | 0.478 | 5.3 | 460 | 311 | 229 | 13.3 | 720 | 52.2 |
| GQA-2 + LR256 | 2.025 | 2.071 | 59.2 | 54.8 | 63.5 | 0.850 | 5.8 | 477 | **421** | **291** | 12.3 | 659 | 36.7 |

QA "clean" rate (no echo, empty, non-answer or repetitive flag) is 60.8% for
base, between 53.6% and 89.6% for the variants. Higher is not better here: the
low-rank variants dodge less but answer wrong.

Per-variant evidence: `runs/gqa/<name>/metrics.jsonl`, `export/eval.json`,
`runs/gqa/qa/*.json` and `runs/gqa/speed.json`. These live in the worktree
(`runs/` is gitignored, like every other run).

### Reading it

- **Speed tracks bytes.** The model column is int8 weights read per token plus
  the q16 KV (260 B per position per KV head per layer).
  - At 1536 tokens, MHA K/V is 33.5 MB. GQA-7 halves it and GQA-2 cuts it 7x,
    to 4.8 MB.
  - GQA-2 also drops 8.3M attention weights. The rank-256 head drops 10.3M of
    the 14.7M head.
  - Measured L1536 decode rises 202 → 336 (GQA-2) → 421 tok/s (plus LR256),
    about 2.1x, in line with 84 → 37 MB per token.
  - TTFT at 1536 falls 828 → 650 ms (fewer K/V projections and less prefill
    attention traffic).
  - **Contention.** During the speed bench (16:57) the drafter's training had
    finished, but one nice-19 `latent_loop` training job (~2 cores) was still
    running. nice protects CPU time, not DRAM bandwidth, and decode is
    bandwidth-bound. So the absolute tok/s here are depressed and noisy (the
    single-stream base at 27 tokens measured 311 tok/s, against ~400 in
    earlier quiet runs). All variants ran back to back, interleaved round by
    round, under the same load, so the ratios between rows are the reliable
    part. Before quoting absolute numbers, rerun `bench/gqa_speed.py` with
    `ps -eo ni,pcpu,args | awk '$1==19'` empty.
- **Pooling hurts far more than its size suggests.** Untrained, GQA-7 (pairs
  only) is at KL 2.2 nats and 46% top-1, and GQA-2 at KL 4.0 and 27%. The heads
  are not redundant.
  - The local fit brings GQA-7 to KL 0.22 within 0.6M tokens. GQA-2 plateaus
    much higher: normalized attention-output MSE is 0.28 after 1M tokens, KL
    0.86.
  - End-to-end KD was still improving when the budget ran out: GQA-7 went
    0.22 → 0.17 and GQA-2 0.86 → 0.61. This is a compute limit, not a method
    limit. The published GQA recipe uptrains on about 5% of pretraining
    compute, far beyond 1.4M tokens.
- **The rank-256 head is too low a rank for this table.** Rank 256 keeps 68%
  of the SVD energy, rank 512 keeps 85%. The head fit converges (KL 0.16 at
  rank 256, 0.056 at rank 512) but stays at that floor.
  - Rank 512 saves only 5.9M bytes per token (7%) and still loses QA (16.9 →
    10.7%). The head is a poor place to save bandwidth compared with K/V.
- **QA is the most fragile metric.** The live model's QA ability came from the
  surgery with `hf-booper-qa-v1`, and Discord-only distillation does not
  rehearse it. Every conversion lands at 5–11% QA against 16.9%.
  - Note that the 250 items have only about 225 answerable, so ±2 points is
    noise. Halving is not noise.
- **INT8 re-quantization costs the GQA models a little.** GQA-2's Discord
  bits/char went from 1.869 (fp32, after KD) to 1.916 after export. The pooled
  and then fine-tuned K/V rows quantize less cleanly.

## How much more fine-tuning? (extrapolated from the KL curves)

Training KL (nats/token, on the training batches) against real tokens seen:

| run | KL at 77k | ~300k | ~700k | 1.0M | local power-law slope |
| --- | ---: | ---: | ---: | ---: | ---: |
| GQA-7 KD stage (after the 0.6M local fit) | 0.183 | 0.144 | – | – | t^-0.17 |
| GQA-2 KD stage (after the 1M local fit) | 0.665 | 0.424 (384k: 0.430) | – | – | t^-0.27 |
| LR256 head fit | 1.02 | 0.321 | 0.177 | 0.152 | t^-0.40 (last 0.3M) |
| LR512 head fit | 0.538 | 0.133 | 0.058 | 0.048 | t^-0.51 (last 0.3M) |

Targets: KL ≈ 0.05 is where LR512 is now (88% top-1, which still cost QA
16.9 → 10.7%). "Near-baseline" is taken as KL ≤ 0.02 (top-1 in the mid-90s).
The estimates extend the local power law. They are crude: they assume a
constant schedule (this run's cosine decay flatters the late slope) and no
capacity floor. Treat them as ±3x at best.

| run | to KL 0.05 | to KL 0.02 | at ~2k tok/s (MacBook MPS, the `sft/` figure; KD adds a teacher pass, so ~1.3x longer) |
| --- | --- | --- | --- |
| LR512 head | already there | ~5–6M tokens | under 1 h. Cheap: only the head trains. Worth running first. |
| LR256 head | ~15M tokens | probably unreachable: rank 256 keeps 68% of the SVD energy, and the curve is bending toward a floor | ~2 h to 0.05 |
| GQA-7 | ~100–150M tokens | billions by this curve, i.e. not by fine-tune alone | ~1 day to 0.05; on this box (230 tok/s) about a week |
| GQA-2 | ~1B tokens | out of reach | not practical |

So, if the user wants to spend MacBook time:

- an hour on the LR512 head is cheap and likely gets it to "near-baseline";
- a ~1-day GQA-7 KD run is the realistic bet for the 1.28x long-context win.

In both cases QA should be re-checked: KL 0.05 still lost a third of QA
accuracy, and adding QA-style prompts to the KD mix probably matters more than
raw token count.

## What it would take

- **GQA-7 is the realistic candidate.** 1.28x decode at 1536 and 0.87x TTFT,
  with a much smaller quality gap than GQA-2. It needs a real KD run (tens of
  millions of tokens, still from the existing weights) on hardware that is not
  shared with the bot, such as the MacBook (MPS) the `sft/` pipeline already
  targets. The KD loss was still falling at the end here.
- Rehearsing the teacher on QA-style public prompts (no_robots, smoltalk, nq)
  during KD should protect QA better than Discord alone. It was out of scope
  here because the task restricted training data to Discord-Dialogues.
- GQA-2 and the low-rank head look like poor trades at this scale even with
  more compute. K/V bandwidth at long context is where the bytes are, and GQA-7
  already halves it.

## Reproduce

```bash
.venv/bin/python experiments/gqa_uptrain.py --name base --eval-export ~/babble-live/artifacts/hf-booper-surgery-L0123-k1.0
nice -n 19 .venv/bin/python experiments/gqa_uptrain.py --name gqa7 --kv-heads 7 --attn-tokens 6e5 --tokens 3e5 --lr 5e-5
nice -n 19 .venv/bin/python experiments/gqa_uptrain.py --name gqa2 --kv-heads 2 --attn-tokens 1e6 --tokens 4e5 --lr 5e-5
nice -n 19 .venv/bin/python experiments/gqa_uptrain.py --name lr256 --lowrank 256 --head-tokens 1e6
nice -n 19 .venv/bin/python experiments/gqa_uptrain.py --name lr512 --lowrank 512 --head-tokens 1e6
nice -n 19 .venv/bin/python experiments/gqa_uptrain.py --name gqa2-lr256 --init-from runs/gqa/gqa2/export --lowrank 256 --head-tokens 6e5
nice -n 19 .venv/bin/python experiments/gqa_uptrain.py --name gqa7-lr256 --init-from runs/gqa/gqa7/export --lowrank 256 --head-tokens 6e5
.venv/bin/python bench/qa/run_eval.py --model-dir runs/gqa/gqa7/export --label gqa7 --threads 3
.venv/bin/python bench/gqa_speed.py ~/babble-live/artifacts/hf-booper-surgery-L0123-k1.0 runs/gqa/*/export --rounds 5
```

Serving a GQA export needs no `.env` change: the native engine reads the
geometry from `config.json`. A low-rank export should only be served with the
native runtime (see the caveat above).
