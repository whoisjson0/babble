# Draft-model speculative decoding for the native engine (2026-12-09)

Branch `claude/spec-drafter-fff951`. Nothing was promoted, no `.env` was
touched and nothing was pushed to HuggingFace.

## Verdict

The draft model works and is exact, but **it does not beat the n-gram drafter
on this box, and it is a regression under best-of-4.** Keep live on
`BABBLE_NATIVE_SPEC` n-gram with k=1. `BABBLE_NATIVE_SPEC=draft` stays an
opt-in mode, not a recommendation.

Single reply (n=1), live sampling settings, quiet box, decode tok/s of the
returned reply:

| prompt | no spec | n-gram k=1 | draft v2, k≤4 |
| --- | ---: | ---: | ---: |
| short (median ~40 tok) | 414 | 541 | 543–569 |
| 1536 tok | 259 | **366** | 342 |

Best-of-4 (how live serves): no spec 240, n-gram 355, draft k=4 208 tok/s
(short prompts). The 1000 tok/s target is not reachable with speculative
decoding on this model and CPU. The reason is under "Why" below.

## What was built

- **`babble/_native/draft.cpp`**: a separate native library holding a small
  dense decoder.
  - Layout: 4 layers, d=256, 4 heads, SwiGLU 640, RoPE. The tied 16384-row
    input embedding is gathered per token, and the output head is restricted
    to the 4096 most common reply tokens, which cover 96.5% of reply tokens.
  - Size: 3.0M body params, plus a 1.05M-param head read per token, so about
    4 MB of int8 is read per draft token.
  - Kernels: W8A8 AVX2 (`vpmaddubsw`/`vpmaddwd`), activations quantized per
    row.
  - It runs its own spin-then-futex thread pool and keeps per-stream KV with a
    sliding window (ctx 256, keep 128).
  - It warps its logits exactly like the target sampler: repetition, frequency
    and presence penalties, no-repeat-ngram, temperature, top-k and top-p.
- **Engine (`engine.cpp`)**: changes are confined to the spec path.
  - New `eng_spec_step_q` takes a sparse proposal distribution q per draft. It
    accepts with min(1, p/q) and on rejection samples from
    norm(max(0, p − q)).
  - The one-hot path (`eng_spec_step`, used by n-gram and argmax drafts) is
    unchanged.
  - The ABI version is not bumped (only a new symbol was added).
- **`babble/specdraft.py`**: provides `DraftModel` and `ModelDrafter`.
  `nativeserve._spec_native` runs one draft call and one verify call per round,
  with buffers shared in place. It falls back to spec off if the draft is
  missing or broken.
- **Config**: `BABBLE_NATIVE_SPEC=draft`, plus `_K` (default 4), `_TAU`
  (adaptive-k threshold on the running product of proposal confidence; default
  0), `_WINDOW` (trailing prompt tokens the draft prefills; default 64),
  `_SAMPLED` (default 1), `_THREADS` (default 2) and `_DRAFT` (default
  `<model dir>/spec-draft`).
- **Tests** (`tests/test_specdraft.py`, 22 tests):
  - native forward vs the torch reference;
  - greedy output identical to `generate` for k=1/2/3/5, including window
    slides, adaptive k and n=3;
  - incremental KV vs a fresh forward;
  - exactness of the sampled path: with q=p, uniform q and the real draft
    model, the total-variation distance from the exact marginals is < 0.03;
  - acceptance sanity: >97% acceptance at q=p;
  - a generator served end to end with a draft model.
- **Tooling** (`experiments/spec_draft/`):
  - `prep.py`: Discord-Dialogues to booper's served prompt layout;
  - `train.py`: packed rows with block-diagonal attention, loss on reply tokens
    plus 0.25 on prompt tokens, embedding initialized from booper's embedding
    by PCA;
  - `distill.py`: samples booper's own replies at the live settings;
  - `export.py`.
- **Bench**: `bench/spec_draft/bench.py` runs every mode interleaved per
  prompt.

## Training

| | data | tokens seen | held-out reply CE | top-1 |
| --- | --- | ---: | ---: | ---: |
| v1 | Discord-Dialogues, 2.41M examples (95.9M tok, 39.3M reply tok), budget 1536 | 27.0M (3.5 h, 3 threads) | 2.79 | 48.5% (on dataset replies) |
| v2 | v1 + fine-tune, 50/50 mix with 88,372 booper replies (1.33M tok) sampled at live settings on 22k training-split prompts | +14.9M (0.75 h) | 1.28 | 66.2% (on booper's replies) |

No data from any `data/` directory was used. Only the public HF dataset copy
was used, plus booper's own generations on its prompts. All jobs ran at
`nice -n 19` with 3 threads.

Artifacts are gitignored, under `artifacts/spec-draft/` in the worktree:

| file | sha256 |
| --- | --- |
| draft-v1/draft.safetensors | `4059a2fc981cfd1b54224d50c75e970693792d52c1663e4478e137a0dff90f96` |
| draft-v2/draft.safetensors | `6d309ab86424e25cfe6aa4485ed3e31bba9846d9d64700ecae86440c7ab31f47` |
| draft.json (both) | `e1261f81178f625d9adab3fa6520a8001d5107dc5052aed48f6e7a161790229f` |
| target model-int8.safetensors | `fe7b777d63a5476ded0c2d683cd28cb6b8827464c83b8e14bafb88ac9f7defdd` |

## Measurements

**Setup**
- Target: `hf-booper-surgery-L0123-k1.0` on the native engine with 4 threads.
- Sampling: the live settings (T=0.5, top-k 40, top-p 0.9, repetition 1.15,
  no-repeat-4).
- n-gram: `spec-ngram-longctx-v1.pt`.
- Prompts: 40 held-out Discord-Dialogues transcripts. "Long" prompts are
  left-padded with other held-out transcripts to 1536 tokens.
- Replies average about 15 tokens, which is booper's real reply length.
- The live bot was running throughout. All other sessions' training jobs had
  finished, and each run held `/tmp/babble-bench.lock`.
- An earlier window right after the GQA jobs ended gave about 10% lower
  absolute numbers with the same ordering, so compare within a table, not
  across tables.

### Single reply (n=1), all modes in one window

| mode | short tok/s | short TTFT ms (median) | long tok/s | long TTFT ms (median) | accepted per round |
| --- | ---: | ---: | ---: | ---: | --- |
| none | 414 | 9.1 | 259 | 449 | — |
| n-gram k=1 | 541 | 8.4 | **366** | 446 | 0.78 / 0.80 |
| draft v1, sampled, k=4 | 511 | 8.3 | 350 | 446 | 1.60 / 1.53 |
| draft v2, sampled, k=3 | 535 | 10.0 | 320 | 447 | 1.59 / 1.22 |
| **draft v2, sampled, k=4** | **543** | 9.6 | 342 | 450 | 1.80 / 1.40 |
| draft v2, sampled, k≤5, tau 0.25 | 536 | 9.7 | 325 | 451 | 1.83 / 1.35 |
| draft v2, sampled, k≤6, tau 0.4 | 537 | 9.5 | 320 | 449 | 1.74 / 1.28 |
| draft v2, sampled, k≤6, tau 0.15 | 519 | 9.5 | 297 | 448 | 1.97 / 1.34 |
| draft v2, argmax, k=4 | 507 | 9.9 | 290 | 447 | 1.49 / 1.06 |

All rows use 4 draft threads. With 2 draft threads the v2 k=4 row rises to
569 (short) against n-gram's 541 in the same run; with 1 thread it is 528.
That is why `_THREADS` defaults to 2.

TTFT is the target's prefill and does not depend on the spec mode (the draft
prefills after the first token). At 1536 tokens, the roughly 450 ms prefill
dominates end-to-end latency for 15-token replies: no mode gets past about
25 tok/s end to end.

### Acceptance per draft position (v2, sampled, k=4; n=1)

| prompt | pos 1 | pos 2 | pos 3 | pos 4 |
| --- | ---: | ---: | ---: | ---: |
| short | 0.742 | 0.670 | 0.800 | 0.765 |
| 1536 | 0.752 | 0.486 | 0.706 | 0.500 |

For comparison, n-gram k=1 accepts 0.781 at position 1 on short prompts and
0.795 on long ones. v1 had 0.764 / 0.551 / 0.776 / 0.672 on short prompts, so
distillation mainly helped positions 2–4.

The odd positions score higher than the even ones because of booper's
tokenizer: it has a standalone space token `Ġ`, so drafts alternate between an
easy space and a hard word. Argmax drafts collapse at the even positions
(0.46 / 0.26) because a one-hot draft is accepted only with probability
p(d), which a sampled draft does not hit.

Long prompts accept less from position 2 on. The draft sees only a 64-token
window (16 and 32 were worse: 1.16 and 1.14 accepted per round vs 1.40), and
the distillation prompts were capped at 768 tokens.

### Best-of-4 (n=4, as live serves), 30 prompts

| mode | short tok/s | long tok/s |
| --- | ---: | ---: |
| none | 240 | 137 |
| n-gram k=1 | **355** | **192** |
| draft v2, k=4 | 208 | 112 |
| draft v2, k=2 | 225 | 131 |

## Why it doesn't win: verify cost

Verify cost per spec step depends on how many rows are verified (random
drafts, quiet box, 4 threads):

| rows (k+1) | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 9 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| ms/step, 40-tok prompt | 2.40 | 2.80 | 3.03 | 3.19 | 3.31 | 3.46 | 4.02 | 4.56 |
| ms/step, 1536-tok prompt | 3.91 | 4.32 | 4.60 | 4.81 | 5.03 | 5.17 | 5.96 | 6.76 |

Each extra row routes to its own expert (7 experts, top-1), so it pulls in
about another expert's weights. A 5-row step costs 1.4× a 1-row step, not 1×.
In real use (profiled inside `spec_generate`) a k=4 verify averaged 3.7 ms on
short prompts and 5.3 ms on long ones.

The drafter itself is cheap:
- 62 µs per sampled draft token in isolation (4 threads), and about 0.6–0.7 ms
  per k=4 round in real use, because the engine's ~50 MB per step evicts the
  draft's weights from the 8 MB L3;
- plus a 1.5–4.4 ms prefill of the prompt window once per reply. With about 7
  rounds per reply, that prefill is a real share of decode.

Per round:

- n-gram emits 1.78 tokens for about 2.9 ms, about 610 tok/s in steady state;
- draft k=4 emits 2.80 tokens for about 4.4 ms, about 640 tok/s.

The 1000 tok/s target would need about 4.4 tokens per round at this cost, or
3+ tokens at n-gram cost. The draft would need about 90% per-position
acceptance; a 4M-param model gets 0.67–0.80 on booper's sampled output at
T=0.5.

Best-of-4 makes this worse. Four streams × five rows is a 20-row verify that
touches every expert, so the extra drafts buy almost nothing and cost a lot.

## DFlash variant: not built

A DFlash-style drafter (arXiv 2602.06036) predicts a block of tokens in
parallel, conditioned on the target's hidden states. Building it would take:
- engine export of the last-layer hidden states per verified row (a new engine
  ABI beyond the spec path, which the parallel GQA branch is also changing);
- a hidden-state dataset regenerated from booper (hours of CPU at ~300 tok/s);
- a different trainer.

The arithmetic above caps what it can deliver. Even at the paper's higher
acceptance, a k=4 verify on this MoE costs 1.4× a decode step. Getting to
1000 tok/s would need about 4.4 tokens per round, which is above what a block
drafter of this size plausibly reaches on sampled T=0.5 chat. I'd only revisit
it after verify gets cheaper per row (e.g. if GQA plus grouped-expert verify
makes rows nearly free).

## Follow-ups worth doing (not done here)

- Prefill the draft's prompt window concurrently with the target's prefill
  (it is serial today). This saves 1.5–4.4 ms per reply.
- Distill on long prompts (≥1536) so acceptance at positions 2–4 holds at
  long context.
- If the target's verify cost per row drops (GQA branch, expert grouping),
  re-run `bench/spec_draft/bench.py`. The code path is ready and exact.

## Reproduce

```bash
PYTHONPATH=. python experiments/spec_draft/prep.py --tokenizer MODEL/tokenizer.json --out artifacts/spec-draft/data
PYTHONPATH=. nice -n 19 python experiments/spec_draft/train.py --data artifacts/spec-draft/data \
  --booper MODEL --out artifacts/spec-draft/run1 --threads 3 --hours 3.5
PYTHONPATH=. nice -n 19 python experiments/spec_draft/distill.py --model MODEL \
  --data artifacts/spec-draft/data --out artifacts/spec-draft/kd --prompts 30000 --threads 3 --hours 1
PYTHONPATH=. nice -n 19 python experiments/spec_draft/train.py --init artifacts/spec-draft/run1/final.pt \
  --data artifacts/spec-draft/data --data2 artifacts/spec-draft/kd --mix 0.5 --lr 1e-3 --warmup 50 \
  --threads 3 --hours 0.75 --booper MODEL --out artifacts/spec-draft/ft1
PYTHONPATH=. python experiments/spec_draft/export.py artifacts/spec-draft/ft1/final.pt artifacts/spec-draft/draft-v2
PYTHONPATH=. python bench/spec_draft/bench.py --model MODEL --draft artifacts/spec-draft/draft-v2 \
  --ngram NGRAM_TABLE --data artifacts/spec-draft/data --prompts 40 --draft-threads 2 \
  --modes none,ngram1,draft-s4-t0
```
