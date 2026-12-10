# Latent looping on ProntoQA-style logic — 2026-12-09

**Verdict: no answer yet, and the blocker is not looping.** On this box's CPU
budget (≤3 threads, `nice -n 19`, a few hours), no model I trained — looped
or not — learned even the **1-hop** version of the task above chance. Every
run, across 17 configurations, finished at 50 ± 2% on the held-out answer.
An accuracy-vs-loops curve over models that are at chance at every loop count
would be noise, so this report doesn't present one as evidence about
looping. It documents what was built, why it fails, and what it would take
to get a real answer.

Code: `experiments/latent_loop/` (generator, model, trainer, evaluator) and
`tests/test_latent_loop_prontoqa.py`. Nothing touches `~/babble-live`,
`~/projects/babble`, the live model, or any user data. The only artifact read
is booper's `tokenizer.json` from `artifacts/hf-booper-pretrain/`.

## What was built

**Generator** (`prontoqa.py`). ProntoQA-style (arXiv 2210.01240) questions
with 1–8 hops, in booper's pair layout:

```
<bos> Jo is a such. Each fruit is happy. Every such is a fruit. Every rising is a thumb.
      Each thumb is not happy. … True or false: Jo is happy. <sep> true <eos>
```

- A main chain `type → c1 → … → P` and a **decoy chain** of the same length
  that ends in the opposite polarity on the same property. "Find the
  sentence that mentions P" is never enough to answer.
- Distractor facts (dead-end branches, unrelated rules, facts about other
  properties) pad **every** prompt to the same 20 sentences. A 7-hop test
  prompt is the same length as a 2-hop training prompt, so depth
  generalization isn't confounded with length generalization.
- `check()` re-derives every label by forward chaining.
- Tokenized with booper's BPE (vocab 16384). Two accommodations were needed:
  - booper's pretokenizer makes every space its own token, which doubled the
    length for no information, so spaces are dropped;
  - `such.` and `such` are different chunks, so trailing punctuation is split
    off. See bug 1 below.

**Model** (`model.py`): embed → `n_blocks` pre-LN RoPE transformer blocks
with shared weights, looped `r` times with Huginn-style input injection
(`h_t = Blocks(W[norm(h_{t-1}); e])`) → tied head. Baselines are the same
class with `r = 1`:

| model | unique blocks | loops | params (d=128) | FLOPs/token vs looped@r |
| --- | --- | --- | --- | --- |
| looped | 2 | r ∈ [1,8] train, 1–32 test | 2.52M | — |
| same-params baseline | 2 | 1 | 2.52M | = looped @ r=1 |
| same-FLOPs baseline | 8 | 1 | 3.71M | = looped @ r=4 (≈ training mean 4.5) |

The parameter count is below the brief's ~5–20M. At d=256 a looped step cost
~6 s at 3 threads (300-token prompts), which allowed only ~1–2k steps per
model. Two-thirds of the params are the 16k-row tied embedding anyway, of
which only ~100 rows are ever used here.

**Evaluator** (`evaluate.py`): per hop count 1–8, reads the answer
distribution at `<sep>` after every loop up to 32, for accuracy vs loops. It
also implements **convergence early exit**: an example stops at the first
loop where the total-variation distance between successive full-vocab
answer distributions is < ε (ε ∈ {0.1, 0.05, 0.02, 0.01, 0.005}), and the
evaluator records accuracy and the loops actually used.

## What happened

The table shows the training-set answer accuracy at the end of each run
(EMA over batches; 50% is chance, and labels are exactly balanced).

| # | change | runs | hops trained | steps × 32 | final acc |
| --- | --- | --- | --- | --- | --- |
| 1 | the planned experiment: looped / same-params / same-FLOPs, 2-token names, query last | `attempt1/*` | 1–4 | 750–3000 | 49.5–51.1% |
| 2 | single-token concept names (500-word pool), 1-hop probes | `diag/probe_*` | 1–2 | 1000 | 50.6–51.2% |
| 3 | query before facts / short contexts (6 sentences) | `diag/diag_q*` | 1 | 800 | 49.6–51.5% |
| 4 | more depth (6 and 12 effective layers), lr 3e-3 | `diag/diag_r*` | 1 | 1500 | 51.2–51.3% |
| 5 | stepping-stone curriculum: early examples have no decoy, ramps to 100% | `diag/d2_*` | 1, 1–4 | 1500 | 49.2–50.1% |
| 6 | entity fact pinned first (fixed place to start the chain) | `diag_bug/*` | 1, 1–3 | 650–1500 | 50.3–51.2% |
| 7 | **fix bug 1** (concept id differed as subject vs object) | `diag/d5_short` | 1 | 2000 | 50.9% |
| 8 | + 60-name pool + auxiliary prompt LM loss | `diag/d6_short` | 1 | 2000 | 50.4% |
| 9 | + 0–6 inline supervised "Is Jo a X?" questions per prompt (dense signal) | `diag/d7_short` | 1 | 2000 | 50.1% (inline 77%) |
| 10 | inline negatives restricted to rule objects (removes the shortcut in 9) | `diag/d8_short` | 1 | 4000 | 50.1% (inline 80%) |

What the runs did learn: the curriculum's no-decoy examples (≈65% accuracy
while decoys were rare). Each time, that accuracy collapsed back to 50% as
decoys reached 100%. The inline questions reached 77–80%, which is about what
lexical heuristics allow, not chaining.

**Control: plain associative recall** (`k1 v1 … k8 v8 ; ki → vi`, the
2-layer induction-head task). This architecture failed it too: 6–19%
accuracy after 1500–5500 steps, with 300- and 60-key pools. A stock
`nn.TransformerEncoder` of the same size was just as slow (≤22% at 1500
steps), so this is the scale and budget, not a bug in `model.py`. A
single-batch overfit test also passed (loss 9.7 → 0.008).

### Bugs found along the way (rows 1–6 were affected by bug 1)

1. **Concept identity broke across sentence positions.** booper's BPE
   pretokenizes on whitespace only, so `such.` (object, sentence-final) and
   `such` (subject) encode to different ids. A concept never matched itself
   between "Jo is a such." and "Every such is …", which made every early run
   unlearnable by construction. Fixed by splitting punctuation
   (`_WORD_OR_PUNCT`), with a regression test. **This matters for anyone
   doing word-level reasoning tasks on booper's tokenizer.**
2. **Shortcut in inline supervision.** True answers were always rule objects
   and false answers often weren't, so "did X appear after `is a`?" scored
   ~75%. Fixed in row 10.

## Early exit and accuracy vs loops

`results_d8_short.json` is the evaluator's output on the last diagnostic
model: 200 examples per hop, loops 1–12, ε as above. It is a pipeline check,
**not a result**. The model was trained on 6-sentence prompts and is
evaluated on 20, and it is at chance everywhere: per-loop accuracy is a
constant answer (all-true or all-false) that flips as the state is unrolled.

One observation does carry over. Beyond the trained `r = 3`, the hidden state
of a loop-trained-at-fixed-r model **does not settle**: its answer
distribution keeps moving, so convergence-based exit almost never fires (it
used 11.8–12.0 of 12 loops on average at every ε). Early exit presupposes
something like a fixed point; Huginn gets one by training with randomized
`r`, which `looped` here does (`--r-min 1 --r-max 8`).

## Why it fails, and what would answer the question

Every hop of this task needs a content-addressed lookup: "find the rule
whose subject is the concept I'm holding." From scratch, that is an
induction-head-style circuit. It forms after a phase transition that takes far
more examples than ~100–130k at batch 32. The associative-recall control
confirms this at this scale, before any logic is involved. Looping can only
help once a single hop is learnable, so on this budget the depth question
never comes up.

Options, cheapest first:

1. **Initialize the shared block from booper-pretrain**: d=512 × 8 layers,
   whose embeddings and attention already copy and match. One pretrained
   layer looped `r` times (retrofitted recurrence) plus a short fine-tune.
   This costs ~5–9 s/step here, so ~1.5 h per model for ~30k examples, and
   the weights would have to come from the public HF repo, not the live tree.
   This is the most likely to work on this box.
2. **A GPU hour.** The from-scratch plan as designed (rows 1 and 10) is
   cheap on a GPU. MQAR-style results suggest ~1–5M examples are enough at
   this size, about 100× what CPU allowed. The code runs unchanged; add
   `.to(device)`.
3. **Shrink the lookup.** Fewer distractor sentences and a smaller name pool
   make binding easier but weaken the depth test. That gives up the property
   this generator was built to have.

## Reproduce

```bash
uv venv && uv pip install -e ".[dev]"
.venv/bin/python -m experiments.latent_loop.prontoqa --hops 1 4 8 --n 1      # samples
nice -n 19 .venv/bin/python -m experiments.latent_loop.train --name looped \
    --n-blocks 2 --r-min 1 --r-max 8 --max-hops 4 --steps 3000 --threads 1
nice -n 19 .venv/bin/python -m experiments.latent_loop.train --name base_params \
    --n-blocks 2 --r-min 1 --r-max 1 --max-hops 4 --steps 3000 --threads 1
nice -n 19 .venv/bin/python -m experiments.latent_loop.train --name base_flops \
    --n-blocks 8 --r-min 1 --r-max 1 --max-hops 4 --steps 3000 --threads 1
nice -n 19 .venv/bin/python -m experiments.latent_loop.evaluate \
    --runs looped base_params base_flops --threads 3
```

Training logs and checkpoints for every run in the table were written to
`experiments/latent_loop/runs/` on jason's box. The repo-wide `.gitignore`
excludes `runs/`, so they aren't committed; the table carries the final
numbers.
