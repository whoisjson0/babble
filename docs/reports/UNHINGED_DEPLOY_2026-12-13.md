# booper-unhinged deployed live (2026-12-13)

Code: PR #65 (merge 41d394d) pulled into `~/babble-live`; `babble-bot` restarted, `bot.ready` 23:27:52 UTC, commands synced: bench, pretend, unhinged.

Model: run `booper-u1` (Qwen2.5-0.5B full fine-tune, step 6254, unhinged_v1 export) at
`~/babble-live/artifacts/booper-u1/`.

| file | sha256 |
| --- | --- |
| model.safetensors | 7d8dc506fb8c43960ec245a62f1920decc8b1898b8ae4224e06466dfa3f3ec0c |
| native-int8.safetensors | converted on box (converter v1, cached by export fingerprint) |

Config: `.env` gained `BABBLE_UNHINGED_MODEL_DIR=/home/jason/babble-live/artifacts/booper-u1`
(previous `.env` at `~/babble-live/backups/unhinged-deploy-2026-12-13/env.bak`). The main
model, serve layout and train triggers are unchanged.

Runtime check: `NativeUnhingedGenerator` loads; replies 0.14–0.3 s; 45 tok/s decode (gates in PR #65).

Rollback: remove the `BABBLE_UNHINGED_MODEL_DIR` line and restart — `/unhinged on` then reports
the mode unavailable and every guild serves the normal model.

## Captioner (same day, PR #67, merge 4ff03e2)

`BABBLE_CAPTIONER=1` added to `.env` (previous at
`backups/unhinged-deploy-2026-12-13/env.pre-captioner.bak`); Pillow 13.0.0 installed into the live
venv. Model `florence-community/Florence-2-base` from the local HF cache, 2 threads, ~3.6 s/image
after a one-time ~20 s load. Restart `bot.ready` 23:39:09 UTC. Rollback: remove the line, restart.

## Preload (PR #68, merge 3b3347d)

Startup now loads booper-u1 and warms the captioner when any guild has the mode on
(`unhinged.preloaded seconds=7.25 generator=True captioner=True` at 00:03:17 UTC). `.env` gained
`BABBLE_CAPTIONER_THREADS=4` (~2.4 s/image); previous at `env.pre-preload.bak`. Bot RSS ~2.1 GB.

## Coherence surgery (2026-12-14)

Users found booper-u1 drifting into non sequiturs in longer chats. Diagnosis (no training):
sampling temperature was the main cause (about 20% non sequiturs at T 0.8, about 10% at T 0.5);
int8 quantization, prompt format and history length were ruled out (shortening history made it worse).

Deployed `booper-u1-a0.8-g1.6`: W = W_base + 0.8·(W_ft − W_base) against `Qwen/Qwen2.5-0.5B`,
with `model.norm.weight` × 1.6. That makes every logit 1.6× larger, so the unchanged T 0.8 serving code behaves like T 0.5.
Do NOT also lower the serving temperature (effective T 0.31, untested).

| | booper-u1 (T 0.8) | a0.8-g1.6 |
|---|---|---|
| coherence (0-2, 170 replies) | 1.21 | 1.58 |
| non sequiturs | 20% | 7% |
| tone (0-2) | 1.21 | 1.25 |
| wikitext-2 ppl | 57.4 | 42.0 |
| gates exact greedy / top-1 | 18/20 / 0.985 | 17/20 / 0.979 |

Grades come from a single model grader, run blind within each batch. Full write-up is at `~/booper-unhinged/surgery/REPORT.md` on this box.

- Backup of the outgoing model: `~/babble-live/backups/unhinged-surgery-2026-12-14/booper-u1/`
  (model.safetensors `7d8dc506…3f3ec0c`, native-int8 `b8b242bb…cdf609`).
- New `artifacts/booper-u1/`: model.safetensors `33d207f387723603067eb95244648793416fcf4f68ad77d30f193ed6a81b70dd`,
  native-int8.safetensors `cca336d2f6afd6cea150266d40d4ede8faad169778c6fa4a03b9c12ac3a5cc7f` (copied with `cp -p`, so no reconversion).
- Restarted 09:54 UTC. `unhinged.loaded runtime=native seconds=1.09` came first, then `bot.ready`, then `unhinged.preloaded generator=True captioner=True`.
- Smoke test against the live dir: "roast me" → "You look like you would be in a bad relationship with your mother."
- Rollback: `cp -p` the backup files back into `artifacts/booper-u1/`, then restart `babble-bot`.
