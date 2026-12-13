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
