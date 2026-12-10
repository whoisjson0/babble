# booper-unhinged training data

`unhinged/build_data.py` builds the training data for **booper-unhinged**: a
`Qwen/Qwen2.5-0.5B` (base) fine-tune that acts as a funny, chaotic,
trash-talking Discord bot, served only in age-restricted channels. It
downloads public datasets, filters them, renders conversations in booper's
serving format, tokenizes them with the Qwen tokenizer and writes shards.

Data never goes into this repo. Everything is written under
`~/booper-unhinged/` (`data/` for the output, `work/` for downloads, caches
and spools, which are deleted after a successful build). Nothing is pushed
anywhere.

```bash
uv venv && uv pip install -e ".[dev,hf,pretrain]"
nice -n 19 .venv/bin/python unhinged/build_data.py            # build every unit + finalize + REPORT.md
# or in parallel processes over disjoint unit sets, then finalize:
nice -n 19 .venv/bin/python unhinged/build_data.py --units discord_dialogues_a --no-finalize &
nice -n 19 .venv/bin/python unhinged/build_data.py --units discord_dialogues_b --no-finalize &
nice -n 19 .venv/bin/python unhinged/build_data.py --units reddit,minecraft,conda,bash,roastme,jokes,cs2 --no-finalize
nice -n 19 .venv/bin/python unhinged/build_data.py --units image_reactions --no-finalize   # needs both discord units
nice -n 19 .venv/bin/python unhinged/build_data.py --skip-build                          # finalize existing spools
```

Units: `reddit, minecraft, conda, cs2, bash, roastme, jokes,
discord_dialogues_a, discord_dialogues_b, image_reactions`. The script uses
`OMP_NUM_THREADS` (default 3) for tokenizers/pyarrow/BLAS and renices itself
to 19, because the deploy box also runs the live bot. The build is resumable:
each source unit (one Reddit month, one dataset) is tokenized into
`work/spool/phaseN/<unit>.part*.npz` and marked done by `<unit>.json`; a
rerun skips done units. Never run the same unit in two processes at once.

Finalize verifies every spooled document (below), shuffles each phase
(seeded), caps it at its budget by dropping random documents, writes the
shards, and re-reads them to assert the special-token invariants.

## Output format (`unhinged_v1`)

```
~/booper-unhinged/data/
  phase1/shard_0000.npz ...   # ~20M tokens each
  phase2/ phase3/ phase4/
  vocab_counts.npy            # int64[151936], token-id counts over all phases
  manifest.json               # sources, phases, token counts, tokenizer, format version
  REPORT.md                   # per source/phase counts, filter drops, samples
```

Each shard holds:

| array | dtype | meaning |
| --- | --- | --- |
| `tokens` | uint32 | the concatenated tokens of many documents |
| `mask` | uint8 | 1 on tokens of an `assistant:` turn's text (incl. its trailing newline, or the eos after a final assistant turn), else 0 |
| `doc_starts` | int64 | offset of each document in `tokens` (first is 0) |

A document is one conversation (or one window of a long one), at most 1024
tokens:

```
user: <text>
assistant: <text>
user: <text>
assistant: <text><|endoftext|>
```

Turn lines are joined by `\n` (the prefixes are `babble.conversation`'s
`USER_PREFIX` / `ASSISTANT_PREFIX`), newlines inside a message become spaces,
and the document ends with Qwen's `<|endoftext|>` (id 151643). A document may
start with either role and nearly always ends with an assistant turn. The
role prefixes (`user:` / `assistant:`) are never trained (mask 0). Note the
tokenization: the space after `assistant:` is part of the first text token
(` lol`), so the serving prompt should end in `assistant:` with no trailing
space. Documents are shuffled within each phase before sharding (seeded).

### Special tokens

Message text is data. No `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`,
`<sep>`, `<bos>`, `<eos>` or other special-token string survives inside a
message. They are stripped at a message's edges (ChatML residue), and a
conversation with one mid-message is dropped (`conv_special_token`).
Discord-Dialogues' ChatML is parsed strictly (`parse_chatml`), so a stray
marker drops the row instead of silently truncating a message. On top of
that, the Qwen tokenizer is loaded with every added token marked special and
`encode_special_tokens=True`, so even if such a string got through it would
tokenize as plain text, never as a special id. The only special id in a
document is the final `<|endoftext|>`, appended by id. Finalize drops any
spooled document that breaks this and asserts it again over every finished
shard (the `shard_check` in `manifest.json` / `REPORT.md`).

## Sources and phases

Budgets (training runs at ~870 tok/s, ~250M tokens total): phase 1 ≤100M,
phase 2 ~50M, phase 3 ~10M, phase 4 ~90M. `manifest.json` and `REPORT.md`
record the actual totals.

| phase | source | how it is rendered |
| --- | --- | --- |
| 1 | Reddit comments + submissions from `open-index/arctic` (monthly parquet), subreddit allowlist below | reply chains rebuilt from `parent_id`; the post title (plus short self-text) opens the chain; assistant = speaker of the last message, cut back until that speaker has ≥2 turns |
| 2 | `declip/Minecraft-Server-Chat` (CC0) | chat windows of 6-20 messages, split on >10 min gaps; assistant = the most frequent speaker |
| 2 | CONDA Dota 2 chat (github.com/usydnlp/CONDA, train+valid+test CSV) | match windows of 6-20 utterances by `chatTime`; assistant = most frequent player slot |
| 2 | `facedev0/cs2-chat-toxicity-5m` (CC BY-NC 4.0, gated; 403s are retried every 5 min for up to 90 min, then skipped) | match windows of 6-20 lines like CONDA; a window with any `hate`/`sexual`/`threat` line is dropped; only `en`/`neutral` lines kept (`none`/`banter`/`insult`); `<player>` → `@user`, `<link>`/`<number>` removed, `<steamid>`/`<email>`/`<ip>`/`<address>` drop the window |
| 3 | `Taranosaurus/bash-org-archive.com` | IRC quotes with score above the median; `<nick>` lines become turns; assistant = last speaker |
| 3 | `gus-gustavo/reddit_roastme` | single turn: a synthesized "roast me" prompt (half with an `[image: a selfie]` tag) → the roast |
| 3 | `SocialGrep/one-million-reddit-jokes` | single turn: "tell me a joke"-style prompt → title + body; score ≥ 10, non-NSFW |
| 4 | `mookiezi/Discord-Dialogues` (revision `a8b2294…`, local HF cache) | `sft/vibe.py` `conversation_verdict` at `min_vibe 0.5`, `min_targets 1` (the normal end of `docs/reports/UNHINGED_DATA_2026-10-14.md`'s sweep; 0.75 was the strict end and gave too little). Read as two parallel units: rows past longctx-v2's range (6,701,929+) first, then longctx-v2's range, then the head; capped at ~88.5M tokens. GIF URLs become `[gif: ...]` tags via `sft/sft_longform.py` `rewrite_gifs` |
| 4 | synthetic image reactions (`unhinged/image_reactions.py`) | ~3% of phase 4 documents: `[image: <caption>]` (360 hand-written captions: food, pets, outfits, PC setups, memes, selfies) → a short in-character reaction; templates only, no API |

Multi-speaker rules: one participant is `assistant`, everyone else `user`;
consecutive same-role messages merge with a space; phases 1-2 need ≥2
assistant turns per document, phases 3-4 need ≥1. Usernames never appear:
`@mentions`, `u/name`, Discord mention markup and any participant's username
(or its de-numbered stem) become `@user`. Conversations over 1024 tokens are
split into consecutive windows that end on an assistant turn.

Reddit subreddit allowlist (also in `manifest.json`): copypasta, shitposting,
dankmemes, okbuddyretard, memes, me_irl, meirl, 2meirl4meirl, MemeEconomy,
comedyheaven, ihadastroke, PewdiepieSubmissions, teenagers, GlobalOffensive,
leagueoflegends, DotA2, Minecraft, gaming, pcmasterrace, Gamingcirclejerk,
Overwatch, FortNiteBR, apexlegends, Rainbow6, RocketLeague, VALORANT,
deadbydaylight. Threads whose submission is `over_18`, has `[R-18]` or "nsfw"
in the title, or cannot be found (this or the previous month) are dropped.
Each month's shards are downloaded, filtered to the allowlist with column
projection, and deleted one by one.

## Filters

Every rendered message of every source goes through these; `REPORT.md`
counts each drop by reason.

Message level (`msg_*`). A Reddit chain is cut at the first bad message,
a chat window just skips it, a single-turn example is dropped:

- deleted / removed / empty, **URL-only** (other URLs are stripped from the
  text; GIF URLs become tags first), **over 600 chars**;
- **bot spam**: bot authors (AutoModerator, `*bot`), "I am a bot" /
  "performed automatically" / removal notices, `!command`-style lines,
  mostly-digit lines;
- **copypasta spam**: an exact message (case/space-folded, ≥30 chars) is kept
  at most 50 times per build process (count-min sketch); shorter chat
  like "lol" or "gg" is exempt.
- Reddit comments at score ≤ −10 end the chain.

Conversation level (`conv_*`), any hit drops the whole conversation:

- **`babble.blocklist.Blocklist`**, used as is (one compiled alternation over
  the same `normalise()` form, checked equal to `Blocklist.hit` in the tests);
- **doxxing**: emails, phone numbers, street addresses, public IPv4 addresses
  (loopback/private ones are a classic bash.org joke, not dox);
- **sexual content involving minors**: sexual and minor keywords co-occurring
  anywhere in the conversation, plus terms that imply both on their own. In
  r/teenagers any sexual term drops the chain;
- **identity hate**: a group term (religion, ethnicity, sexuality, gender...)
  and a hostile term (hate, vermin, terrorists, deport, ...) in one message.
  Profanity, trash talk, roasting and crude humor are kept on purpose;
- roastme replies that name or identify a person (first names, u/, @,
  schools, "your instagram") and roast/joke replies that target an identity
  group are dropped.

CONDA's own rule: utterances labelled explicit/implicit toxic are dropped
only when they hit the blocklist (the rest of the trash talk stays).

## Tests

`tests/test_unhinged_data.py` covers the renderer and loss mask, windowing,
the message and conversation filters, Reddit chain decomposition, chat
windows, the IRC parser, the image-reaction generator and the shard writer /
manifest / report, with a toy tokenizer and no network.
