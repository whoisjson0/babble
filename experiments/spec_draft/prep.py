"""Tokenize public Discord-Dialogues into draft-model training windows.

Each dialog yields one example: a random assistant turn as the reply, the
turns before it as booper's role transcript (``babble.conversation``), laid out
exactly as booper is prompted::

    <bos> user: ...\nassistant: ...\nuser: ... <sep> reply <eos>

The transcript is fitted to booper's token budget with the same helper the bot
uses, then the example is stored whole (uint16) with the index where the reply
starts; `train.py` cuts training windows out of it. Only the public
mookiezi/Discord-Dialogues parquet in the HF cache is read -- never any
``data/`` directory.

    python experiments/spec_draft/prep.py --tokenizer MODEL_DIR/tokenizer.json \
        --out artifacts/spec-draft/data --dialogs 600000
"""

from __future__ import annotations

import argparse
import glob
import os
import random
from pathlib import Path

import numpy as np

from babble.conversation import ConversationTurn, conversation_prompt_for_token_budget

PARQUET = os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--mookiezi--Discord-Dialogues/snapshots/*/data/train.parquet"
)


def chatml_turns(text: str) -> list[tuple[str, str]]:
    turns = []
    for chunk in text.split("<|im_start|>")[1:]:
        head, sep, rest = chunk.partition("\n")
        if not sep:
            continue
        role = head.strip()
        body = rest.split("<|im_end|>", 1)[0].strip()
        if role in ("user", "assistant") and body:
            turns.append((role, body))
    return turns


def example(turns, rng: random.Random, tok, budget: int, history_turns: int):
    """(prompt text, reply text) for one random assistant turn, or None."""
    idx = [i for i, (r, _) in enumerate(turns) if r == "assistant" and i > 0 and turns[i - 1][0] == "user"]
    if not idx:
        return None
    j = rng.choice(idx)
    hist: list[ConversationTurn] = []
    i = 0
    before = turns[: j - 1]
    # pair up alternating user/assistant turns before the current user message
    while i + 1 < len(before):
        if before[i][0] == "user" and before[i + 1][0] == "assistant":
            hist.append(ConversationTurn(before[i][1], before[i + 1][1]))
            i += 2
        else:
            i += 1
    current = turns[j - 1][1]
    hist = hist[-history_turns:]
    quick = "\n".join([f"user: {t.user}\nassistant: {t.assistant}" for t in hist] + [f"user: {current}"])
    if len(quick) <= budget:  # a token is at least ~1 char: certainly within budget, skip the fitter
        return quick, turns[j][1]
    try:
        prompt = conversation_prompt_for_token_budget(
            hist, current, max_turns=history_turns, max_chars=0, max_tokens=budget,
            token_count=lambda s: len(tok.encode(s, add_special_tokens=False).ids),
        )
    except ValueError:
        return None
    return prompt, turns[j][1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dialogs", type=int, default=600_000)
    ap.add_argument("--budget", type=int, default=1536, help="booper's prompt token budget")
    ap.add_argument("--history-turns", type=int, default=8)
    ap.add_argument("--max-reply", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    import pyarrow.parquet as pq
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(args.tokenizer)
    bos, sep, eos = (tok.token_to_id(t) for t in ("<bos>", "<sep>", "<eos>"))
    path = sorted(glob.glob(PARQUET))[0]
    pf = pq.ParquetFile(path)
    rng = random.Random(args.seed)
    groups = list(range(pf.num_row_groups))
    rng.shuffle(groups)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    toks: list[np.ndarray] = []
    starts: list[int] = []
    n = 0
    per_group = args.dialogs // len(groups) + 1
    for g in groups:
        texts = pf.read_row_group(g, columns=["text"]).column(0).to_pylist()
        rng.shuffle(texts)
        pairs = []
        for text in texts:
            if len(pairs) >= per_group:
                break
            ex = example(chatml_turns(text), rng, tok, args.budget, args.history_turns)
            if ex:
                pairs.append(ex)
        enc_p = tok.encode_batch([p for p, _ in pairs], add_special_tokens=False)
        enc_r = tok.encode_batch([r for _, r in pairs], add_special_tokens=False)
        for p, r in zip(enc_p, enc_r):
            r = r.ids[: args.max_reply]
            if not r:
                continue
            seq = [bos, *p.ids[-args.budget:], sep, *r, eos]
            toks.append(np.asarray(seq, dtype=np.uint16))
            starts.append(len(seq) - len(r) - 1)  # index of the first reply token
            n += 1
        print(f"group {g}: {n} examples", flush=True)
        if n >= args.dialogs:
            break
    lens = np.asarray([len(t) for t in toks], dtype=np.int64)
    offs = np.concatenate([[0], np.cumsum(lens)])
    np.save(out / "tokens.npy", np.concatenate(toks))
    np.save(out / "offsets.npy", offs)
    np.save(out / "reply_start.npy", np.asarray(starts, dtype=np.int64))
    reply = int(sum(len(t) - s for t, s in zip(toks, starts)))
    print(f"done: {n} examples, {int(offs[-1])} tokens, {reply} reply tokens (incl. eos)")


if __name__ == "__main__":
    main()
