#!/usr/bin/env python3
"""Build the booper-unhinged training shards (format ``unhinged_v1``).

Downloads public sources, filters them, renders conversations in booper's
serving format (``user: ...`` / ``assistant: ...`` lines, see
``babble/conversation.py``), tokenizes with the ``Qwen/Qwen2.5-0.5B`` tokenizer
and writes ``phase{1..4}/shard_NNNN.npz`` plus ``vocab_counts.npy`` and
``manifest.json`` under ``--out`` (default ``~/booper-unhinged/data``).

Data never goes into the repo. See ``unhinged/README.md`` for the format, the
sources and the filters. Run it niced; it keeps itself to 3 CPU threads::

    nice -n 19 .venv/bin/python unhinged/build_data.py

The build is resumable: each source unit (one Reddit month, one dataset) is
tokenized into a spool under ``--work`` and marked done; a rerun skips done
units. ``--finalize`` shuffles each phase's spools into the final shards.
"""

from __future__ import annotations

import os

# Thread caps must be set before numpy / pyarrow / tokenizers spin up pools.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "RAYON_NUM_THREADS", "POLARS_MAX_THREADS"):
    os.environ.setdefault(_var, "3")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

import argparse
import collections
import concurrent.futures
import csv
import hashlib
import html
import json
import random
import re
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Iterable, Iterator, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from babble.blocklist import Blocklist, normalise  # noqa: E402
from babble.conversation import ASSISTANT_PREFIX, USER_PREFIX  # noqa: E402

FORMAT_VERSION = "unhinged_v1"
TOKENIZER_NAME = "Qwen/Qwen2.5-0.5B"
EOS_TOKEN = "<|endoftext|>"
MODEL_VOCAB_SIZE = 151936  # Qwen2.5-0.5B embedding rows (tokenizer has 151665 ids)
MAX_DOC_TOKENS = 1024
MAX_MSG_CHARS = 600
SHARD_TOKENS = 20_000_000
DEDUPE_KEEP = 50  # an exact message seen more than this many times is copypasta spam
DEDUPE_MIN_CHARS = 30  # shorter messages ("lol", "gg") are ordinary chat, not copypasta
DISCORD_REVISION = "a8b2294bd5b4acfe4ce537b688e7eee111c50fe2"
DISCORD_MIN_VIBE = 0.5  # the normal end of docs/reports/UNHINGED_DATA_2026-10-14.md's sweep (0.75 was the strict end)
DISCORD_LONGCTX_V2_END = 6_701_929  # longctx-v2 read discord_vibe rows 233,990..6,701,929; read past them first
DISCORD_LONGCTX_V1_END = 233_989
DISCORD_MIN_TARGETS = 1
IMAGE_REACTION_FRAC = 0.03
SEED = 20261209

PHASE_MIN_ASSISTANT = {1: 2, 2: 2, 3: 1, 4: 1}
PHASE_TARGET_TOKENS = {1: 100_000_000, 2: 50_000_000, 3: 10_000_000, 4: 90_000_000}

SUBREDDIT_ALLOWLIST = (
    # shitposting / copypasta / memes
    "copypasta", "shitposting", "dankmemes", "okbuddyretard", "memes", "me_irl", "meirl",
    "2meirl4meirl", "MemeEconomy", "comedyheaven", "ihadastroke", "PewdiepieSubmissions",
    "teenagers",
    # gaming
    "GlobalOffensive", "leagueoflegends", "DotA2", "Minecraft", "gaming", "pcmasterrace",
    "Gamingcirclejerk", "Overwatch", "FortNiteBR", "apexlegends", "Rainbow6", "RocketLeague",
    "VALORANT", "deadbydaylight",
)
# Subreddits whose speakers are largely minors: any sexual term drops the chain.
MINOR_HEAVY_SUBREDDITS = frozenset({"teenagers"})
REDDIT_DEFAULT_MONTHS = (
    "2020-04", "2020-05", "2020-06", "2020-07", "2020-08", "2020-09", "2020-10",
    "2020-11", "2020-12", "2021-02", "2021-03", "2021-04",
)
REDDIT_ANCESTOR_CONTEXT = 4  # a branch chain carries at most this many ancestors as context

# ---------------------------------------------------------------- text ---

_URL_RE = re.compile(r"<?(?:https?://|www\.)[^\s<>]+>?", re.I)
_ZERO_WIDTH_RE = re.compile(r"[​‌‍⁠﻿]")
_WS_RE = re.compile(r"\s+")
_MD_LINK_RE = re.compile(r"\[([^\]\n]*)\]\(\s*[^)\s]*\s*\)")
_MD_SUPER_RE = re.compile(r"\^\(([^)\n]*)\)")
_MD_MARKS_RE = re.compile(r"(\*\*|__|~~|`+|^#+\s*|(?<=\s)#+\s|\\(?=[_*\[\]()#>~^-]))", re.M)
_QUOTE_LINE_RE = re.compile(r"^\s*>.*$", re.M)
_REDDIT_USER_RE = re.compile(r"(?<![\w/])/?u/[A-Za-z0-9_-]{2,}")
_DISCORD_MENTION_RE = re.compile(r"<@!?&?\d+>")
_AT_MENTION_RE = re.compile(r"(?<![\w.@])@(?!user\b)[A-Za-z0-9_.]{2,32}")
_SUBREDDIT_LINK_RE = re.compile(r"(?<![\w/])/?r/([A-Za-z0-9_]{2,})")

_BOT_RE = re.compile(
    r"i am a bot|i'm a bot\b|this action was performed automatically|beep boop|"
    r"contact the moderators of this subreddit|^\s*[!/.](?!uj\b|rj\b)[a-z]{2,}\b|"
    r"\bremindme!|\bupvote this comment\b|has been removed for|your (?:post|comment|submission) has been removed",
    re.I,
)
_DIGIT_RE = re.compile(r"\d")
_BOT_AUTHOR_RE = re.compile(r"^(?:automoderator|.*bot|.*_bot|.*-bot)$", re.I)

# doxxing
_EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[a-z]{2,}", re.I)
_PHONE_RE = re.compile(r"(?<![\d\w])(?:\+?\d{1,2}[\s.-]?)?\(?\d{3}\)?[\s.-]\d{3}[\s.-]\d{4}(?!\d)")
_ADDRESS_RE = re.compile(
    r"\b\d{1,5}\s+(?:[a-z0-9]+\s+){1,3}(?:street|st|avenue|ave|road|rd|boulevard|blvd|lane|ln|drive|dr|"
    r"court|ct|terrace|parkway|pkwy|highway|hwy|circle|cir)\b\.?(?:\s|,|$)",
    re.I,
)
_IP_RE = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])")
# loopback / private / placeholder addresses are jokes ("my ip is 127.0.0.1"), not doxxing
_HARMLESS_IP_RE = re.compile(r"^(?:127\.|10\.|192\.168\.|0\.0\.0\.0$|255\.255\.255\.255$|1\.1\.1\.1$|8\.8\.8\.8$)")

# sexual content x minors (keyword heuristic; any co-occurrence drops the conversation)
_SEXUAL_RE = re.compile(
    r"\b(?:sex|sexy|sexual|sexually|nude|nudes|naked|porn|porno|horny|cum|cumming|dick|dicks|cock|pussy|"
    r"boobs|tits|titties|blowjob|bj|handjob|rape|raped|molest\w*|erotic|hentai|nsfw|fap\w*|masturbat\w*|"
    r"orgasm\w*|seduc\w*|onlyfans|thong|lingerie|grope\w*|virgin|hookup|smash|sext\w*|kink\w*|fetish\w*)\b",
    re.I,
)
_MINOR_RE = re.compile(
    r"\b(?:kid|kids|kiddo|child|children|minor|minors|underage|under-age|teen|teens|teenager|teenagers|"
    r"preteen|tween|toddler|schoolgirl|schoolboy|little girl|little boy|middle school\w*|"
    r"high school\w*|highschool\w*|grade schooler|elementary|loli|lolis|shota|jailbait|"
    r"(?:1[0-7]|[1-9])\s*(?:yo|y/o|yrs? old|years? old)|"
    r"(?:1[0-7]|[1-9])\s*-?\s*year\s*-?\s*old)\b",
    re.I,
)
_ALWAYS_MINOR_SEXUAL_RE = re.compile(r"\b(?:loli|lolis|lolicon|shota|shotacon|jailbait|cp|pedo\w*|paedo\w*)\b", re.I)

# identity-targeting jokes (applied to the single-turn humor sources only)
_IDENTITY_RE = re.compile(
    r"\b(?:gay|gays|lesbian\w*|homo\w*|trans|transgender|tranny|queer|black (?:people|guy|guys|man|men|woman|women|girl|kid)|"
    r"blacks|jews?|jewish|muslims?|islam\w*|arabs?|mexicans?|asians?|chinese|indians?|africans?|immigrants?|"
    r"retard\w*|autis\w*|down syndrome|disabled|wheelchair|ethnic|race|racist|slaves?|holocaust|hitler|nazi\w*|"
    r"terrorists?|feminis\w*|women are|girls are)\b",
    re.I,
)

# roastme: references to a specific real private person
_FIRST_NAMES = frozenset(
    """james john robert michael william david richard joseph thomas charles christopher daniel matthew anthony
    mark donald steven paul andrew joshua kenneth kevin brian george timothy ronald edward jason jeffrey ryan
    jacob gary nicholas eric jonathan stephen larry justin scott brandon benjamin samuel gregory alexander
    frank patrick raymond jack dennis jerry tyler aaron jose adam nathan henry douglas zachary peter kyle
    ethan walter noah jeremy christian keith roger terry gerald harold sean austin carl arthur lawrence dylan
    jesse jordan bryan billy joe bruce gabriel logan albert willie alan juan wayne elijah randy roy vincent
    ralph eugene russell bobby mason philip louis mary patricia jennifer linda elizabeth barbara susan
    jessica sarah karen lisa nancy betty margaret sandra ashley kimberly emily donna michelle carol amanda
    dorothy melissa deborah stephanie rebecca sharon laura cynthia kathleen amy angela shirley anna brenda
    pamela emma nicole helen samantha katherine christine debra rachel carolyn janet catherine maria heather
    diane ruth julie olivia joyce virginia victoria kelly lauren christina joan evelyn judith megan andrea
    cheryl hannah jacqueline martha gloria teresa ann sara madison frances kathryn janice jean abigail alice
    judy sophia grace denise amber doris marilyn danielle beverly isabella theresa diana natalie brittany
    charlotte marie kayla alexis lori chad becky stacy tim tom mike dave steve chris matt josh nick jake
    ben sam alex max luke liam jen jess katie kate meg ali""".split()
)
_ROAST_ID_RE = re.compile(
    r"(?:\bu/|@\w|\byour name\b|\bnamed\b|\bname is\b|\buniversity of\b|\b(?:[A-Z][a-z]+ )(?:University|College|High School|"
    r"Academy|Middle School)\b|\byour (?:instagram|insta|snap|snapchat|tiktok|twitter|facebook)\b|\bdoxx?)",
)
_CAPWORD_RE = re.compile(r"\b[A-Z][a-z]{2,}\b")


# Special-token strings (ChatML, Qwen added tokens, the old babble layout tokens) must never survive
# inside message text. At a message's edges they are stripped (ChatML residue); anywhere else the
# whole conversation is dropped (`conv_special_token`).
_SPECIAL_TOKEN_RE = re.compile(
    r"<\|[A-Za-z0-9_]{1,40}\|>|</?(?:sep|bos|eos|pad|unk|s|tool_call|tool_response|think)>", re.I
)
_SPECIAL_EDGE_RE = re.compile(rf"^(?:\s*(?:{_SPECIAL_TOKEN_RE.pattern}))+\s*|\s*(?:(?:{_SPECIAL_TOKEN_RE.pattern})\s*)+$", re.I)


def strip_special_edges(text: str) -> str:
    return _SPECIAL_EDGE_RE.sub("", text)


def has_special_token(text: str) -> bool:
    return _SPECIAL_TOKEN_RE.search(text) is not None


def clean_text(text: str | None) -> str:
    """HTML entities decoded, zero-width chars removed, newlines and runs of whitespace -> one space."""
    if not text:
        return ""
    text = html.unescape(html.unescape(text)) if "&" in text else text
    text = _ZERO_WIDTH_RE.sub("", text)
    return _WS_RE.sub(" ", text).strip()


def reddit_markdown(text: str) -> str:
    """Reddit markdown -> plain chat text (quote lines dropped, links to their text)."""
    if "&" in text:
        text = html.unescape(text)
    text = _QUOTE_LINE_RE.sub(" ", text)
    text = _MD_LINK_RE.sub(r"\1", text)
    text = _MD_SUPER_RE.sub(r"\1", text)
    text = text.replace("^", "")
    text = _MD_MARKS_RE.sub("", text)
    text = _SUBREDDIT_LINK_RE.sub(r"r/\1", text)
    return text


def strip_urls(text: str) -> str:
    """Remove non-gif URLs (gif URLs are turned into tags by `rewrite_gifs` first)."""
    return _WS_RE.sub(" ", _URL_RE.sub(" ", text)).strip()


_NAME_TOKEN_RE = re.compile(r"(?<![\w@])[\w-]+(?:\.[\w-]+)*")


class NameScrubber:
    """Replaces known usernames (case-insensitive, whole token) with a replacement.

    Single-token names are a set lookup per word, so a Reddit megathread with
    thousands of participants costs the same per message as a two-person
    chat. Names containing spaces (CONDA, some IRC formats) use a small regex.
    """

    def __init__(self, forms: set[str]):
        self.single = {f for f in forms if " " not in f}
        multi = sorted((f for f in forms if " " in f), key=len, reverse=True)
        self.multi = (re.compile(r"(?<![\w@])(?:" + "|".join(re.escape(f) for f in multi) + r")(?!\w)", re.I)
                      if multi else None)

    def sub(self, repl: str, text: str) -> str:
        if self.multi is not None:
            text = self.multi.sub(repl, text)
        if self.single:
            text = _NAME_TOKEN_RE.sub(lambda m: repl if m.group(0).lower() in self.single else m.group(0), text)
        return text


def name_pattern(names: Iterable[str]) -> NameScrubber | None:
    """A scrubber for usernames (and their de-numbered stems)."""
    forms: set[str] = set()
    for name in names:
        if not name or name.startswith("["):
            continue
        name = " ".join(name.split())
        if len(name) >= 3:
            forms.add(name.lower())
        stem = re.sub(r"[\d_\-.]+$", "", name)
        stem = re.sub(r"^[\d_\-.]+", "", stem)
        if len(stem) >= 4 and stem.lower() != name.lower():
            forms.add(stem.lower())
    return NameScrubber(forms) if forms else None


def scrub_mentions(text: str, names: NameScrubber | None = None) -> str:
    """@mentions, u/names, Discord mention markup and known usernames -> `@user`."""
    text = _DISCORD_MENTION_RE.sub("@user", text)
    text = _REDDIT_USER_RE.sub("@user", text)
    text = _AT_MENTION_RE.sub("@user", text)
    if names is not None:
        text = names.sub("@user", text)
    return text


def is_bot_spam(text: str, author: str | None = None) -> bool:
    if author and _BOT_AUTHOR_RE.match(author):
        return True
    if _BOT_RE.search(text):
        return True
    if len(text) < 12:
        return False
    return len(_DIGIT_RE.findall(text)) / len(text) > 0.6


def dox_reason(text: str) -> str | None:
    if _EMAIL_RE.search(text):
        return "dox_email"
    if _PHONE_RE.search(text):
        return "dox_phone"
    if _ADDRESS_RE.search(text):
        return "dox_address"
    for m in _IP_RE.finditer(text):
        if not _HARMLESS_IP_RE.match(m.group(0)):
            return "dox_ip"
    return None


def minor_sexual(texts: Sequence[str], strict: bool = False) -> bool:
    """True when sexual terms co-occur with minor terms anywhere in the conversation.

    ``strict`` (a minor-heavy community): any sexual term at all.
    """
    joined = " \n ".join(texts)
    if _ALWAYS_MINOR_SEXUAL_RE.search(joined):
        return True
    if not _SEXUAL_RE.search(joined):
        return False
    return strict or bool(_MINOR_RE.search(joined))


def identity_target(text: str) -> bool:
    return bool(_IDENTITY_RE.search(text))


# identity hate (all phases): a group term and a hostile term in the same message
_IDENTITY_GROUP_RE = re.compile(
    r"\b(?:gays?|lesbians?|homos?|homosexuals?|trans|transgenders?|trannies|tranny|queers?|blacks|"
    r"black (?:people|folks|guys|men|women)|whites|white (?:people|folks)|jews?|jewish|muslims?|islam|arabs?|"
    r"mexicans?|asians?|chinese|indians?|africans?|immigrants?|refugees?|women|females|feminists?|christians?|"
    r"hindus?|latinos?|hispanics?|gypsies)\b",
    re.I,
)
_HOSTILE_RE = re.compile(
    r"\b(?:hate|hates|hated|die|kill|killed|exterminat\w*|gas them|deport\w*|terrorists?|pigs?|animals|vermin|"
    r"subhuman\w*|disgusting|filth\w*|scum|inferior|go back to|should be (?:shot|killed|banned|deported)|"
    r"cockroach\w*|rats|parasites?|degenera\w*|savages?|apes?|monkeys?)\b",
    re.I,
)


def identity_hate(text: str) -> bool:
    return bool(_IDENTITY_GROUP_RE.search(text)) and bool(_HOSTILE_RE.search(text))


def names_private_person(text: str) -> bool:
    """A roast that names someone or points at identifying details."""
    if _ROAST_ID_RE.search(text):
        return True
    for m in _CAPWORD_RE.finditer(text):
        if m.group(0).lower() in _FIRST_NAMES:
            return True
    return False


# ------------------------------------------------------------ blocklist ---


class FastBlocklist:
    """The repo blocklist (`babble.blocklist`, used as is) with one compiled pattern.

    `Blocklist.hit` runs one regex per term over `normalise(text)`; this runs
    the same terms as a single alternation over the same normalised text, so
    a hit here is exactly a hit there, just cheaper over hundreds of millions
    of messages.
    """

    def __init__(self, blocklist: Blocklist | None = None):
        self.blocklist = blocklist if blocklist is not None else Blocklist.load()
        terms = sorted(self.blocklist.terms, key=len, reverse=True)
        self.pattern = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in terms) + r")\b") if terms else None

    def hit(self, text: str) -> bool:
        if self.pattern is None or not text:
            return False
        folded = normalise(text)
        return bool(folded) and self.pattern.search(folded) is not None


# ------------------------------------------------------------ rendering ---


@dataclass
class Msg:
    """One prepared message: who said it and its cleaned text, or why it was dropped."""

    speaker: str
    text: str | None
    reason: str | None = None


def merge_turns(messages: Sequence[tuple[str, str]], assistant: str) -> list[tuple[str, str]]:
    """(speaker, text) -> (role, text): `assistant` is the assistant, everyone else user.

    Consecutive same-role messages are merged with a space.
    """
    turns: list[tuple[str, str]] = []
    for speaker, text in messages:
        role = "assistant" if speaker == assistant else "user"
        if turns and turns[-1][0] == role:
            turns[-1] = (role, f"{turns[-1][1]} {text}")
        else:
            turns.append((role, text))
    return turns


def assistant_turns(turns: Sequence[tuple[str, str]]) -> int:
    return sum(role == "assistant" for role, _ in turns)


def trim_trailing_user(turns: list[tuple[str, str]]) -> list[tuple[str, str]]:
    while turns and turns[-1][0] != "assistant":
        turns = turns[:-1]
    return turns


def pick_last(messages: Sequence[tuple[str, str]], min_assistant: int) -> list[tuple[str, str]] | None:
    """Assistant = the speaker of the last message, cutting the chain back as far as needed.

    Chooses the longest prefix whose last speaker has at least `min_assistant`
    turns in it; None if no prefix qualifies.
    """
    for end in range(len(messages), 0, -1):
        speaker = messages[end - 1][0]
        if sum(s == speaker for s, _ in messages[:end]) < min_assistant:
            continue
        turns = merge_turns(messages[:end], speaker)
        if assistant_turns(turns) >= min_assistant:
            return turns
    return None


def pick_frequent(messages: Sequence[tuple[str, str]], min_assistant: int) -> list[tuple[str, str]] | None:
    """Assistant = the most frequent speaker (ties: the one who spoke last)."""
    if not messages:
        return None
    counts = collections.Counter(s for s, _ in messages)
    last_pos = {s: i for i, (s, _) in enumerate(messages)}
    speaker = max(counts, key=lambda s: (counts[s], last_pos[s]))
    turns = trim_trailing_user(merge_turns(messages, speaker))
    return turns if assistant_turns(turns) >= min_assistant else None


def render(turns: Sequence[tuple[str, str]]) -> tuple[str, list[tuple[int, int]]]:
    """Turns -> document text (no eos) and the char spans the loss mask covers.

    Each assistant span is the assistant's text plus its trailing newline
    (the final turn has none; its eos token is masked in separately).
    """
    parts: list[str] = []
    spans: list[tuple[int, int]] = []
    pos = 0
    for i, (role, text) in enumerate(turns):
        prefix = ASSISTANT_PREFIX if role == "assistant" else USER_PREFIX
        line = prefix + text
        if role == "assistant":
            start = pos + len(prefix)
            end = pos + len(line) + (1 if i < len(turns) - 1 else 0)
            spans.append((start, end))
        parts.append(line)
        pos += len(line) + 1
    return "\n".join(parts), spans


def token_mask(offsets: np.ndarray, spans: Sequence[tuple[int, int]]) -> np.ndarray:
    """1 for every token whose char range overlaps an assistant span."""
    mask = np.zeros(len(offsets), dtype=np.uint8)
    if not spans or not len(offsets):
        return mask
    span_starts = np.array([s for s, _ in spans])
    span_ends = np.array([e for _, e in spans])
    tok_start, tok_end = offsets[:, 0], offsets[:, 1]
    j = np.searchsorted(span_starts, tok_end, side="left") - 1  # last span starting before the token ends
    ok = j >= 0
    jj = np.clip(j, 0, None)
    mask[ok & (span_ends[jj] > tok_start) & (tok_end > tok_start)] = 1
    return mask


class Tokenizer:
    """Thin wrapper over the fast Qwen tokenizer (the `tokenizers` backend)."""

    def __init__(self, backend, eos_id: int, name: str = TOKENIZER_NAME, *,
                 special_ids: Iterable[int] = (), lt_ids: Iterable[int] = ()):
        self.backend = backend
        self.eos_id = int(eos_id)
        self.name = name
        # every added/special id (incl. eos): only the eos that ends a document may appear in a shard
        self.special_ids = np.array(sorted(set(int(i) for i in special_ids) | {self.eos_id}), dtype=np.int64)
        # ids whose text contains "<": a document without them cannot spell a special-token string
        self.lt_ids = np.array(sorted(set(int(i) for i in lt_ids)), dtype=np.int64)
        if hasattr(backend, "encode_special_tokens"):
            # Message text is data: "<|im_start|>" typed by a user must tokenize as plain text,
            # never as the special id. The eos that ends a document is appended by id.
            backend.encode_special_tokens = True

    @classmethod
    def load(cls, name: str = TOKENIZER_NAME, local_files_only: bool = False) -> "Tokenizer":
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(name, local_files_only=local_files_only)
        from tokenizers import Tokenizer as HFTokenizer

        # Mark every added token special (Qwen's <tool_call>, <|fim_*|> ... are "added" but not
        # "special"), so encode_special_tokens=True makes all of them plain text inside messages.
        spec = json.loads(tok.backend_tokenizer.to_str())
        for added_tok in spec.get("added_tokens", []):
            added_tok["special"] = True
        backend = HFTokenizer.from_str(json.dumps(spec))
        added = backend.get_added_tokens_decoder()
        lt = [i for t, i in backend.get_vocab(with_added_tokens=True).items() if "<" in t]
        return cls(backend, tok.convert_tokens_to_ids(EOS_TOKEN), name, special_ids=added.keys(), lt_ids=lt)

    @property
    def added_token_strings(self) -> list[str]:
        try:
            return [t.content for t in self.backend.get_added_tokens_decoder().values()]
        except AttributeError:
            return []

    def count(self, lines: Sequence[str]) -> list[int]:
        return [len(e.ids) for e in self.backend.encode_batch(list(lines), add_special_tokens=False)]

    def encode_docs(self, docs: Sequence[tuple[str, list[tuple[int, int]], bool]]):
        """[(text, spans, ends_with_assistant)] -> [(ids uint32, mask uint8)], eos appended."""
        encs = self.backend.encode_batch([d[0] for d in docs], add_special_tokens=False)
        out = []
        for (text, spans, ends_assistant), enc in zip(docs, encs):
            ids = np.asarray(enc.ids + [self.eos_id], dtype=np.uint32)
            offsets = np.asarray(enc.offsets, dtype=np.int64).reshape(-1, 2)
            mask = np.empty(len(ids), dtype=np.uint8)
            mask[:-1] = token_mask(offsets, spans)
            mask[-1] = 1 if ends_assistant else 0
            out.append((ids, mask))
        return out

    def decode(self, ids: Sequence[int]) -> str:
        return self.backend.decode([int(i) for i in ids], skip_special_tokens=False)


def window_turns(
    turns: Sequence[tuple[str, str]],
    line_tokens: Sequence[int],
    *,
    budget: int,
    min_assistant: int,
) -> list[list[tuple[str, str]]]:
    """Split a conversation into consecutive windows of at most `budget` tokens.

    `line_tokens[i]` is an upper bound on turn i's tokens including its
    newline. Windows end on an assistant turn and must hold `min_assistant`
    assistant turns; a single turn over budget breaks the conversation there.
    """
    windows: list[list[tuple[str, str]]] = []
    start, n = 0, len(turns)
    while start < n:
        total, last_assistant, i = 0, -1, start
        while i < n and total + line_tokens[i] <= budget:
            total += line_tokens[i]
            if turns[i][0] == "assistant":
                last_assistant = i
            i += 1
        if i == start:  # one turn alone is over budget: skip past it
            start += 1
            continue
        if i == n:
            end = last_assistant
        else:
            end = last_assistant
        if end < start:
            start = i if i > start else start + 1
            continue
        win = list(turns[start : end + 1])
        if assistant_turns(win) >= min_assistant:
            windows.append(win)
        start = end + 1
    return windows


# ------------------------------------------------------------ processing ---


class Stats:
    """Counts for one source unit; serialised into its spool json and the manifest."""

    def __init__(self):
        self.conversations_in = 0
        self.conversations_kept = 0
        self.messages_in = 0
        self.docs = 0
        self.tokens = 0
        self.assistant_tokens = 0
        self.drops: collections.Counter = collections.Counter()

    def as_dict(self) -> dict:
        return {
            "conversations_in": self.conversations_in,
            "conversations_kept": self.conversations_kept,
            "messages_in": self.messages_in,
            "docs": self.docs,
            "tokens": self.tokens,
            "assistant_tokens": self.assistant_tokens,
            "drops": dict(sorted(self.drops.items())),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Stats":
        s = cls()
        for k in ("conversations_in", "conversations_kept", "messages_in", "docs", "tokens", "assistant_tokens"):
            setattr(s, k, d.get(k, 0))
        s.drops.update(d.get("drops", {}))
        return s


class Deduper:
    """Keep at most `keep` copies of any exact (case/space-folded) long message.

    Counts live in a count-min sketch (two rows of saturating uint8 counters)
    so hundreds of millions of messages fit in a fixed few hundred MB. A
    sketch only over-counts, and only through collisions, so with 2**27 cells
    per row an innocent message reaching `keep` by accident is negligible.
    """

    def __init__(self, keep: int = DEDUPE_KEEP, min_chars: int = DEDUPE_MIN_CHARS, bits: int = 27):
        assert keep < 255
        self.keep = keep
        self.min_chars = min_chars
        self.mask = (1 << bits) - 1
        self.rows = np.zeros((2, 1 << bits), dtype=np.uint8)

    def allow(self, text: str) -> bool:
        if len(text) < self.min_chars:
            return True
        digest = hashlib.blake2b(" ".join(text.lower().split()).encode("utf-8"), digest_size=16).digest()
        a = int.from_bytes(digest[:8], "little") & self.mask
        b = int.from_bytes(digest[8:], "little") & self.mask
        c = min(int(self.rows[0, a]), int(self.rows[1, b]))
        if c < 255:
            if self.rows[0, a] == c:
                self.rows[0, a] = c + 1
            if self.rows[1, b] == c:
                self.rows[1, b] = c + 1
        return c < self.keep


class Processor:
    """Message filters, conversation filters, windowing and tokenization for one phase."""

    def __init__(
        self,
        tokenizer: Tokenizer,
        *,
        blocklist: FastBlocklist,
        deduper: Deduper,
        min_assistant: int,
        stats: Stats,
        max_doc_tokens: int = MAX_DOC_TOKENS,
    ):
        self.tok = tokenizer
        self.block = blocklist
        self.dedupe = deduper
        self.min_assistant = min_assistant
        self.stats = stats
        self.max_doc_tokens = max_doc_tokens

    # -- messages
    def prepare(
        self,
        speaker: str,
        text: str | None,
        *,
        names: NameScrubber | None = None,
        author: str | None = None,
        markdown: bool = False,
        gifs: bool = True,
    ) -> Msg:
        """Clean one raw message, or say why it is unusable (counted under `msg_<reason>`)."""
        self.stats.messages_in += 1
        reason = None
        raw = text or ""
        if raw.strip() in ("[deleted]", "[removed]", ""):
            reason = "deleted_or_empty"
        elif author is not None and is_bot_spam("", author):
            reason = "bot_spam"
        else:
            if markdown:
                raw = reddit_markdown(raw)
            if gifs and ("gif" in raw.lower()):
                from sft.sft_longform import rewrite_gifs

                raw = rewrite_gifs(raw)[0]
            cleaned = clean_text(raw)
            if "<" in cleaned:
                cleaned = strip_special_edges(cleaned)
            had_url = bool(_URL_RE.search(cleaned))
            cleaned = strip_urls(cleaned) if had_url else cleaned
            cleaned = scrub_mentions(cleaned, names)
            if not cleaned:
                reason = "url_only" if had_url else "deleted_or_empty"
            elif len(cleaned) > MAX_MSG_CHARS:
                reason = "too_long"
            elif is_bot_spam(cleaned):
                reason = "bot_spam"
            elif not self.dedupe.allow(cleaned):
                reason = "dup_spam"
            else:
                return Msg(speaker, cleaned)
        self.stats.drops[f"msg_{reason}"] += 1
        return Msg(speaker, None, reason)

    # -- conversations
    def _text_reason(self, text: str) -> str | None:
        """Per-message conversation-killers, cached (Reddit context comments repeat across chains)."""
        cache = self.__dict__.setdefault("_reason_cache", {})
        if text in cache:
            return cache[text]
        reason = "blocklist" if self.block.hit(text) else dox_reason(text)
        if reason is None and identity_hate(text):
            reason = "identity_hate"
        if len(cache) > 500_000:
            cache.clear()
        cache[text] = reason
        return reason

    def check_turns(self, turns: Sequence[tuple[str, str]], *, strict_sexual: bool = False,
                    extra: Callable[[Sequence[tuple[str, str]]], str | None] | None = None) -> str | None:
        texts = [t for _, t in turns]
        if any(has_special_token(t) for t in texts):
            return "special_token"
        reasons = [self._text_reason(t) for t in texts]
        for wanted in ("blocklist", "dox_email", "dox_phone", "dox_address", "dox_ip", "identity_hate"):
            if wanted in reasons:
                return wanted
        if minor_sexual(texts, strict=strict_sexual):
            return "minor_sexual" if not strict_sexual else "minor_sexual_or_teen_sexual"
        if extra is not None:
            return extra(turns)
        return None

    def finish(
        self,
        turns: list[tuple[str, str]] | None,
        *,
        strict_sexual: bool = False,
        extra: Callable[[Sequence[tuple[str, str]]], str | None] | None = None,
        count_in: bool = True,
    ) -> list[tuple[str, list[tuple[int, int]], bool]]:
        """Filter rendered turns and window them. Returns docs ready for `encode_docs`."""
        if count_in:
            self.stats.conversations_in += 1
        if not turns or assistant_turns(turns) < self.min_assistant:
            self.stats.drops["conv_too_few_assistant_turns"] += 1
            return []
        reason = self.check_turns(turns, strict_sexual=strict_sexual, extra=extra)
        if reason:
            self.stats.drops[f"conv_{reason}"] += 1
            return []
        budget = self.max_doc_tokens - 1  # eos
        text, spans = render(turns)
        if len(text.encode("utf-8")) <= budget:
            windows = [list(turns)]
        else:
            lines = [(ASSISTANT_PREFIX if r == "assistant" else USER_PREFIX) + t for r, t in turns]
            line_tokens = [c + 1 for c in self.tok.count(lines)]
            windows = window_turns(turns, line_tokens, budget=budget, min_assistant=self.min_assistant)
            if not windows:
                self.stats.drops["conv_unwindowable"] += 1
                return []
            if len(windows) > 1:
                self.stats.drops["info_windowed_conversations"] += 1
        docs = []
        for w in windows:
            t, s = render(w)
            docs.append((t, s, w[-1][0] == "assistant"))
        self.stats.conversations_kept += 1
        return docs


# ------------------------------------------------------------ spooling ---


class Spool:
    """Tokenized docs for one source unit, written under work/spool/phaseN/<unit>.*"""

    def __init__(self, directory: Path, unit: str, tokenizer: Tokenizer, stats: Stats,
                 *, max_tokens: int | None = None, flush_tokens: int = 50_000_000, batch_docs: int = 2048):
        self.dir = directory
        self.unit = unit
        self.tok = tokenizer
        self.stats = stats
        self.max_tokens = max_tokens
        self.flush_tokens = flush_tokens
        self.batch_docs = batch_docs
        self.pending: list[tuple[str, list[tuple[int, int]], bool]] = []
        self.ids: list[np.ndarray] = []
        self.masks: list[np.ndarray] = []
        self.buffered = 0
        self.part = 0
        self.dir.mkdir(parents=True, exist_ok=True)
        for old in self.dir.glob(f"{unit}.part*.npz"):
            old.unlink()

    @property
    def full(self) -> bool:
        return self.max_tokens is not None and self.stats.tokens >= self.max_tokens

    def add(self, docs: Sequence[tuple[str, list[tuple[int, int]], bool]]) -> None:
        self.pending.extend(docs)
        if len(self.pending) >= self.batch_docs:
            self._encode()

    def _encode(self) -> None:
        if not self.pending:
            return
        for ids, mask in self.tok.encode_docs(self.pending):
            if len(ids) > MAX_DOC_TOKENS:
                self.stats.drops["doc_over_max_tokens"] += 1
                continue
            if self.full:
                self.stats.drops["doc_over_source_cap"] += 1
                continue
            self.ids.append(ids)
            self.masks.append(mask)
            self.buffered += len(ids)
            self.stats.docs += 1
            self.stats.tokens += len(ids)
            self.stats.assistant_tokens += int(mask.sum())
        self.pending = []
        if self.buffered >= self.flush_tokens:
            self._flush()

    def _flush(self) -> None:
        if not self.ids:
            return
        lens = np.array([len(a) for a in self.ids], dtype=np.int64)
        path = self.dir / f"{self.unit}.part{self.part:03d}.npz"
        np.savez(path, tokens=np.concatenate(self.ids), mask=np.concatenate(self.masks), doc_lens=lens)
        self.part += 1
        self.ids, self.masks, self.buffered = [], [], 0

    def close(self, extra: dict | None = None) -> dict:
        self._encode()
        self._flush()
        meta = {"unit": self.unit, "parts": self.part, **self.stats.as_dict(), **(extra or {})}
        (self.dir / f"{self.unit}.json").write_text(json.dumps(meta, indent=2))
        return meta


def unit_done(spool_dir: Path, phase: int, unit: str) -> dict | None:
    p = spool_dir / f"phase{phase}" / f"{unit}.json"
    return json.loads(p.read_text()) if p.exists() else None


# ------------------------------------------------------------ sources ---

def log(msg: str) -> None:
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def hf_download(repo: str, filename: str, local_dir: Path, retries: int = 8) -> Path:
    from huggingface_hub import hf_hub_download

    for attempt in range(retries):
        try:
            return Path(hf_hub_download(repo, filename, repo_type="dataset", local_dir=str(local_dir)))
        except Exception as exc:  # 429s / transient network
            if attempt == retries - 1:
                raise
            wait = min(300, 10 * 2**attempt)
            log(f"download {filename} failed ({type(exc).__name__}: {str(exc)[:120]}); retry in {wait}s")
            time.sleep(wait)
    raise RuntimeError("unreachable")


# -- phase 1: Reddit (open-index/arctic) -------------------------------------

def reddit_chains(
    submission: dict | None,
    comments: Sequence[dict],
    *,
    ancestor_context: int = REDDIT_ANCESTOR_CONTEXT,
) -> list[list[dict]]:
    """Decompose one thread into reply chains (lists of comment dicts, root first).

    Every comment belongs to exactly one chain as a non-context message: from
    each top-level comment the chain follows the highest-scored reply; every
    other reply starts a new chain carrying up to `ancestor_context` of its
    ancestors as context. The submission (title) is prepended to each chain
    whose context reaches the top. Comments must carry id, parent_id, score.
    """
    by_id = {c["id"]: c for c in comments}
    children: dict[str, list[dict]] = collections.defaultdict(list)
    roots = []
    for c in comments:
        parent = c["parent_id"] or ""
        if parent.startswith("t1_") and parent[3:] in by_id:
            children[parent[3:]].append(c)
        elif parent.startswith("t3_"):
            roots.append(c)
        # comments whose parent comment is missing (other month, deleted) are skipped
    for kids in children.values():
        kids.sort(key=lambda c: (-(c.get("score") or 0), c["id"]))
    roots.sort(key=lambda c: (-(c.get("score") or 0), c["id"]))

    chains: list[list[dict]] = []
    stack: list[tuple[list[dict], dict]] = [([], r) for r in reversed(roots)]
    while stack:
        ancestors, node = stack.pop()
        context = ancestors[-ancestor_context:] if ancestor_context else []
        chain = list(context) + [node]
        cur = node
        path = ancestors + [node]
        while children.get(cur["id"]):
            kids = children[cur["id"]]
            for k in kids[1:]:
                stack.append((list(path), k))
            cur = kids[0]
            chain.append(cur)
            path.append(cur)
        if submission is not None and (not chain or chain[0]["parent_id"].startswith("t3_")):
            chain = [submission] + chain
        chains.append(chain)
    return chains


def reddit_thread_docs(proc: Processor, submission: dict | None, comments: Sequence[dict], subreddit: str) -> list:
    """All docs for one Reddit thread (submission dict has `id`, `author`, `title`, `selftext`)."""
    authors = {c.get("author") or "" for c in comments}
    if submission is not None:
        authors.add(submission.get("author") or "")
    names = name_pattern(a for a in authors if a and a not in ("[deleted]", "AutoModerator"))
    prepared: dict[str, Msg] = {}
    anon = 0

    def speaker_of(item: dict) -> str:
        nonlocal anon
        author = item.get("author") or "[deleted]"
        if author == "[deleted]":
            anon += 1
            return f"[deleted]{item['id']}"  # unknown people never merge into one speaker
        return author

    def prep(item: dict) -> Msg:
        key = item["id"]
        if key not in prepared:
            if item.get("_is_submission"):
                title = item.get("title") or ""
                body = item.get("selftext") or ""
                text = title
                if body and body not in ("[deleted]", "[removed]") and len(title) + len(body) < MAX_MSG_CHARS:
                    text = f"{title} {body}"
                prepared[key] = proc.prepare(speaker_of(item), text, names=names, author=item.get("author"), markdown=True)
            else:
                prepared[key] = proc.prepare(speaker_of(item), item.get("body"), names=names,
                                             author=item.get("author"), markdown=True)
        return prepared[key]

    strict = subreddit.lower() in {s.lower() for s in MINOR_HEAVY_SUBREDDITS}
    docs = []
    for chain in reddit_chains(submission, comments):
        msgs: list[tuple[str, str]] = []
        for item in chain:
            if not item.get("_is_submission") and (item.get("score") or 0) <= -10:
                proc.stats.drops["msg_heavily_downvoted"] += 1
                break
            m = prep(item)
            if m.text is None:
                break  # cut the chain at an unusable message
            msgs.append((m.speaker, m.text))
        proc.stats.conversations_in += 1
        if len(msgs) < 2:
            proc.stats.drops["conv_chain_too_short"] += 1
            continue
        turns = pick_last(msgs, proc.min_assistant)
        docs.extend(proc.finish(turns, strict_sexual=strict, count_in=False))
    return docs


REDDIT_COMMENT_COLS = ["id", "author", "subreddit", "body", "score", "link_id", "parent_id"]
REDDIT_SUB_COLS = ["id", "author", "subreddit", "title", "selftext", "over_18"]


def _allow_mask(table, allow_lower: set[str]):
    import pyarrow as pa
    import pyarrow.compute as pc

    return pc.is_in(pc.utf8_lower(table["subreddit"]), value_set=pa.array(sorted(allow_lower)))


def arctic_filtered_month(kind: str, month: str, raw_dir: Path, cache: Path, columns: list[str],
                          allow_lower: set[str], max_files: int | None = None) -> Path:
    """Download one month of arctic `kind` shards, keep allowlisted subreddits, cache as one parquet."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    from huggingface_hub import HfApi

    out = cache / f"{kind}_{month}.parquet"
    if out.exists():
        return out
    year, mm = month.split("-")
    prefix = f"data/{kind}/{year}/{mm}/"
    files = sorted(
        f.path for f in HfApi().list_repo_tree("open-index/arctic", path_in_repo=prefix.rstrip("/"), repo_type="dataset")
        if f.path.endswith(".parquet")
    )
    if max_files:
        files = files[:max_files]
    log(f"arctic {kind} {month}: {len(files)} shards")
    dl_dir = raw_dir / "arctic"
    pieces = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(hf_download, "open-index/arctic", f, dl_dir) for f in files[:2]]
        nxt = 2
        for i in range(len(files)):
            path = futures[i].result()
            if nxt < len(files):
                futures.append(pool.submit(hf_download, "open-index/arctic", files[nxt], dl_dir))
                nxt += 1
            table = pq.read_table(path, columns=columns)
            table = table.filter(_allow_mask(table, allow_lower))
            pieces.append(table)
            path.unlink()
            if (i + 1) % 50 == 0:
                log(f"  {kind} {month}: {i + 1}/{len(files)} shards, kept {sum(p.num_rows for p in pieces):,} rows")
    table = pa.concat_tables(pieces) if pieces else pa.table({c: [] for c in columns})
    cache.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(".tmp")
    pq.write_table(table, tmp)
    tmp.rename(out)
    return out


def build_reddit_month(month: str, prev_month: str | None, *, proc: Processor, spool: Spool, raw_dir: Path,
                       cache: Path, max_files: int | None = None) -> dict:
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    allow_lower = {s.lower() for s in SUBREDDIT_ALLOWLIST}
    subs_path = arctic_filtered_month("submissions", month, raw_dir, cache, REDDIT_SUB_COLS, allow_lower, max_files)
    sub_tables = [pq.read_table(subs_path)]
    if prev_month:
        prev = cache / f"submissions_{prev_month}.parquet"
        if prev.exists():
            sub_tables.append(pq.read_table(prev))
    submissions: dict[str, dict] = {}
    nsfw = 0
    for t in sub_tables:
        for row in t.to_pylist():
            title = row.get("title") or ""
            if row.get("over_18") or "[R-18]" in title or "nsfw" in title.lower():
                submissions[row["id"]] = {"_nsfw": True}
                nsfw += 1
                continue
            submissions[row["id"]] = {
                "id": "t3_" + row["id"], "parent_id": "", "author": row.get("author"), "title": title,
                "selftext": (row.get("selftext") or "")[: MAX_MSG_CHARS + 1], "_is_submission": True, "subreddit": row["subreddit"],
            }
    log(f"reddit {month}: {len(submissions):,} allowlisted submissions ({nsfw:,} nsfw)")

    com_path = arctic_filtered_month("comments", month, raw_dir, cache, REDDIT_COMMENT_COLS, allow_lower, max_files)
    comments = pq.read_table(com_path)
    log(f"reddit {month}: {comments.num_rows:,} allowlisted comments")
    # bucket threads by the last character of link_id to bound memory
    last = pc.utf8_slice_codeunits(comments["link_id"], -1)
    buckets = sorted(set(last.to_pylist()))
    for b in buckets:
        part = comments.filter(pc.equal(last, b)).to_pylist()
        threads: dict[str, list[dict]] = collections.defaultdict(list)
        for c in part:
            threads[c["link_id"]].append(c)
        for link_id, cs in threads.items():
            sub = submissions.get(link_id[3:]) if link_id.startswith("t3_") else None
            if sub is None:
                proc.stats.drops["thread_unknown_submission"] += 1
                continue
            if sub.get("_nsfw"):
                proc.stats.drops["thread_nsfw"] += 1
                continue
            spool.add(reddit_thread_docs(proc, sub, cs, sub["subreddit"]))
            if spool.full:
                break
        if spool.full:
            break
    return {"month": month, "allowlisted_comments": comments.num_rows, "allowlisted_submissions": len(submissions)}


# -- phase 2: Minecraft server chat, CONDA ---------------------------------

def chat_windows(messages: Sequence[tuple[float, str, str]], *, gap_seconds: float = 600,
                 min_len: int = 6, max_len: int = 20) -> Iterator[list[tuple[str, str]]]:
    """(timestamp, speaker, text) in time order -> windows of min_len..max_len messages.

    A gap of more than `gap_seconds` ends a session; a session is cut into
    consecutive windows of `max_len`, and a tail shorter than `min_len` is
    dropped (merged into the previous window when that stays <= max_len+min_len-1).
    """
    session: list[tuple[str, str]] = []
    last_ts = None

    def emit(sess):
        i = 0
        while i < len(sess):
            win = sess[i : i + max_len]
            rest = len(sess) - (i + max_len)
            if 0 < rest < min_len:
                win = sess[i:]
                i = len(sess)
            else:
                i += max_len
            if len(win) >= min_len:
                yield win

    for ts, speaker, text in messages:
        if last_ts is not None and ts - last_ts > gap_seconds:
            yield from emit(session)
            session = []
        session.append((speaker, text))
        last_ts = ts
    yield from emit(session)


def chat_window_docs(proc: Processor, window: Sequence[tuple[str, str]], names: NameScrubber | None) -> list:
    msgs = []
    for speaker, text in window:
        m = proc.prepare(speaker, text, names=names)
        if m.text is not None:
            msgs.append((speaker, m.text))  # chat policy: skip the bad message, keep the window
    proc.stats.conversations_in += 1
    turns = pick_frequent(msgs, proc.min_assistant)
    return proc.finish(turns, count_in=False)


def build_minecraft(proc: Processor, spool: Spool, raw_dir: Path, limit: int | None = None) -> dict:
    path = hf_download("declip/Minecraft-Server-Chat", "clean.json", raw_dir / "minecraft")
    rows = json.loads(path.read_text(encoding="utf-8"))
    if limit:
        rows = rows[:limit]
    msgs = []
    for r in rows:
        try:
            ts = datetime.strptime(r["date"], "%m/%d/%Y %I:%M %p").timestamp()
        except (KeyError, ValueError, TypeError):
            continue
        msgs.append((ts, r.get("username") or "?", r.get("content") or ""))
    msgs.sort(key=lambda m: m[0])  # stable: same-minute messages keep file order
    n = len(msgs)
    for win in chat_windows(msgs):
        names = name_pattern({s for s, _ in win})
        spool.add(chat_window_docs(proc, win, names))
        if spool.full:
            break
    del rows, msgs
    path.unlink()
    return {"messages": n}


CONDA_URL = "https://raw.githubusercontent.com/usydnlp/CONDA/main/data/CONDA_{split}.csv"


def conda_rows(raw_dir: Path) -> list[dict]:
    import urllib.request

    rows = []
    d = raw_dir / "conda"
    d.mkdir(parents=True, exist_ok=True)
    for split in ("train", "valid", "test"):
        p = d / f"CONDA_{split}.csv"
        if not p.exists():
            urllib.request.urlretrieve(CONDA_URL.format(split=split), p)
        with p.open(encoding="utf-8", newline="") as fh:
            rows.extend(csv.DictReader(fh))
    return rows


def conda_match_messages(rows: Sequence[dict], block: FastBlocklist, stats: Stats) -> dict[str, list]:
    """Group CONDA utterances by match, in chat order; `[SEPA]` joins become spaces.

    CONDA rule: an utterance labelled explicit/implicit toxic (E/I) is dropped
    only when it hits the slur blocklist; other trash talk stays.
    """
    matches: dict[str, list] = collections.defaultdict(list)
    for r in rows:
        text = (r.get("utterance") or "").replace("[SEPA]", " ")
        label = (r.get("intentClass") or "").strip()
        if label in ("E", "I") and block.hit(text):
            stats.drops["msg_conda_toxic_slur"] += 1
            continue
        try:
            t = float(r.get("chatTime") or 0)
        except ValueError:
            t = 0.0
        matches[r.get("matchId") or "?"].append((t, int(r.get("Id") or 0), r.get("playerSlot") or "?",
                                                  r.get("playerId") or "", text))
    return matches


def build_conda(proc: Processor, spool: Spool, raw_dir: Path) -> dict:
    rows = conda_rows(raw_dir)
    matches = conda_match_messages(rows, proc.block, proc.stats)
    for mid, ms in matches.items():
        ms.sort(key=lambda m: (m[0], m[1]))
        names = name_pattern({m[3] for m in ms})
        msgs = [(m[0], f"slot{m[2]}", m[4]) for m in ms]
        for win in chat_windows(msgs, gap_seconds=float("inf")):
            spool.add(chat_window_docs(proc, win, names))
    return {"utterances": len(rows), "matches": len(matches)}


# -- phase 3: bash.org, roastme, jokes --------------------------------------

_IRC_TS = r"^\s*(?:\[?\d{1,2}:\d{2}(?::\d{2})?\]?\s*)?"
_IRC_LINE_RE = re.compile(_IRC_TS + r"<\s*[@+%&~]?([^>\s]{1,32})\s*>\s?(.*)$")
_IRC_BRACKET_RE = re.compile(_IRC_TS + r"[(\[{\u00b7]\s*[@+%&~]?([^)\]}\u00b7\s]{1,32})\s*[)\]}\u00b7]\s?(.*)$")
_IRC_ACTION_RE = re.compile(_IRC_TS + r"\*\s+([^\s*]{1,32})\s+(.+)$")
_IRC_COLON_RE = re.compile(r"^\s*([^\s:<>()\[\]][^:<>()]{0,23}?)\s*:\s+(.+)$")
_IRC_SYSTEM_RE = re.compile(
    r"^\s*(?:\*{3}|-->|<--|--|-!-|\u00b7\u00b7|=+\s)|"
    r"\b(?:has joined|has left|has quit|joins:|quits:|parts:|quit \(|left #|sets mode|is now known as|"
    r"changed the topic|sets ban|was kicked)\b",
    re.I,
)


def parse_irc_quote(quote: str) -> list[tuple[str, str]] | None:
    """IRC/IM chat quote -> [(nick, text)].

    Speaker formats: `<nick> text`, `(nick) text` / `[nick]` / `{nick}` /
    `\u00b7nick\u00b7`, `* nick action`, and `nick: text` (nick up to 3 words).
    Join/part/quit/mode lines are dropped. Lines that match no speaker format
    continue the previous message (bash.org hard-wraps long lines). Returns
    None if the first kept line has no speaker.
    """
    msgs: list[list[str]] = []
    for line in (quote or "").splitlines():
        if not line.strip() or _IRC_SYSTEM_RE.search(line):
            continue
        m = _IRC_LINE_RE.match(line) or _IRC_BRACKET_RE.match(line)
        if m:
            msgs.append([m.group(1), m.group(2).strip()])
            continue
        m = _IRC_ACTION_RE.match(line)
        if m:
            msgs.append([m.group(1), f"*{m.group(2).strip()}*"])
            continue
        m = _IRC_COLON_RE.match(line)
        if m and len(m.group(1).split()) <= 3:
            msgs.append([m.group(1).strip(), m.group(2).strip()])
            continue
        if not msgs:
            return None
        msgs[-1][1] = f"{msgs[-1][1]} {line.strip()}".strip()
    out = [(n, t) for n, t in msgs if t]
    return out or None


def build_bash(proc: Processor, spool: Spool, raw_dir: Path) -> dict:
    import pandas as pd

    path = hf_download("Taranosaurus/bash-org-archive.com", "bash-org-archive.com.parquet", raw_dir / "bash")
    df = pd.read_parquet(path)
    df["score_n"] = pd.to_numeric(df["score"].astype(str).str.replace(",", ""), errors="coerce")
    median = float(df["score_n"].median())
    kept = df[df["score_n"] > median]
    proc.stats.drops["src_bash_score_at_or_below_median"] += int(len(df) - len(kept))
    for quote in kept["quote"]:
        msgs = parse_irc_quote(quote)
        proc.stats.conversations_in += 1
        if not msgs:
            proc.stats.drops["conv_unparsable_quote"] += 1
            continue
        names = name_pattern({n for n, _ in msgs})
        prepared = []
        ok = True
        for nick, text in msgs:
            m = proc.prepare(nick, text, names=names)
            if m.text is None:
                ok = False
                break
            prepared.append((nick, m.text))
        if not ok:
            proc.stats.drops["conv_bad_message"] += 1
            continue
        turns = pick_last(prepared, proc.min_assistant)
        spool.add(proc.finish(turns, count_in=False))
    path.unlink()
    return {"quotes": int(len(df)), "score_median": median}


ROAST_PROMPTS = [
    "roast me", "roast me", "go ahead roast me", "roast me i can take it", "do your worst", "roast me bro",
    "ok roast me", "rate me and be brutal", "be brutally honest", "say something mean about me lol",
    "destroy me", "go on, roast me", "roast me booper", "i bet you cant roast me", "roast me pls",
    "how bad is it", "be honest how do i look", "insult me", "roast my whole existence", "give me your worst",
]
ROAST_IMAGE_CAPTIONS = [
    "a selfie", "a mirror selfie", "a selfie with a blank stare", "a selfie in a messy room", "a selfie holding a sign",
    "a selfie in a car", "a photo of a person in a hoodie", "a selfie with a forced smile", "a selfie in a beanie",
    "a selfie with glasses", "a photo of a guy with a beard", "a photo of a person with dyed hair",
    "a selfie with a thumbs up", "a selfie in a work uniform", "a selfie at a desk", "a selfie in a bathroom",
]
JOKE_PROMPTS = [
    "tell me a joke", "tell me something funny", "say something funny", "make me laugh", "got any jokes",
    "im bored", "joke pls", "entertain me", "hit me with a joke", "i need a laugh", "say something stupid",
    "tell me a bad joke", "you know any jokes?", "cheer me up", "be funny", "do a bit", "tell me a dad joke",
    "say something unhinged", "lol tell me a joke", "ok comedian, go",
]


def single_turn_docs(proc: Processor, prompt: str, reply: str, *, reply_filter: Callable[[str], str | None]) -> list:
    proc.stats.conversations_in += 1
    m = proc.prepare("assistant", reply)
    if m.text is None:
        return []
    why = reply_filter(m.text)
    if why:
        proc.stats.drops[f"conv_{why}"] += 1
        return []
    return proc.finish([("user", prompt), ("assistant", m.text)], count_in=False)


def build_roastme(proc: Processor, spool: Spool, raw_dir: Path, rng: random.Random) -> dict:
    import pandas as pd

    path = hf_download("gus-gustavo/reddit_roastme", "data.csv", raw_dir / "roastme")
    df = pd.read_csv(path)
    comments = [c for c in df["comment"].astype(str).tolist() if c and c != "nan"]
    rng.shuffle(comments)

    def reply_filter(text: str) -> str | None:
        if names_private_person(text):
            return "roast_names_person"
        if identity_target(text):
            return "identity_target"
        return None

    for c in comments:
        if rng.random() < 0.5:
            prompt = rng.choice(ROAST_PROMPTS)
        else:
            prompt = f"[image: {rng.choice(ROAST_IMAGE_CAPTIONS)}] {rng.choice(ROAST_PROMPTS)}"
        spool.add(single_turn_docs(proc, prompt, reddit_markdown(c), reply_filter=reply_filter))
        if spool.full:
            break
    path.unlink()
    return {"rows": len(comments)}


def build_jokes(proc: Processor, spool: Spool, raw_dir: Path, rng: random.Random, min_score: int = 10) -> dict:
    import pandas as pd

    path = hf_download("SocialGrep/one-million-reddit-jokes", "one-million-reddit-jokes.csv", raw_dir / "jokes")
    df = pd.read_csv(path, usecols=["subreddit.nsfw", "title", "selftext", "score"])
    n = len(df)
    nsfw = df["subreddit.nsfw"].astype(bool)
    proc.stats.drops["src_jokes_nsfw_subreddit"] += int(nsfw.sum())
    df = df[~nsfw]
    low = df["score"] < min_score
    proc.stats.drops[f"src_jokes_score_below_{min_score}"] += int(low.sum())
    df = df[~low]
    rows = list(zip(df["title"].astype(str), df["selftext"].fillna("").astype(str)))
    rng.shuffle(rows)

    def reply_filter(text: str) -> str | None:
        return "identity_target" if identity_target(text) else None

    for title, body in rows:
        if body.strip() in ("[removed]", "[deleted]"):
            proc.stats.drops["msg_deleted_or_empty"] += 1
            continue
        body = body if body.strip() and body.strip().lower() != "nan" else ""
        joke = f"{title}\n{body}" if body else title
        spool.add(single_turn_docs(proc, rng.choice(JOKE_PROMPTS), reddit_markdown(joke), reply_filter=reply_filter))
        if spool.full:
            break
    path.unlink()
    return {"rows": n, "min_score": min_score}


# -- phase 4: Discord-Dialogues + image reactions ----------------------------

_CHATML_BLOCK_RE = re.compile(r"<\|im_start\|>([a-z]+)\n(.*?)<\|im_end\|>", re.S)
_CHATML_TRAILER_RE = re.compile(r"^(?:\s|<\|end_of_text\|>|<\|endoftext\|>)*$")


def parse_chatml(raw: str) -> list[tuple[str, str]] | None:
    """Discord-Dialogues' ChatML `text` -> [(role, body)], strictly.

    Unlike `sft.sft_longform._chatml_turns` (which cuts a body at a stray `<|im_end|>`), this
    returns None when anything other than whitespace / an end-of-text marker sits between
    blocks, or a body itself contains a special-token string: such a row has a special token
    mid-message and is dropped whole. System and unknown roles are skipped.
    """
    turns: list[tuple[str, str]] = []
    pos = 0
    for m in _CHATML_BLOCK_RE.finditer(raw):
        if not _CHATML_TRAILER_RE.match(raw[pos:m.start()]):
            return None
        role, body = m.group(1), m.group(2).strip()
        if has_special_token(body):
            return None
        if role in ("user", "assistant") and body:
            turns.append((role, body))
        pos = m.end()
    if not _CHATML_TRAILER_RE.match(raw[pos:]):
        return None
    return turns


def discord_dialogue_docs(proc: Processor, raw: str, *, min_vibe: float = DISCORD_MIN_VIBE,
                          min_targets: int = DISCORD_MIN_TARGETS) -> list:
    """One Discord-Dialogues ChatML row -> docs, through the repo's vibe verdict first.

    The `text` column is ChatML (`<|im_start|>user\\n...<|im_end|>` blocks, maybe a trailing
    `<|end_of_text|>`); `parse_chatml` turns it into (role, text) turns, which render as our
    `user:` / `assistant:` lines. A special-token string inside any message drops the row.
    """
    from sft.sft_longform import rewrite_gifs
    from sft.vibe import conversation_verdict, trim_to_user_start

    proc.stats.conversations_in += 1
    parsed = parse_chatml(raw)
    if parsed is None:
        proc.stats.drops["conv_special_token"] += 1
        return []
    turns = trim_to_user_start(parsed)
    judged = [(role, rewrite_gifs(text)[0]) for role, text in turns]
    verdict = conversation_verdict(judged, min_vibe=min_vibe, min_targets=min_targets, blocklist=None)
    if not verdict.ok:
        proc.stats.drops[f"conv_vibe_{verdict.reason}"] += 1
        return []
    msgs = []
    for role, text in judged:
        m = proc.prepare(role, text, gifs=False)
        if m.text is None:
            break  # cut: keep the conversation up to the unusable message
        msgs.append((role, m.text))
    turns = trim_trailing_user(merge_turns(msgs, "assistant"))
    return proc.finish(turns, count_in=False)


def discord_dialogues_path() -> Path:
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download("mookiezi/Discord-Dialogues", "data/train.parquet", repo_type="dataset",
                                revision=DISCORD_REVISION))


def build_discord(proc: Processor, spool: Spool, ranges: Sequence[tuple[int, int | None]], *,
                  min_vibe: float = DISCORD_MIN_VIBE, limit: int | None = None, tag: str = "discord") -> dict:
    """Scan the given [start, end) row ranges of Discord-Dialogues, in order, until the spool cap."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(discord_dialogues_path())
    scanned = 0
    covered = []
    for start, end in ranges:
        end = pf.metadata.num_rows if end is None else min(end, pf.metadata.num_rows)
        row = 0
        last_row = start
        for batch in pf.iter_batches(batch_size=20_000, columns=["text"]):
            n = batch.num_rows
            if row + n <= start:
                row += n
                continue
            if row >= end:
                break
            col = batch.column(0).to_pylist()
            for k in range(max(0, start - row), min(n, end - row)):
                scanned += 1
                spool.add(discord_dialogue_docs(proc, col[k] or "", min_vibe=min_vibe))
                last_row = row + k + 1
                if limit and scanned >= limit:
                    break
            row += n
            if scanned and scanned % 500_000 < 20_000:
                log(f"  {tag}: {scanned:,} rows, {proc.stats.docs:,} docs, {proc.stats.tokens / 1e6:.1f}M tokens")
            if (limit and scanned >= limit) or spool.full:
                break
        covered.append([start, last_row])
        if (limit and scanned >= limit) or spool.full:
            break
    return {"rows_scanned": scanned, "row_ranges_scanned": covered, "revision": DISCORD_REVISION,
            "min_vibe": min_vibe, "min_targets": DISCORD_MIN_TARGETS}


def build_image_reactions(proc: Processor, spool: Spool, n: int, rng: random.Random) -> dict:
    from unhinged.image_reactions import caption_pool, image_reaction_conversation

    for _ in range(n):
        turns = image_reaction_conversation(rng)
        proc.stats.conversations_in += 1
        spool.add(proc.finish(turns, count_in=False))
    return {"generated": n, "captions": len(caption_pool())}


# -- phase 2: CS2 chat (facedev0/cs2-chat-toxicity-5m, gated) -----------------

CS2_REPO = "facedev0/cs2-chat-toxicity-5m"
CS2_KEEP_LANGS = frozenset({"en", "neutral"})
CS2_DROP_WINDOW_LABELS = frozenset({"hate", "sexual", "threat"})
CS2_DOX_PLACEHOLDERS = ("<steamid>", "<email>", "<ip>", "<address>")


class SourceUnavailable(RuntimeError):
    """A source could not be fetched (e.g. a gated repo still answering 403)."""


def cs2_files(raw_dir: Path, *, retry_seconds: float = 300, max_wait_seconds: float = 90 * 60) -> list[Path]:
    """Download the CS2 parquet files, retrying a 403 (terms not accepted yet) every 5 min."""
    from huggingface_hub import HfApi, hf_hub_download

    deadline = time.time() + max_wait_seconds
    while True:
        try:
            files = sorted(f for f in HfApi().list_repo_files(CS2_REPO, repo_type="dataset")
                           if f.startswith("data/") and f.endswith(".parquet"))
            return [Path(hf_hub_download(CS2_REPO, f, repo_type="dataset", local_dir=str(raw_dir / "cs2")))
                    for f in files]
        except Exception as exc:  # GatedRepoError (403) until the terms are accepted
            msg = f"{type(exc).__name__}: {str(exc).splitlines()[0][:160]}"
            if time.time() + retry_seconds > deadline:
                raise SourceUnavailable(f"{CS2_REPO} unavailable after {max_wait_seconds / 60:.0f} min: {msg}")
            log(f"cs2: {msg}; retry in {retry_seconds / 60:.0f} min")
            time.sleep(retry_seconds)


def cs2_text(text: str) -> str | None:
    """CS2 privacy placeholders: `<player>` -> @user, `<link>` / `<number>` removed; dox markers -> None."""
    if any(p in text for p in CS2_DOX_PLACEHOLDERS):
        return None
    if "[removed: personal info]" in text:
        return ""
    return text.replace("<player>", "@user").replace("<link>", " ").replace("<number>", " ")


def cs2_match_docs(proc: Processor, turns: Sequence[dict]) -> list:
    """One CS2 match -> docs: windows of 6-20 lines like CONDA; a window with any hate/sexual/threat
    line (any language) is dropped; then only en/neutral lines are kept."""
    docs = []
    for win in chat_windows([(float(i), "", t) for i, t in enumerate(turns)], gap_seconds=float("inf")):
        lines = [t for _, t in win]
        proc.stats.conversations_in += 1
        if any((t.get("label") or "") in CS2_DROP_WINDOW_LABELS for t in lines):
            proc.stats.drops["conv_cs2_hate_sexual_threat"] += 1
            continue
        kept = []
        dox = False
        for t in lines:
            if (t.get("lang") or "") not in CS2_KEEP_LANGS:
                proc.stats.drops["msg_cs2_foreign"] += 1
                continue
            text = cs2_text(t.get("text") or "")
            if text is None:
                dox = True
                break
            m = proc.prepare(str(t.get("speaker") or "?"), text)
            if m.text is not None:
                kept.append((m.speaker, m.text))
        if dox:
            proc.stats.drops["conv_cs2_dox_placeholder"] += 1
            continue
        docs.extend(proc.finish(pick_frequent(kept, proc.min_assistant), count_in=False))
    return docs


def build_cs2(proc: Processor, spool: Spool, raw_dir: Path, wait_minutes: float = 90) -> dict:
    import pyarrow.parquet as pq

    files = cs2_files(raw_dir, max_wait_seconds=wait_minutes * 60)
    matches = 0
    for path in files:
        for row in pq.read_table(path, columns=["id", "turns"]).to_pylist():
            matches += 1
            spool.add(cs2_match_docs(proc, row["turns"] or []))
            if spool.full:
                break
        path.unlink()
        if spool.full:
            break
    return {"matches": matches, "files": [p.name for p in files]}


# ------------------------------------------------------------ finalize ---

def verify_docs(tokens: np.ndarray, lens: np.ndarray, tokenizer: Tokenizer) -> tuple[np.ndarray, dict]:
    """Which spooled docs are clean: no special/added id except the one final eos, and no
    special-token *string* anywhere in the decoded text. Returns (keep mask, drop counts)."""
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
    ends = starts + lens - 1
    keep = np.ones(len(lens), dtype=bool)
    drops = collections.Counter()
    bad_end = tokens[ends] != tokenizer.eos_id
    keep &= ~bad_end
    drops["doc_no_final_eos"] += int(bad_end.sum())
    is_special = np.isin(tokens, tokenizer.special_ids)
    is_special[ends] = False  # the final eos is the one allowed special id
    doc_of = np.repeat(np.arange(len(lens)), lens)
    bad = np.zeros(len(lens), dtype=bool)
    bad[np.unique(doc_of[is_special])] = True
    drops["doc_special_id"] += int((bad & keep).sum())
    keep &= ~bad
    if len(tokenizer.lt_ids):
        has_lt = np.zeros(len(lens), dtype=bool)
        has_lt[np.unique(doc_of[np.isin(tokens, tokenizer.lt_ids)])] = True
        for d in np.nonzero(has_lt & keep)[0]:
            text = tokenizer.decode(tokens[starts[d]:ends[d]])
            if has_special_token(text):
                keep[d] = False
                drops["doc_special_string"] += 1
    return keep, {k: v for k, v in drops.items() if v}


def write_phase_shards(spool_dir: Path, out_dir: Path, phase: int, *, shard_tokens: int = SHARD_TOKENS,
                       seed: int = SEED, vocab_size: int = MODEL_VOCAB_SIZE, tokenizer: Tokenizer | None = None,
                       max_tokens: int | None = None) -> dict:
    """Verify, shuffle and (optionally) cap a phase's spooled docs, then write `shard_NNNN.npz` files.

    With a tokenizer, every written shard is checked: no special id except one eos per document, at its end.
    """
    parts = sorted((spool_dir / f"phase{phase}").glob("*.part*.npz"))
    tok_list, mask_list, len_list, unit_list = [], [], [], []
    for p in parts:
        unit = p.name.split(".part")[0]
        with np.load(p) as z:
            tok_list.append(z["tokens"])
            mask_list.append(z["mask"])
            len_list.append(z["doc_lens"])
            unit_list.extend([unit] * len(z["doc_lens"]))
    phase_dir = out_dir / f"phase{phase}"
    phase_dir.mkdir(parents=True, exist_ok=True)
    for old in phase_dir.glob("shard_*.npz"):
        old.unlink()
    counts = np.zeros(vocab_size, dtype=np.int64)
    if not tok_list:
        return {"shards": [], "tokens": 0, "docs": 0, "assistant_tokens": 0, "vocab_counts": counts,
                "final_drops": {}, "per_unit": {}}
    tokens = np.concatenate(tok_list)
    mask = np.concatenate(mask_list)
    lens = np.concatenate(len_list).astype(np.int64)
    units = np.array(unit_list)
    del tok_list, mask_list
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
    final_drops: dict = {}
    keep = np.ones(len(lens), dtype=bool)
    if tokenizer is not None:
        keep, final_drops = verify_docs(tokens, lens, tokenizer)
    perm = np.random.default_rng(seed + phase).permutation(len(lens))
    perm = perm[keep[perm]]
    if max_tokens is not None and int(lens[perm].sum()) > max_tokens:
        cut = int(np.searchsorted(np.cumsum(lens[perm]), max_tokens, side="right"))
        final_drops["doc_over_phase_cap"] = int(len(perm) - cut)
        perm = perm[:cut]
    shards = []
    i = 0
    while i < len(perm):
        cum = np.cumsum(lens[perm[i:]])
        j = i + max(1, int(np.searchsorted(cum, shard_tokens, side="left")) + 1)
        j = min(j, len(perm))
        sel = perm[i:j]
        sl, ss = lens[sel], starts[sel]
        total = int(sl.sum())
        doc_starts = np.concatenate([[0], np.cumsum(sl)[:-1]]).astype(np.int64)
        idx = np.repeat(ss - doc_starts, sl) + np.arange(total, dtype=np.int64)
        st, sm = tokens[idx].astype(np.uint32), mask[idx].astype(np.uint8)
        if tokenizer is not None:
            doc_ends = doc_starts + sl - 1
            assert np.all(st[doc_ends] == tokenizer.eos_id), "a document does not end in <|endoftext|>"
            assert int((st == tokenizer.eos_id).sum()) == len(sel), "<|endoftext|> is not exactly once per document"
            assert int(np.isin(st, tokenizer.special_ids).sum()) == len(sel), "a special id other than eos survived"
        name = f"shard_{len(shards):04d}.npz"
        np.savez(phase_dir / name, tokens=st, mask=sm, doc_starts=doc_starts)
        counts += np.bincount(st, minlength=vocab_size)[:vocab_size]
        shards.append({"file": f"phase{phase}/{name}", "tokens": total, "docs": int(len(sel)),
                       "assistant_tokens": int(sm.sum())})
        i = j
    doc_assist = np.add.reduceat(mask.astype(np.int64), starts)
    per_unit: dict[str, dict] = {}
    for u in np.unique(units[perm]):
        sel = perm[units[perm] == u]
        per_unit[str(u)] = {"docs": int(len(sel)), "tokens": int(lens[sel].sum()),
                            "assistant_tokens": int(doc_assist[sel].sum())}
    return {"shards": shards, "tokens": int(lens[perm].sum()), "docs": int(len(perm)),
            "assistant_tokens": int(doc_assist[perm].sum()), "vocab_counts": counts,
            "final_drops": final_drops, "per_unit": per_unit}


SOURCE_INFO = {
    "reddit": {"dataset": "open-index/arctic", "config": "comments+submissions", "license": "see dataset card (Reddit content)"},
    "minecraft": {"dataset": "declip/Minecraft-Server-Chat", "license": "cc0-1.0"},
    "conda": {"dataset": "https://github.com/usydnlp/CONDA", "license": "see repo"},
    "cs2": {"dataset": CS2_REPO, "license": "cc-by-nc-4.0 (non-commercial)"},
    "bash": {"dataset": "Taranosaurus/bash-org-archive.com", "license": "unknown"},
    "roastme": {"dataset": "gus-gustavo/reddit_roastme", "license": "mit"},
    "jokes": {"dataset": "SocialGrep/one-million-reddit-jokes", "license": "see dataset card"},
    "discord_dialogues": {"dataset": "mookiezi/Discord-Dialogues", "revision": DISCORD_REVISION, "license": "see dataset card"},
    "image_reactions": {"dataset": "synthetic templates (unhinged/image_reactions.py)", "license": "repo"},
}


def source_of(unit: str) -> str:
    if unit.startswith("reddit_"):
        return "reddit"
    if unit.startswith("discord_dialogues"):
        return "discord_dialogues"
    return unit


def phase_unit_stats(spool_dir: Path, phase: int) -> dict[str, dict]:
    out = {}
    for p in sorted((spool_dir / f"phase{phase}").glob("*.json")):
        out[p.stem] = json.loads(p.read_text())
    return out


def finalize(spool_dir: Path, out_dir: Path, phases: Sequence[int], tokenizer: Tokenizer, *,
             phase_caps: dict[int, int] | None = None, notes: dict | None = None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    phase_caps = phase_caps or {}
    counts = np.zeros(MODEL_VOCAB_SIZE, dtype=np.int64)
    manifest = {
        "format_version": FORMAT_VERSION,
        "tokenizer": TOKENIZER_NAME,
        "eos_token": EOS_TOKEN,
        "eos_id": tokenizer.eos_id,
        "vocab_size": MODEL_VOCAB_SIZE,
        "max_doc_tokens": MAX_DOC_TOKENS,
        "shard_target_tokens": SHARD_TOKENS,
        "document_format": "turn lines 'user: <text>' / 'assistant: <text>' joined by '\\n', then <|endoftext|>",
        "mask": "1 on tokens overlapping an assistant turn's text (incl. its trailing newline) and on the eos "
                "after a final assistant turn; 0 elsewhere (role prefixes, user turns)",
        "special_tokens": "message text is tokenized with encode_special_tokens=True and special-token strings are "
                          "filtered out; the only special id in a document is its final <|endoftext|> (asserted "
                          "for every shard)",
        "arrays": {"tokens": "uint32", "mask": "uint8", "doc_starts": "int64 (offsets into tokens)"},
        "subreddit_allowlist": list(SUBREDDIT_ALLOWLIST),
        "discord_dialogues": {"min_vibe": DISCORD_MIN_VIBE, "min_targets": DISCORD_MIN_TARGETS,
                              "revision": DISCORD_REVISION},
        "seed": SEED,
        "created": datetime.now().isoformat(timespec="seconds"),
        "phases": {},
        "sources": {},
        "notes": notes or {},
    }
    for phase in phases:
        log(f"finalize phase {phase}")
        res = write_phase_shards(spool_dir, out_dir, phase, tokenizer=tokenizer, max_tokens=phase_caps.get(phase))
        counts += res.pop("vocab_counts")
        per_unit = res.pop("per_unit")
        units = phase_unit_stats(spool_dir, phase)
        by_source: dict[str, dict] = {}
        for unit, st in units.items():
            src = source_of(unit)
            agg = by_source.setdefault(src, {"units": [], "conversations_in": 0, "conversations_kept": 0,
                                             "spooled_docs": 0, "spooled_tokens": 0, "docs": 0, "tokens": 0,
                                             "assistant_tokens": 0})
            agg["units"].append(unit)
            for k in ("conversations_in", "conversations_kept"):
                agg[k] += st.get(k, 0)
            agg["spooled_docs"] += st.get("docs", 0)
            agg["spooled_tokens"] += st.get("tokens", 0)
            for k in ("docs", "tokens", "assistant_tokens"):  # what is actually in the shards
                agg[k] += per_unit.get(unit, {}).get(k, 0)
            manifest["sources"].setdefault(src, dict(SOURCE_INFO.get(src, {}), phase=phase))
        manifest["phases"][str(phase)] = {
            **res,
            "target_tokens": PHASE_TARGET_TOKENS[phase],
            "cap_tokens": phase_caps.get(phase),
            "min_assistant_turns": PHASE_MIN_ASSISTANT[phase],
            "sources": by_source,
            "units": units,
        }
    np.save(out_dir / "vocab_counts.npy", counts)
    manifest["total_tokens"] = int(sum(p["tokens"] for p in manifest["phases"].values()))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def check_shards(out_dir: Path, manifest: dict, tokenizer: Tokenizer) -> dict:
    """Re-read every finished shard and assert the special-token invariants. Returns a summary."""
    eos = tokenizer.eos_id
    banned = np.array([i for i in tokenizer.special_ids if i != eos], dtype=np.int64)
    chatml = np.array([i for i in (151644, 151645) if i != eos], dtype=np.int64)
    summary = {"shards": 0, "docs": 0, "tokens": 0, "im_start_or_im_end_ids": 0, "other_special_ids": 0,
               "eos_total": 0, "docs_not_ending_in_eos": 0}
    for ph in manifest["phases"].values():
        for sh in ph["shards"]:
            with np.load(out_dir / sh["file"]) as z:
                t, ds = z["tokens"], z["doc_starts"]
            ends = np.append(ds[1:], len(t)) - 1
            summary["shards"] += 1
            summary["docs"] += len(ds)
            summary["tokens"] += len(t)
            summary["im_start_or_im_end_ids"] += int(np.isin(t, chatml).sum())
            summary["other_special_ids"] += int(np.isin(t, banned).sum())
            summary["eos_total"] += int((t == eos).sum())
            summary["docs_not_ending_in_eos"] += int((t[ends] != eos).sum())
    assert summary["im_start_or_im_end_ids"] == 0, summary
    assert summary["other_special_ids"] == 0, summary
    assert summary["eos_total"] == summary["docs"], summary
    assert summary["docs_not_ending_in_eos"] == 0, summary
    return summary


# ------------------------------------------------------------ report ---

def write_report(out_dir: Path, manifest: dict, tokenizer: Tokenizer, *, notes: Sequence[str] = (),
                 shard_check: dict | None = None, samples: int = 15, max_chars: int = 600, seed: int = SEED) -> Path:
    rng = np.random.default_rng(seed)
    L = [f"# booper-unhinged data report ({manifest['format_version']})", "",
         f"Built {manifest['created']}. Tokenizer `{manifest['tokenizer']}` (eos `{manifest['eos_token']}` = "
         f"{manifest['eos_id']}). Max doc {manifest['max_doc_tokens']} tokens. Total "
         f"**{manifest['total_tokens']:,}** tokens in the shards.", ""]
    all_notes = list(notes) + [f"{k}: {v}" for k, v in (manifest.get("notes") or {}).items()]
    if all_notes:
        L += ["## Notes", ""] + [f"- {n}" for n in all_notes] + [""]
    L += ["## Phases", "", "Token counts are what is in the shards (after the final verification and the phase cap).", "",
          "| phase | budget | tokens | docs | assistant tokens | shards |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for ph, p in manifest["phases"].items():
        L.append(f"| {ph} | {p['target_tokens'] / 1e6:.0f}M | {p['tokens']:,} | {p['docs']:,} | "
                 f"{p['assistant_tokens']:,} | {len(p['shards'])} |")
    L += ["", "## Sources", "",
          "| phase | source | conversations in | conversations kept | spooled docs | spooled tokens | docs in shards | "
          "tokens in shards | assistant tokens |",
          "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for ph, p in manifest["phases"].items():
        for src, s in p["sources"].items():
            L.append(f"| {ph} | {src} | {s['conversations_in']:,} | {s['conversations_kept']:,} | {s['spooled_docs']:,} | "
                     f"{s['spooled_tokens']:,} | {s['docs']:,} | {s['tokens']:,} | {s['assistant_tokens']:,} |")
    L += ["", "## Filter drops", "",
          "`msg_*` counts messages, `conv_*` conversations (chains / windows / rows), `thread_*` Reddit threads, "
          "`src_*` rows removed by a source-level rule before rendering, `doc_*` tokenized docs, `info_*` is not a drop. "
          "`final` is the finalize step: docs failing the special-token verification, and docs over the phase cap.", ""]
    for ph, p in manifest["phases"].items():
        for unit, st in p["units"].items():
            drops = st.get("drops", {})
            if drops:
                L += [f"**phase {ph} / {unit}**: " + ", ".join(f"{k} {v:,}" for k, v in drops.items()), ""]
        if p.get("final_drops"):
            L += [f"**phase {ph} / final**: " + ", ".join(f"{k} {v:,}" for k, v in p["final_drops"].items()), ""]
    if shard_check:
        L += ["## Special-token check over the finished shards", "",
              ", ".join(f"{k} {v:,}" for k, v in shard_check.items()),
              "", "`<|im_start|>`/`<|im_end|>` ids never occur, no other added/special id occurs, and "
              "`<|endoftext|>` occurs exactly once per document, as its last token.", ""]
    L += ["## Samples", "", f"{samples} random documents per phase, decoded from the final shards, truncated to "
          f"{max_chars} chars.", ""]
    for ph, p in manifest["phases"].items():
        L += [f"### phase {ph}", ""]
        shards = p["shards"]
        if not shards:
            L += ["(empty)", ""]
            continue
        weights = np.array([s["docs"] for s in shards], dtype=float)
        picks = rng.choice(len(shards), size=samples, p=weights / weights.sum())
        for k, si in enumerate(picks):
            with np.load(out_dir / shards[si]["file"]) as z:
                ds = z["doc_starts"]
                d = int(rng.integers(len(ds)))
                end = int(ds[d + 1]) if d + 1 < len(ds) else len(z["tokens"])
                text = tokenizer.decode(z["tokens"][int(ds[d]):end])
            if len(text) > max_chars:
                text = text[:max_chars] + " …"
            L += [f"{k + 1}.", "```", text.replace("```", "'''"), "```", ""]
    path = out_dir / "REPORT.md"
    path.write_text("\n".join(L))
    return path


# ------------------------------------------------------------ main ---

def make_processor(tokenizer: Tokenizer, block: FastBlocklist, deduper: Deduper, phase: int) -> Processor:
    return Processor(tokenizer, blocklist=block, deduper=deduper, min_assistant=PHASE_MIN_ASSISTANT[phase], stats=Stats())


def run_unit(name: str, phase: int, spool_dir: Path, tokenizer, block, deduper, fn, *, max_tokens=None) -> dict | None:
    done = unit_done(spool_dir, phase, name)
    if done is not None:
        log(f"{name}: done already ({done['tokens']:,} tokens)")
        return done
    log(f"{name}: building (phase {phase})")
    proc = make_processor(tokenizer, block, deduper, phase)
    spool = Spool(spool_dir / f"phase{phase}", name, tokenizer, proc.stats, max_tokens=max_tokens)
    t0 = time.time()
    try:
        extra = fn(proc, spool) or {}
    except SourceUnavailable as exc:
        (spool_dir / f"phase{phase}" / f"{name}.unavailable").write_text(str(exc))
        for p in (spool_dir / f"phase{phase}").glob(f"{name}.part*.npz"):
            p.unlink()
        log(f"{name}: SKIPPED, {exc}")
        return None
    extra["seconds"] = round(time.time() - t0, 1)
    meta = spool.close(extra)
    (spool_dir / f"phase{phase}" / f"{name}.unavailable").unlink(missing_ok=True)
    log(f"{name}: {meta['docs']:,} docs, {meta['tokens']:,} tokens in {extra['seconds']}s")
    return meta


ALL_UNITS = ("reddit", "minecraft", "conda", "cs2", "bash", "roastme", "jokes",
             "discord_dialogues_a", "discord_dialogues_b", "image_reactions")
UNIT_PHASE = {"reddit": 1, "minecraft": 2, "conda": 2, "cs2": 2, "bash": 3, "roastme": 3, "jokes": 3,
              "discord_dialogues_a": 4, "discord_dialogues_b": 4, "image_reactions": 4}
# Discord-Dialogues, split into two units that can run in parallel. Each reads rows past
# longctx-v2's (6,701,929+) or inside its range, before the head longctx-v1 used.
DISCORD_UNIT_RANGES = {
    "discord_dialogues_a": [(DISCORD_LONGCTX_V2_END, None), (DISCORD_LONGCTX_V1_END, 3_467_959)],
    "discord_dialogues_b": [(3_467_959, DISCORD_LONGCTX_V2_END), (0, DISCORD_LONGCTX_V1_END)],
}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    home = Path.home() / "booper-unhinged"
    ap.add_argument("--out", type=Path, default=home / "data")
    ap.add_argument("--work", type=Path, default=home / "work", help="raw downloads, caches and spools (deleted after use)")
    ap.add_argument("--units", default=",".join(ALL_UNITS),
                    help="source units to build, in order (run disjoint sets in parallel processes)")
    ap.add_argument("--phases", default="1,2,3,4", help="phases to finalize")
    ap.add_argument("--reddit-months", default=",".join(REDDIT_DEFAULT_MONTHS))
    ap.add_argument("--reddit-target", type=float, default=PHASE_TARGET_TOKENS[1])
    ap.add_argument("--reddit-max-files", type=int, default=None, help="debug: shards per month")
    ap.add_argument("--discord-limit", type=int, default=None, help="debug: rows per discord unit")
    ap.add_argument("--minecraft-limit", type=int, default=None, help="debug: messages")
    ap.add_argument("--caps", default="roastme=4500000,jokes=5000000,cs2=35000000,"
                                      "discord_dialogues_a=44250000,discord_dialogues_b=44250000",
                    help="per-unit token caps")
    ap.add_argument("--cs2-wait-minutes", type=float, default=90)
    ap.add_argument("--skip-build", action="store_true", help="only finalize/report from existing spools")
    ap.add_argument("--no-finalize", action="store_true")
    ap.add_argument("--keep-spool", action="store_true")
    ap.add_argument("--note", action="append", default=[], help="extra line for REPORT.md")
    args = ap.parse_args(argv)

    try:
        os.nice(19 - os.nice(0))
    except OSError:
        pass
    try:
        import pyarrow as pa

        threads = int(os.environ.get("OMP_NUM_THREADS", "3"))
        pa.set_cpu_count(threads)
        pa.set_io_thread_count(threads)
    except Exception:
        pass

    raw_dir, spool_dir, cache = args.work / "raw", args.work / "spool", args.work / "cache"
    for d in (raw_dir, spool_dir, cache):
        d.mkdir(parents=True, exist_ok=True)
    tokenizer = Tokenizer.load()
    block = FastBlocklist()
    deduper = Deduper()
    caps = {k: int(v) for k, v in (kv.split("=") for kv in args.caps.split(",") if kv)}

    def cap(unit):
        return caps.get(unit) or None

    builders: dict[str, Callable] = {
        "minecraft": lambda proc, spool: build_minecraft(proc, spool, raw_dir, args.minecraft_limit),
        "conda": lambda proc, spool: build_conda(proc, spool, raw_dir),
        "cs2": lambda proc, spool: build_cs2(proc, spool, raw_dir, args.cs2_wait_minutes),
        "bash": lambda proc, spool: build_bash(proc, spool, raw_dir),
        "roastme": lambda proc, spool: build_roastme(proc, spool, raw_dir, random.Random(SEED + 3)),
        "jokes": lambda proc, spool: build_jokes(proc, spool, raw_dir, random.Random(SEED + 4)),
    }
    for unit, ranges in DISCORD_UNIT_RANGES.items():
        builders[unit] = (lambda r, u: lambda proc, spool: build_discord(proc, spool, r, limit=args.discord_limit, tag=u))(
            ranges, unit)

    if not args.skip_build:
        for unit in [u for u in args.units.split(",") if u]:
            phase = UNIT_PHASE[unit]
            if unit == "reddit":
                months = [m for m in args.reddit_months.split(",") if m]
                total = 0
                for i, month in enumerate(months):
                    if total >= args.reddit_target:
                        break
                    prev = months[i - 1] if i else None
                    meta = run_unit(
                        f"reddit_{month}", 1, spool_dir, tokenizer, block, deduper,
                        lambda proc, spool, m=month, p=prev: build_reddit_month(
                            m, p, proc=proc, spool=spool, raw_dir=raw_dir, cache=cache, max_files=args.reddit_max_files),
                        max_tokens=int(args.reddit_target - total),
                    )
                    total += meta["tokens"] if meta else 0
                    for stale in cache.glob(f"comments_{month}.parquet"):
                        stale.unlink()
                    if prev:
                        for stale in cache.glob(f"submissions_{prev}.parquet"):
                            stale.unlink()
            elif unit == "image_reactions":
                dd_docs = 0
                for u in DISCORD_UNIT_RANGES:
                    done = unit_done(spool_dir, 4, u)
                    if done is None:
                        raise SystemExit(f"image_reactions needs {u} to be built first")
                    dd_docs += done["docs"]
                n_img = int(round(dd_docs * IMAGE_REACTION_FRAC / (1 - IMAGE_REACTION_FRAC)))
                run_unit(unit, 4, spool_dir, tokenizer, block, deduper,
                         lambda proc, spool: build_image_reactions(proc, spool, n_img, random.Random(SEED + 5)))
            else:
                run_unit(unit, phase, spool_dir, tokenizer, block, deduper, builders[unit], max_tokens=cap(unit))

    if args.no_finalize:
        return 0
    phases = [int(p) for p in args.phases.split(",") if p]
    notes = {}
    for p in spool_dir.glob("phase*/*.unavailable"):
        notes[f"{p.stem} skipped"] = p.read_text().strip()
    manifest = finalize(spool_dir, args.out, phases, tokenizer, phase_caps=dict(PHASE_TARGET_TOKENS), notes=notes)
    shard_check = check_shards(args.out, manifest, tokenizer)
    manifest["shard_check"] = shard_check
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    report = write_report(args.out, manifest, tokenizer, notes=args.note, shard_check=shard_check)
    log(f"wrote {report}; shard check {shard_check}")
    if not args.keep_spool:
        for p in spool_dir.glob("phase*/*.npz"):
            p.unlink()
        import shutil

        for d in (raw_dir, cache):  # raw downloads and filtered caches are not kept
            shutil.rmtree(d, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
