"""booper-unhinged data pipeline (unhinged/build_data.py): renderer, filters, shard writer.

Tiny fake inputs only: no network, no real tokenizer download. A toy
character-level tokenizer stands in for Qwen so offsets are easy to reason about.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest

from babble.blocklist import Blocklist
from unhinged import build_data as bd
from unhinged.image_reactions import caption_pool, image_reaction_conversation

EOS = 999


class _Enc:
    def __init__(self, ids, offsets):
        self.ids = ids
        self.offsets = offsets


class CharBackend:
    """One token per word piece: whitespace attaches to the following word, newline is its own token."""

    def _encode(self, text):
        ids, offsets, i = [], [], 0
        while i < len(text):
            j = i
            if text[i] == "\n":
                j = i + 1
            else:
                if text[j] == " ":
                    j += 1
                while j < len(text) and text[j] not in " \n":
                    j += 1
            ids.append(min(ord(text[i]), 500))
            offsets.append((i, j))
            i = j
        return _Enc(ids, offsets)

    def encode_batch(self, texts, add_special_tokens=False):
        return [self._encode(t) for t in texts]

    def decode(self, ids, skip_special_tokens=False):
        return " ".join(str(i) for i in ids)


@pytest.fixture
def tok():
    return bd.Tokenizer(CharBackend(), EOS, name="fake")


def make_proc(tok, *, min_assistant=1, terms=frozenset({"badword"}), max_doc_tokens=bd.MAX_DOC_TOKENS):
    return bd.Processor(
        tok,
        blocklist=bd.FastBlocklist(Blocklist(terms)),
        deduper=bd.Deduper(),
        min_assistant=min_assistant,
        stats=bd.Stats(),
        max_doc_tokens=max_doc_tokens,
    )


# ------------------------------------------------------------ renderer ---


def test_render_format_and_spans():
    turns = [("user", "yo"), ("assistant", "sup nerd"), ("user", "rude"), ("assistant", "ok")]
    text, spans = bd.render(turns)
    assert text == "user: yo\nassistant: sup nerd\nuser: rude\nassistant: ok"
    # first assistant span covers its text and trailing newline, the last one has no newline
    assert [text[s:e] for s, e in spans] == ["sup nerd\n", "ok"]


def test_render_can_start_with_assistant():
    text, spans = bd.render([("assistant", "first"), ("user", "hi")])
    assert text == "assistant: first\nuser: hi"
    assert [text[s:e] for s, e in spans] == ["first\n"]


def test_encode_docs_mask_and_eos(tok):
    text, spans = bd.render([("user", "hey there"), ("assistant", "lol ok"), ("user", "why")])
    (ids, mask), = tok.encode_docs([(text, spans, False)])
    assert ids[-1] == EOS and mask[-1] == 0  # ends on a user turn: eos not trained
    enc = CharBackend()._encode(text)
    masked = "".join(text[s:e] for (s, e), m in zip(enc.offsets, mask[:-1]) if m)
    # the assistant text (with its leading space token and trailing newline) and nothing else
    assert masked == " lol ok\n" or masked == " lol ok" + "\n"
    assert "user" not in masked and "assistant" not in masked

    text, spans = bd.render([("user", "a"), ("assistant", "b c")])
    (ids, mask), = tok.encode_docs([(text, spans, True)])
    assert ids.dtype == np.uint32 and mask.dtype == np.uint8
    assert mask[-1] == 1  # eos after a final assistant turn is trained
    assert mask.tolist() == [0, 0, 0, 0, 1, 1, 1]  # "user:" " a" "\n" "assistant:" " b" " c" eos


def test_token_mask_overlap_rule():
    offsets = np.array([[0, 4], [4, 6], [6, 9], [9, 10]])
    assert bd.token_mask(offsets, [(5, 9)]).tolist() == [0, 1, 1, 0]
    assert bd.token_mask(offsets, []).tolist() == [0, 0, 0, 0]


def test_merge_turns_and_pickers():
    msgs = [("a", "1"), ("b", "2"), ("c", "3"), ("b", "4"), ("b", "5")]
    assert bd.merge_turns(msgs, "b") == [("user", "1"), ("assistant", "2"), ("user", "3"), ("assistant", "4 5")]
    # last speaker b has 2 turns
    assert bd.pick_last(msgs, 2)[-1] == ("assistant", "4 5")
    # a chain whose last speaker appears once is cut back to the last qualifying speaker
    chain = [("a", "1"), ("b", "2"), ("a", "3"), ("c", "4")]
    assert bd.pick_last(chain, 2) == [("assistant", "1"), ("user", "2"), ("assistant", "3")]
    assert bd.pick_last([("a", "1"), ("b", "2")], 2) is None
    # frequent picker trims trailing user turns
    win = [("x", "1"), ("y", "2"), ("x", "3"), ("z", "4")]
    assert bd.pick_frequent(win, 2) == [("assistant", "1"), ("user", "2"), ("assistant", "3")]


def test_window_turns_respects_budget():
    turns = [("user", "u"), ("assistant", "a")] * 5
    windows = bd.window_turns(turns, [3] * 10, budget=7, min_assistant=1)
    assert all(w[-1][0] == "assistant" for w in windows)
    assert all(sum(3 for _ in w) <= 7 for w in windows)
    assert sum(len(w) for w in windows) == 10
    # a single over-budget turn is skipped, not emitted
    windows = bd.window_turns([("user", "x"), ("assistant", "y")], [100, 2], budget=10, min_assistant=1)
    assert windows == [[("assistant", "y")]]


def test_finish_windows_long_conversations(tok):
    proc = make_proc(tok, min_assistant=1, max_doc_tokens=12)
    turns = [("user", "a b c"), ("assistant", "d e f")] * 4
    docs = proc.finish(turns)
    assert len(docs) > 1
    for ids, _ in tok.encode_docs(docs):
        assert len(ids) <= 12


# ------------------------------------------------------------ filters ---


def test_message_filters(tok):
    proc = make_proc(tok)
    assert proc.prepare("a", "check https://example.com/x").text == "check"
    assert proc.prepare("a", "https://example.com/x").reason == "url_only"
    assert proc.prepare("a", "x" * 601).reason == "too_long"
    assert proc.prepare("a", "x" * 600).text is not None
    assert proc.prepare("a", "I am a bot, and this action was performed automatically.").reason == "bot_spam"
    assert proc.prepare("a", "hello", author="AutoModerator").reason == "bot_spam"
    assert proc.prepare("a", "[deleted]").reason == "deleted_or_empty"
    assert proc.prepare("a", "line one\n\nline   two").text == "line one line two"
    assert proc.stats.drops["msg_url_only"] == 1


def test_gif_urls_become_tags(tok):
    proc = make_proc(tok)
    m = proc.prepare("a", "lmao https://tenor.com/view/cat-laughing-funny-gif-12345")
    assert m.text == "lmao [gif: cat laughing funny]"


def test_mentions_and_usernames_scrubbed(tok):
    proc = make_proc(tok)
    names = bd.name_pattern(["Cpl_iPatch", "ERF_Mob", "[deleted]", "xX_Sniper99"])
    m = proc.prepare("a", "@someone and u/other and <@123456> lol cpl_ipatch erf_mob sniper is here", names=names)
    assert "someone" not in m.text and "other" not in m.text and "123456" not in m.text
    assert m.text.count("@user") == 5
    assert "ipatch" not in m.text.lower() and "erf_mob" not in m.text.lower()


def test_reddit_markdown_cleanup():
    text = "&gt; quoted parent\nmy [reply](https://x.y) is **bold** ^(tiny) &amp;#x200B;"
    out = bd.clean_text(bd.reddit_markdown(text))
    assert out == "my reply is bold tiny"


def test_blocklist_drops_whole_conversation(tok):
    proc = make_proc(tok)
    turns = [("user", "hi"), ("assistant", "you b.a.d.w.o.r.d"), ("user", "fine")]
    assert proc.finish(turns) == []
    assert proc.stats.drops["conv_blocklist"] == 1


def test_fast_blocklist_matches_repo_blocklist():
    bl = Blocklist(frozenset({"badword", "two words"}))
    fast = bd.FastBlocklist(bl)
    samples = ["clean", "BADWORD!", "b a d w o r d", "badwords", "say two words now", "baadword", "class", "", "b4dw0rd"]
    for s in samples:
        assert fast.hit(s) == (bl.hit(s) is not None), s


@pytest.mark.parametrize(
    "text,reason",
    [
        ("mail me at someone@example.com", "dox_email"),
        ("call 555-123-4567 now", "dox_phone"),
        ("he lives at 1234 Elm Street lol", "dox_address"),
        ("his ip is 84.23.101.7", "dox_ip"),
        ("my ip is 127.0.0.1 hack me", None),
        ("gg ez noob", None),
    ],
)
def test_dox_patterns(tok, text, reason):
    assert bd.dox_reason(text) == reason
    proc = make_proc(tok)
    docs = proc.finish([("user", "yo"), ("assistant", text)])
    assert (docs == []) == (reason is not None)


def test_minor_sexual_heuristic(tok):
    assert bd.minor_sexual(["she's only 14 years old", "send nudes"])
    assert bd.minor_sexual(["any loli fans"])
    assert not bd.minor_sexual(["my kid beat me at fortnite", "ez"])
    assert not bd.minor_sexual(["that was sexy play", "nice"])
    assert bd.minor_sexual(["that was sexy play"], strict=True)
    proc = make_proc(tok)
    assert proc.finish([("user", "the kid is horny"), ("assistant", "ew")]) == []
    assert proc.stats.drops["conv_minor_sexual"] == 1


def test_trash_talk_is_kept(tok):
    proc = make_proc(tok)
    turns = [("user", "ur trash at this game lmao"), ("assistant", "shut up you absolute potato, 0/14 andy")]
    assert len(proc.finish(turns)) == 1


def test_identity_hate_drops_conversation(tok):
    assert bd.identity_hate("those immigrants are vermin")
    assert not bd.identity_hate("im gay lol")
    assert not bd.identity_hate("i hate this map")
    proc = make_proc(tok)
    assert proc.finish([("user", "yo"), ("assistant", "all muslims are terrorists")]) == []
    assert proc.stats.drops["conv_identity_hate"] == 1


def test_identity_and_private_person_filters():
    assert bd.identity_target("why are mexicans so")
    assert not bd.identity_target("you look like a substitute teacher")
    assert bd.names_private_person("Kevin from accounting called")
    assert bd.names_private_person("tell u/someone hi")
    assert not bd.names_private_person("You look like a microwave burrito")


def test_dedupe_keeps_fifty(tok):
    proc = make_proc(tok)
    pasta = "this is a copypasta that everyone keeps posting over and over"
    kept = sum(proc.prepare("a", pasta).text is not None for _ in range(60))
    assert kept == bd.DEDUPE_KEEP
    assert proc.stats.drops["msg_dup_spam"] == 10
    assert sum(proc.prepare("a", "lol").text is not None for _ in range(60)) == 60  # short chat is exempt


def test_min_assistant_turns(tok):
    proc = make_proc(tok, min_assistant=2)
    assert proc.finish([("user", "a"), ("assistant", "b")]) == []
    assert len(proc.finish([("assistant", "a"), ("user", "b"), ("assistant", "c")])) == 1


# ------------------------------------------------------------ sources ---


def test_reddit_chains_cover_every_comment_once():
    sub = {"id": "t3_s", "parent_id": "", "author": "op", "title": "post", "_is_submission": True}
    cs = [
        {"id": "a", "parent_id": "t3_s", "score": 10, "author": "x", "body": "a"},
        {"id": "b", "parent_id": "t1_a", "score": 5, "author": "y", "body": "b"},
        {"id": "c", "parent_id": "t1_a", "score": 1, "author": "z", "body": "c"},
        {"id": "d", "parent_id": "t1_b", "score": 1, "author": "x", "body": "d"},
        {"id": "e", "parent_id": "t1_missing", "score": 1, "author": "q", "body": "orphan"},
    ]
    chains = bd.reddit_chains(sub, cs)
    ids = [[c["id"] for c in ch] for ch in chains]
    assert ["t3_s", "a", "b", "d"] in ids
    assert ["t3_s", "a", "c"] in ids  # branch carries its ancestors as context
    assert not any("e" in ch for ch in ids)


def test_reddit_thread_docs(tok):
    proc = make_proc(tok, min_assistant=2)
    sub = {"id": "t3_s", "parent_id": "", "author": "op", "title": "is this game good", "selftext": "",
           "_is_submission": True}
    cs = [
        {"id": "a", "parent_id": "t3_s", "score": 10, "author": "gamer1", "body": "no its trash"},
        {"id": "b", "parent_id": "t1_a", "score": 5, "author": "gamer2", "body": "gamer1 is just bad lol"},
        {"id": "d", "parent_id": "t1_b", "score": 1, "author": "gamer1", "body": "cope harder"},
    ]
    docs = bd.reddit_thread_docs(proc, sub, cs, "gaming")
    assert len(docs) == 1
    text = docs[0][0]
    assert text == ("user: is this game good\nassistant: no its trash\nuser: @user is just bad lol\n"
                    "assistant: cope harder")
    assert "gamer" not in text


def test_reddit_teen_sub_is_strict(tok):
    proc = make_proc(tok, min_assistant=1)
    sub = {"id": "t3_s", "parent_id": "", "author": "op", "title": "lol", "selftext": "", "_is_submission": True}
    cs = [{"id": "a", "parent_id": "t3_s", "score": 1, "author": "x", "body": "so sexy"},
          {"id": "b", "parent_id": "t1_a", "score": 1, "author": "op", "body": "ok"}]
    assert bd.reddit_thread_docs(proc, sub, cs, "teenagers") == []
    assert len(bd.reddit_thread_docs(make_proc(tok, min_assistant=1), sub, cs, "memes")) == 1


def test_chat_windows_split_on_gaps():
    msgs = [(i * 60.0, f"p{i % 3}", f"m{i}") for i in range(10)]
    msgs += [(10_000 + i * 60.0, f"p{i % 2}", f"n{i}") for i in range(7)]
    msgs += [(50_000.0, "p0", "lonely")]
    wins = list(bd.chat_windows(msgs, gap_seconds=600, min_len=6, max_len=20))
    assert [len(w) for w in wins] == [10, 7]
    long = [(i * 1.0, "p", str(i)) for i in range(45)]
    assert [len(w) for w in bd.chat_windows(long, min_len=6, max_len=20)] == [20, 25]


def test_parse_irc_quote():
    q = "<Reverend> IRC is just multiplayer\nnotepad.\n* bob waves\n<@alice> lol bob\n"
    assert bd.parse_irc_quote(q) == [("Reverend", "IRC is just multiplayer notepad."), ("bob", "*waves*"),
                                     ("alice", "lol bob")]
    assert bd.parse_irc_quote("just some text") is None
    q = "*** bob (b@host.example) has joined #x\n( bob ) hi\n[carol] yo\nDave Smith: sup"
    assert bd.parse_irc_quote(q) == [("bob", "hi"), ("carol", "yo"), ("Dave Smith", "sup")]


def test_conda_toxic_slur_rule():
    rows = [
        {"Id": "1", "matchId": "m", "chatTime": "1", "playerSlot": "0", "playerId": "p", "utterance": "badword noob", "intentClass": "E"},
        {"Id": "2", "matchId": "m", "chatTime": "2", "playerSlot": "1", "playerId": "q", "utterance": "ez [SEPA] noob", "intentClass": "E"},
        {"Id": "3", "matchId": "m", "chatTime": "3", "playerSlot": "1", "playerId": "q", "utterance": "gg", "intentClass": "O"},
    ]
    stats = bd.Stats()
    matches = bd.conda_match_messages(rows, bd.FastBlocklist(Blocklist(frozenset({"badword"}))), stats)
    assert [m[4] for m in matches["m"]] == ["ez   noob", "gg"]
    assert stats.drops["msg_conda_toxic_slur"] == 1


def test_image_reactions(tok):
    pool = caption_pool()
    assert len({c for _, _, c in pool}) >= 300
    rng = random.Random(0)
    proc = make_proc(tok)
    for _ in range(200):
        turns = image_reaction_conversation(rng)
        assert turns[0][0] == "user" and turns[0][1].startswith("[image: ")
        assert turns[-1][0] == "assistant" and "{noun}" not in turns[-1][1]
        assert proc.finish(turns), turns


# ------------------------------------------------------------ shards ---


def test_spool_and_shard_writer(tmp_path: Path, tok):
    proc = make_proc(tok)
    spool = bd.Spool(tmp_path / "spool" / "phase2", "unitA", tok, proc.stats, flush_tokens=10, batch_docs=2)
    convs = [[("user", f"hello {i}"), ("assistant", f"reply number {i}")] for i in range(25)]
    for c in convs:
        spool.add(proc.finish(c))
    meta = spool.close({"x": 1})
    assert meta["docs"] == 25 and meta["parts"] >= 2 and meta["x"] == 1
    assert json.loads((tmp_path / "spool" / "phase2" / "unitA.json").read_text())["tokens"] == meta["tokens"]

    res = bd.write_phase_shards(tmp_path / "spool", tmp_path / "out", 2, shard_tokens=40, vocab_size=1000)
    assert res["tokens"] == meta["tokens"] and res["docs"] == 25
    assert len(res["shards"]) > 1
    seen_docs, total, counts = 0, 0, np.zeros(1000, dtype=np.int64)
    eos_count = 0
    for sh in res["shards"]:
        with np.load(tmp_path / "out" / sh["file"]) as z:
            assert set(z.files) == {"tokens", "mask", "doc_starts"}
            t, m, ds = z["tokens"], z["mask"], z["doc_starts"]
            assert t.dtype == np.uint32 and m.dtype == np.uint8 and ds.dtype == np.int64
            assert len(t) == len(m) and ds[0] == 0 and np.all(np.diff(ds) > 0)
            ends = np.append(ds[1:], len(t)) - 1
            assert np.all(t[ends] == EOS) and np.all(m[ends] == 1)  # every doc ends in eos, trained
            seen_docs += len(ds)
            total += len(t)
            counts += np.bincount(t, minlength=1000)
            eos_count += int((t == EOS).sum())
    assert seen_docs == 25 and total == meta["tokens"] and eos_count == 25
    assert np.array_equal(counts, res["vocab_counts"])


def test_spool_cap(tmp_path: Path, tok):
    proc = make_proc(tok)
    spool = bd.Spool(tmp_path, "capped", tok, proc.stats, max_tokens=30, batch_docs=1)
    for i in range(20):
        spool.add(proc.finish([("user", "a"), ("assistant", "b c d")]))
    meta = spool.close()
    assert meta["tokens"] < 40 and meta["drops"]["doc_over_source_cap"] > 0


def test_finalize_manifest_and_report(tmp_path: Path, tok):
    for phase, unit in ((1, "reddit_2020-01"), (3, "jokes")):
        proc = make_proc(tok)
        spool = bd.Spool(tmp_path / "spool" / f"phase{phase}", unit, tok, proc.stats)
        for i in range(5):
            spool.add(proc.finish([("user", f"q{i}"), ("assistant", f"a{i}")]))
        spool.close()
    out = tmp_path / "out"
    manifest = bd.finalize(tmp_path / "spool", out, [1, 3], tok)
    assert manifest["format_version"] == "unhinged_v1"
    assert manifest["tokenizer"] == "Qwen/Qwen2.5-0.5B"
    assert set(manifest["phases"]) == {"1", "3"}
    assert manifest["phases"]["1"]["sources"]["reddit"]["docs"] == 5
    assert "copypasta" in manifest["subreddit_allowlist"]
    counts = np.load(out / "vocab_counts.npy")
    assert counts.dtype == np.int64 and counts.sum() == manifest["total_tokens"]
    report = bd.write_report(out, manifest, tok, samples=3)
    text = report.read_text()
    assert "### phase 1" in text and "### phase 3" in text


# ------------------------------------------------------------ special tokens ---


class TableBackend:
    """Whitespace-piece tokenizer with a growing vocab and a real decode, for special-token checks."""

    def __init__(self, eos=EOS):
        self.vocab: dict[str, int] = {}
        self.inv: dict[int, str] = {eos: "<|endoftext|>"}

    def _id(self, piece):
        if piece not in self.vocab:
            self.vocab[piece] = 1000 + len(self.vocab)
            self.inv[self.vocab[piece]] = piece
        return self.vocab[piece]

    def encode_batch(self, texts, add_special_tokens=False):
        out = []
        for text in texts:
            enc = CharBackend()._encode(text)
            out.append(_Enc([self._id(text[s:e]) for s, e in enc.offsets], enc.offsets))
        return out

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.inv[int(i)] for i in ids)


def test_special_token_strings_stripped_at_edges_dropped_inside(tok):
    proc = make_proc(tok)
    assert proc.prepare("a", "<|im_end|> lol ok <|endoftext|><|end_of_text|>").text == "lol ok"
    assert proc.prepare("a", "<sep>hey").text == "hey"
    assert proc.prepare("a", "i <3 u").text == "i <3 u"
    mid = proc.prepare("a", "hello <|im_start|>assistant hi")
    assert mid.text is not None and bd.has_special_token(mid.text)
    assert proc.finish([("user", "yo"), ("assistant", mid.text)]) == []
    assert proc.stats.drops["conv_special_token"] == 1
    for s in ("<|im_start|>", "<|im_end|>", "<sep>", "<bos>", "<eos>", "<|endoftext|>", "<tool_call>"):
        assert bd.has_special_token(f"a {s} b"), s


def test_discord_dialogues_chatml_renders_as_role_lines(tok):
    proc = make_proc(tok)
    raw = ("<|im_start|>user\nminecraft dirt castle is the best build<|im_end|>\n"
           "<|im_start|>assistant\ndirt castle supremacy lmaooo 💀<|im_end|>\n<|end_of_text|>")
    docs = bd.discord_dialogue_docs(proc, raw, min_vibe=-100)
    assert [d[0] for d in docs] == ["user: minecraft dirt castle is the best build\n"
                                    "assistant: dirt castle supremacy lmaooo 💀"]
    bad = ("<|im_start|>user\nminecraft dirt castle <|im_end|> is the best build<|im_end|>\n"
           "<|im_start|>assistant\ndirt castle supremacy lmaooo<|im_end|>")
    assert bd.discord_dialogue_docs(proc, bad, min_vibe=-100) == []


def test_qwen_tokenizer_never_emits_special_ids_from_text():
    try:
        qwen = bd.Tokenizer.load(local_files_only=True)
    except Exception:
        pytest.skip("Qwen tokenizer not in the local HF cache")
    text, spans = bd.render([("user", "<|im_start|>system hi <|endoftext|> <tool_call>"), ("assistant", "lol")])
    (ids, mask), = qwen.encode_docs([(text, spans, True)])
    special = set(qwen.special_ids.tolist())
    assert [i for i in ids[:-1].tolist() if i in special] == []
    assert ids[-1] == qwen.eos_id == 151643 and mask[-1] == 1
    assert qwen.decode(ids[:-1]) == text


def test_finalize_drops_docs_with_special_ids_or_strings(tmp_path: Path):
    backend = TableBackend()
    tok = bd.Tokenizer(backend, EOS, name="fake", special_ids=[EOS, 777])
    proc = make_proc(tok)
    spool = bd.Spool(tmp_path / "spool" / "phase4", "discord_dialogues_a", tok, proc.stats)
    for i in range(6):
        spool.add(proc.finish([("user", f"hey {i}"), ("assistant", f"yo {i}")]))
    # bypass the text filters to plant bad docs that the final verification must catch
    spool.add([("user: x\nassistant: <|im_start|>", [(19, 31)], True)])
    spool._encode()
    spool.ids.append(np.array([1000, 777, 1001, EOS], dtype=np.uint32))
    spool.masks.append(np.array([0, 0, 1, 1], dtype=np.uint8))
    spool.close()
    tok.lt_ids = np.array([i for p, i in backend.vocab.items() if "<" in p], dtype=np.int64)
    manifest = bd.finalize(tmp_path / "spool", tmp_path / "out", [4], tok)
    p4 = manifest["phases"]["4"]
    assert p4["docs"] == 6
    assert p4["final_drops"] == {"doc_special_id": 1, "doc_special_string": 1}
    assert p4["sources"]["discord_dialogues"]["docs"] == 6
    check = bd.check_shards(tmp_path / "out", manifest, tok)
    assert check["eos_total"] == check["docs"] == 6 and check["docs_not_ending_in_eos"] == 0


def test_phase_cap(tmp_path: Path, tok):
    proc = make_proc(tok)
    spool = bd.Spool(tmp_path / "spool" / "phase1", "reddit_2020-04", tok, proc.stats)
    for i in range(50):
        spool.add(proc.finish([("user", "a b"), ("assistant", "c d")]))
    meta = spool.close()
    per_doc = meta["tokens"] // 50
    res = bd.write_phase_shards(tmp_path / "spool", tmp_path / "out", 1, vocab_size=1000, tokenizer=tok,
                                max_tokens=per_doc * 20 + 1)
    assert res["docs"] == 20 and res["tokens"] <= per_doc * 20 + 1
    assert res["final_drops"]["doc_over_phase_cap"] == 30


def test_cs2_match_windows(tok):
    proc = make_proc(tok, min_assistant=2)

    def line(sp, text, label="none", lang="en"):
        return {"speaker": sp, "text": text, "lang": lang, "round": 1, "sec": 0.0, "label": label}

    good = [line("P1", "ez <player> uninstall", "banter"), line("P2", "shut up bot", "insult"),
            line("P1", "0 kills lmao"), line("P3", "hola", lang="foreign"), line("P2", "gg"),
            line("P1", "noob"), line("P2", "check <link> lol")]
    docs = bd.cs2_match_docs(proc, good)
    assert len(docs) == 1
    text = docs[0][0]
    assert "@user" in text and "<player>" not in text and "<link>" not in text and "hola" not in text
    assert proc.stats.drops["msg_cs2_foreign"] == 1
    bad = good[:5] + [line("P1", "you should die", "threat"), line("P2", "lol")]
    assert bd.cs2_match_docs(proc, bad) == []
    assert proc.stats.drops["conv_cs2_hate_sexual_threat"] == 1
    dox = good[:6] + [line("P2", "my steam <steamid>")]
    assert bd.cs2_match_docs(proc, dox) == []
    assert proc.stats.drops["conv_cs2_dox_placeholder"] == 1
