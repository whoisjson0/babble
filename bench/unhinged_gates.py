"""booper-unhinged runtime gates: native int8 vs transformers fp32 parity and speed.

    PYTHONPATH=. .venv/bin/python bench/unhinged_gates.py ~/booper-unhinged/booper-u1/export \
        [--out DIR] [--threads 4] [--kv q16] [--skip-speed] [--skip-parity] [--json results.json]

Parity: 20 conversations (single- and multi-turn, an `[image: ...]` post).
For each, both runtimes generate greedily (restricted keep_ids head, same
stop rules); we report exact token/text matches, then teacher-force the
transformers continuation through both and report top-1 agreement over the
reply positions (and over every position).

Speed: a ~200-token prompt; TTFT (prefill + first token) and decode tok/s
over 96 forced tokens (stops off), native vs transformers. Single run; the
live bot shares this box, so note its load alongside the numbers.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from babble.unhinged_backend import NativeUnhingedGenerator, TorchUnhingedGenerator  # noqa: E402

CONVOS: list[list[tuple[str, str]]] = [
    [("user", "yo booper whats up")],
    [("user", "[image: a plate of ramen]")],
    [("user", "you're so bad at this game lmao")],
    [("user", "booper whats 2+2")],
    [("user", "can you help me with my homework")],
    [("user", "goodnight booper")],
    [("user", "who would win in a fight, a goose or a toddler")],
    [("user", "i just got diamonds in minecraft")],
    [("user", "rate my setup [image: a messy desk with three monitors and energy drink cans]")],
    [("user", "my code compiles but does nothing")],
    [("user", "hey booper"), ("assistant", "what do you want"), ("user", "rude. i want a pizza")],
    [("user", "i lost again in cs2"), ("assistant", "skill issue honestly"), ("user", "it was my teammates i swear")],
    [("user", "tell me a joke"), ("assistant", "your aim"), ("user", "ok that one hurt"), ("assistant", "good"),
     ("user", "tell me another one")],
    [("user", "[image: a cat sitting in a cardboard box]"), ("assistant", "peak real estate"), ("user", "his name is biscuit")],
    [("user", "what's the best programming language"), ("assistant", "the one that pays"), ("user", "so python?")],
    [("user", "booper are you sentient"), ("assistant", "only on weekends"), ("user", "it's saturday")],
    [("user", "i made dinner [image: a plate of ramen]"), ("assistant", "did you make it or did the microwave"),
     ("user", "the microwave helped")],
    [("user", "roast me"), ("assistant", "you asked a bot to roast you on a saturday night"), ("user", "damn")],
    [("user", "how do i exit vim")],
    [("user", "good morning everyone"), ("assistant", "it's 3pm"), ("user", "good morning anyway"),
     ("assistant", "respect"), ("user", "what are we doing today")],
]

LONG = [
    ("user", "ok so long story but i need advice. my roommate keeps eating my food from the fridge even though i "
             "labeled everything with my name and the date, and when i asked him about it he said he thought it was "
             "communal because it was on the middle shelf"),
    ("assistant", "the middle shelf defense is the weakest legal argument i have ever heard"),
    ("user", "right?? and then yesterday he ate the leftover birthday cake my mom made me and when i got mad he "
             "said i was overreacting and that cake is meant to be shared. i don't even know what to say to that. "
             "should i put a lock on the fridge or just move out"),
    ("assistant", "lock the fridge and send him the invoice"),
    ("user", "lmao an invoice. what would i even charge him for a slice of cake, emotional damages included? also "
             "he plays guitar at 2am every night and he only knows one song, it's wonderwall, every single night"),
]


def native_greedy_tokens(gen: NativeUnhingedGenerator, ids: list[int]) -> list[int]:
    gen.sampling.greedy = True
    gen._snap = None
    out, _ = gen._generate(ids)
    return out


def torch_greedy_tokens(gen: TorchUnhingedGenerator, ids: list[int]) -> list[int]:
    gen.sampling.greedy = True
    out, _ = gen._generate(ids)
    return out


def parity(nat, ref) -> dict:
    rows = []
    exact_tok = exact_txt = 0
    agree_reply = n_reply = agree_all = n_all = 0
    for conv in CONVOS:
        ids = nat.prompt_ids(conv)
        a = native_greedy_tokens(nat, ids)
        b = torch_greedy_tokens(ref, ids)
        ta, tb = nat._finish(a), ref._finish(b)
        exact_tok += a == b
        exact_txt += ta == tb
        seq = ids + [int(ref.keep_ids[t]) for t in b]
        la = nat.head_logits(seq)
        lb = ref.head_logits(seq)
        p = len(ids) - 1
        am, bm = la.argmax(-1), lb.argmax(-1)
        r_ok = int((am[p : len(seq) - 1] == bm[p : len(seq) - 1]).sum())
        r_n = len(seq) - 1 - p
        agree_reply += r_ok
        n_reply += r_n
        agree_all += int((am == bm).sum())
        n_all += len(seq)
        rows.append({"prompt": conv[-1][1][:50], "native": ta, "transformers": tb, "tokens_equal": a == b,
                     "reply_top1": f"{r_ok}/{r_n}", "max_abs_logit_diff": float(np.abs(la - lb).max())})
    return {
        "prompts": len(CONVOS),
        "exact_token_match": exact_tok,
        "exact_text_match": exact_txt,
        "teacher_forced_top1_reply": agree_reply / max(1, n_reply),
        "teacher_forced_reply_positions": n_reply,
        "teacher_forced_top1_all": agree_all / max(1, n_all),
        "teacher_forced_all_positions": n_all,
        "rows": rows,
    }


def speed(nat, ref, new: int = 96) -> dict:
    from babble._native import SampleParams

    ids = nat.prompt_ids(LONG)
    out = {"prompt_tokens": len(ids), "new_tokens": new, "loadavg": os.getloadavg()}
    # native: stops off, exactly `new` tokens
    lib, h = nat.lib, nat._h
    lib.eng_set_stop_tokens(h, None, 0)
    e = nat._eids(ids)
    sp = SampleParams(0, 0.8, 0, 0.9, 1.1, 0, nat.eot_head, 0, 0.0, 0.0)
    toks = np.empty(new, dtype=np.int32)
    cnt = np.empty(1, dtype=np.int32)
    lp = np.empty(1, dtype=np.float64)
    tm = np.zeros(4, dtype=np.float64)
    runs = []
    for i in range(3):  # first run warms the pool/pages; report best and the last
        rc = lib.eng_generate(h, e.ctypes.data, len(e), 0, None, 0, None, 1, new, ctypes.byref(sp),
                              ctypes.c_uint64(i + 1), toks.ctypes.data, cnt.ctypes.data, lp.ctypes.data, tm.ctypes.data)
        assert rc > 0, rc
        runs.append({"ttft_s": float(tm[1]), "decode_tok_s": (int(cnt[0]) - 1) / (float(tm[3]) - float(tm[1]))})
    stops = np.asarray(nat.stop_heads, dtype=np.int32)
    lib.eng_set_stop_tokens(h, stops.ctypes.data, len(stops))
    out["native"] = {"threads": nat.threads, "kv": nat.kv, "runs": runs,
                     "ttft_s": min(r["ttft_s"] for r in runs), "decode_tok_s": max(r["decode_tok_s"] for r in runs)}
    # native: second conversation turn reusing the prompt KV (the bot's steady state)
    nat.sampling.greedy = False
    nat._snap = None
    nat.reply(LONG)
    nat.reply(LONG + [("assistant", "charge him for the wonderwall too"), ("user", "how much for wonderwall")])
    out["native"]["turn2_with_prefix_reuse"] = dict(nat.last_stats)
    # transformers
    import torch

    t_runs = []
    for i in range(2):
        with torch.inference_mode():
            t0 = time.perf_counter()
            hdn, past = ref._hidden(torch.tensor([ids]))
            tok = int(torch.argmax(hdn[0, -1] @ ref.head_w.t()))
            t1 = time.perf_counter()
            for _ in range(new - 1):
                hdn, past = ref._hidden(torch.tensor([[int(ref.keep_ids[tok])]]), past)
                tok = int(torch.argmax(hdn[0, -1] @ ref.head_w.t()))
            t2 = time.perf_counter()
        t_runs.append({"ttft_s": t1 - t0, "decode_tok_s": (new - 1) / (t2 - t1)})
    out["transformers"] = {"torch_threads": torch.get_num_threads(), "runs": t_runs,
                           "ttft_s": min(r["ttft_s"] for r in t_runs),
                           "decode_tok_s": max(r["decode_tok_s"] for r in t_runs)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--kv", default="q16")
    ap.add_argument("--skip-speed", action="store_true")
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument("--json", default=None)
    args = ap.parse_args()
    nat = NativeUnhingedGenerator(args.model_dir, out_dir=args.out, threads=args.threads, kv=args.kv, greedy=True)
    ref = TorchUnhingedGenerator(args.model_dir, greedy=True)
    res: dict = {"build": str(nat.build.path)}
    if not args.skip_parity:
        res["parity"] = parity(nat, ref)
        p = res["parity"]
        for r in p["rows"]:
            print(("==" if r["tokens_equal"] else "!=") + f" {r['prompt']!r}: native={r['native']!r} | tf={r['transformers']!r}"
                  f" | top1 {r['reply_top1']} | maxdiff {r['max_abs_logit_diff']:.2f}")
        print(f"exact token match {p['exact_token_match']}/{p['prompts']}, text {p['exact_text_match']}/{p['prompts']}; "
              f"teacher-forced top-1: reply {p['teacher_forced_top1_reply']:.4f} over {p['teacher_forced_reply_positions']}, "
              f"all {p['teacher_forced_top1_all']:.4f} over {p['teacher_forced_all_positions']}")
    if not args.skip_speed:
        res["speed"] = s = speed(nat, ref)
        print(json.dumps(s, indent=1))
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
