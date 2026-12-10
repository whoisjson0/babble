"""QA-heavy extra data for the low-rank head fit (public sources only, the qa-v1 builders).

The head fit distills toward the live model's own logits, so this data cannot
teach answers the teacher does not give; it only makes sure the factorized head
is fitted on the hidden states QA prompts produce, where the Discord-only fit
lost a third of QA accuracy.

    .venv/bin/python experiments/lr_head_data.py runs/gqa/qa_extra.npz
"""
from __future__ import annotations

import itertools
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:] = [p for p in sys.path if Path(p or ".").resolve() != Path(__file__).resolve().parent]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "sft"))
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")

import sft_longform as S  # noqa: E402
from tokenizers import Tokenizer  # noqa: E402

BASE = Path.home() / "babble-live/artifacts/hf-booper-surgery-L0123-k1.0"


def main() -> None:
    out = Path(sys.argv[1])
    tok = Tokenizer.from_file(str(BASE / "tokenizer.json"))
    args = SimpleNamespace(min_response=1, prompt_budget=1536, seq_len=2048, history_turns=8)
    plan = [
        ("nq", lambda: S._single_record_groups("nq", S._nq_records("train")), 20000),
        ("dolly", lambda: S._single_record_groups("dolly", S._dolly_records("train")), 6000),
        ("wiki", lambda: S._single_record_groups("wiki", S._wiki_records()), 10000),
        ("arith", lambda: S.arith_groups(7), 6000),
        ("smol", lambda: S._single_record_groups("smol", S._smol_short_records()), 8000),
        ("no_robots_train", lambda: S._single_record_groups("nrt", S._no_robots_records("train")), 6000),
    ]
    allx = []
    for name, make, want in plan:
        try:
            recs = S._collect_groups(make(), want)
        except Exception as e:  # a source missing from the offline cache is skipped, not fatal
            print(f"{name}: skipped ({type(e).__name__}: {e})", flush=True)
            continue
        ex = S._tokenize_records(tok, recs, args)
        print(f"{name}: {len(ex)} examples, {sum(len(t) for t, _ in ex)} tokens", flush=True)
        allx.extend(ex)
    np.savez(out, train=np.array(allx, dtype=object))
    print(f"total {len(allx)} examples, {sum(len(t) for t, _ in allx)} tokens -> {out}")


if __name__ == "__main__":
    main()
