"""Native-engine decode speed and TTFT for several exports, interleaved.

    python bench/gqa_speed.py DIR [DIR ...] [--rounds 5] [--threads 4] [--out results.json]

For every model and prompt length (27 and 1536 tokens by default) it runs
`NativeEngine.generate` greedy for 64 new tokens with <eos> disabled, with one
stream (decode-1, the latency a single reply sees) and with 4 streams (the
live best_of=4 shape). Reported per cell, medians over rounds:

* TTFT: engine entry to first sampled token (prefill + first head), ms
* decode tok/s per stream: 63 / (total - TTFT)

Models run in round-robin order inside each round, so background load on a
shared box hits every model alike. Holds /tmp/babble-bench.lock while
measuring (the convention other benches on this box use).
"""

from __future__ import annotations

import argparse
import fcntl
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from babble.leanserve import SamplingConfig  # noqa: E402
from babble.nativeserve import NativeEngine  # noqa: E402


def prompt_ids(tok_path: Path, n: int) -> list[int]:
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_path))
    text = (ROOT / "README.md").read_text()
    ids = tok.encode(text, add_special_tokens=False).ids
    bos, sep = tok.token_to_id("<bos>"), tok.token_to_id("<sep>")
    return [bos, *ids[: n - 2], sep]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("models", nargs="+", type=Path)
    ap.add_argument("--lengths", default="27,1536")
    ap.add_argument("--streams", default="1,4")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--kv", default="q16")
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    lengths = [int(x) for x in args.lengths.split(",")]
    streams = [int(x) for x in args.streams.split(",")]
    engines = {str(m): NativeEngine(m, threads=args.threads, kv=args.kv) for m in args.models}
    prompts = {L: prompt_ids(args.models[0] / "tokenizer.json", L) for L in lengths}
    sampling = SamplingConfig()
    eos = json.loads((args.models[0] / "config.json").read_text())["eos_token_id"]  # stop_at_eos is off
    res: dict[str, dict[str, dict[str, list[float]]]] = {m: {} for m in engines}
    with open("/tmp/babble-bench.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for _ in range(2):  # warm-up
            for eng in engines.values():
                eng.generate(prompts[lengths[0]], n=1, max_new=8, sampling=sampling, eos_id=eos, seed=0, greedy=True, stop_at_eos=False)
        for r in range(args.rounds):
            for L in lengths:
                for n in streams:
                    for m, eng in engines.items():
                        out = eng.generate(prompts[L], n=n, max_new=args.max_new, sampling=sampling, eos_id=eos, seed=r,
                                           greedy=True, stop_at_eos=False)
                        cell = res[m].setdefault(f"L{L}xN{n}", {"ttft_ms": [], "decode_tok_s": []})
                        cell["ttft_ms"].append(out.ttft_s * 1e3)
                        cell["decode_tok_s"].append((args.max_new - 1) / max(1e-9, out.total_s - out.ttft_s))
            print(f"round {r + 1}/{args.rounds} done", file=sys.stderr, flush=True)
    summary = {
        m: {c: {k: round(statistics.median(v), 1) for k, v in cell.items()} for c, cell in cells.items()}
        for m, cells in res.items()
    }
    for m, cells in summary.items():
        print(Path(m).parent.name if Path(m).name == "export" else Path(m).name)
        for c, v in cells.items():
            print(f"  {c:12s} TTFT {v['ttft_ms']:7.1f} ms   decode {v['decode_tok_s']:7.1f} tok/s")
    if args.out:
        args.out.write_text(json.dumps({"args": {k: str(v) for k, v in vars(args).items()}, "time": time.ctime(),
                                        "summary": summary, "raw": res}, indent=1))
    for eng in engines.values():
        eng.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
