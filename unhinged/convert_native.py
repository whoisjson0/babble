"""Convert a booper-unhinged export to the native engine's int8 file.

    .venv/bin/python unhinged/convert_native.py ~/booper-unhinged/booper-u1/export [--out DIR] [--force]

Writes ``native-int8.safetensors`` (int8 per-row-scaled matrices, fp32
biases/norms, the tied embedding in engine id order -- keep_ids first) into
``--out``, or next to the export when that directory is writable, else under
``~/.cache/babble/unhinged/``. `babble.unhinged_backend.load_unhinged_generator`
does the same conversion on first load; running it ahead of time just moves
the ~1 minute of work off the bot's startup. The file carries a fingerprint of
the export and is redone automatically when the export changes.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from babble.unhinged_backend import UnhingedUnavailable, convert_export  # noqa: E402


class _PrintLog:
    def event(self, name: str, **fields) -> None:
        print(name, fields)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="directory for native-int8.safetensors")
    ap.add_argument("--force", action="store_true", help="reconvert even if a matching file exists")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    try:
        path = convert_export(args.model_dir, args.out, force=args.force, log=_PrintLog())
    except UnhingedUnavailable as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"{path} ({path.stat().st_size / 1e6:.0f} MB, {time.perf_counter() - t0:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
