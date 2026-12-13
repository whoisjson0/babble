"""Generator for booper-unhinged (Qwen2.5-0.5B fine-tune, export format `unhinged_v1`).

This module is the one seam between the bot (`babble/unhinged_mode.py`, which
decides *when* unhinged mode answers) and the runtime that produces the text
(native C++ engine, falling back to transformers).

Contract (keep stable -- the bot and its tests code against it):

    gen = load_unhinged_generator(model_dir, log=None)
    reply: str = gen.reply(history)

- `model_dir` is an export directory as written by `unhinged/train.py`
  (config.json, model.safetensors, tokenizer.json, keep_ids.npy,
  booper_unhinged.json with "format": "unhinged_v1").
- `history` is a list of (role, text) with role in {"user", "assistant"},
  oldest first, ending with a "user" turn. The prompt is those turns rendered
  as `user: …` / `assistant: …` lines joined by "\\n", followed by
  "\\nassistant:"; generation stops at the next "\\nuser:" line, a bare
  newline-terminated turn, or `<|endoftext|>`.
- Output logits are restricted to `keep_ids` (the only rows the fine-tune
  trained).
- `reply` returns the stripped reply text (possibly empty) and never raises
  for content reasons; load errors raise `UnhingedUnavailable`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, Sequence


class UnhingedUnavailable(RuntimeError):
    """The unhinged model can't be loaded or run here."""


class UnhingedGenerator(Protocol):
    def reply(self, history: Sequence[tuple[str, str]]) -> str: ...


def load_unhinged_generator(model_dir: str | Path, log=None) -> UnhingedGenerator:
    raise UnhingedUnavailable("unhinged runtime not implemented yet")
