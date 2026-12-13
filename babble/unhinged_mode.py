"""`/unhinged`: an opt-in second model for age-restricted channels.

booper-unhinged (a chaotic, trash-talking Qwen fine-tune, served through
`babble/unhinged_backend.py`) answers instead of the normal model when, and
only when, *all* of these hold at the moment of the reply:

* a server admin switched it on for the guild (`/unhinged on`, Manage Server);
* the channel the message arrived in is age-restricted (NSFW) *right now* --
  a thread inherits from its parent, and an unknown parent fails closed;
* the model could actually be loaded on this deployment.

Everything else is the ordinary bot. This module has no discord.py import so
the whole policy is testable with plain stand-ins; `bot.py` only translates
slash commands and gateway events into calls here.

How it plugs into `core.Babble` without touching it
---------------------------------------------------
`UnhingedMode.handle_message` is a drop-in for `Babble.handle_message`. For an
enabled guild it runs the real handler on a *shallow copy* of the brain that
shares every store (consent, corpus, exchanges, ...) but has

* `oracle = None`, so the Claude jackpot/slots path is off for the guild
  entirely -- no roll, no draft sampling, no announcement, no Claude call, in
  non-NSFW channels as well as NSFW ones;
* (NSFW only) `generator` swapped for a shim that renders the conversation as
  `(role, text)` turns, calls the unhinged model, and runs the result through
  the blocklist (regenerate once, then a neutral line).

Consent, first-contact prompts, commands and user-message capture therefore
run through exactly the code they always do. The one deliberate tightening:
a reply answered by the unhinged model has its `Exchange` stripped, so it can
never be graded, corrected, or turned into a post-train pair, and it never
continues into a prewarm. Its multi-turn context lives only in a small
in-memory, expiring chain buffer (never written to disk) and is only consulted
for people whose current consent allows retained context.
"""

from __future__ import annotations

import copy
import json
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, fields
from typing import Any, Callable

from .captioner import Captioner, with_image_tags
from .config import Settings
from .conversation import ConversationTurn
from .core import Generation, IncomingMessage, Reply
from .identity import Pseudonymiser
from .logs import NullLog
from .util import atomic_write_text, utcnow_iso

STATE_VERSION = 1

#: Posted, non-ephemerally, in the channel where an admin turns the mode on.
WARNING = (
    "unhinged mode is on. booper-unhinged will go off — it trash-talks and can get personal. "
    "it's an AI, not a real person, and nothing it says is meant seriously. "
    "admins can turn it off with /unhinged off."
)
#: What the unhinged model's reply is replaced with if it trips the blocklist twice.
NEUTRAL_FALLBACK = "nah, i'm not saying that one."

REFUSAL_PERMISSION = "you need the manage server permission to switch unhinged mode."
UNAVAILABLE = "unhinged mode isn't available on this deployment."
NSFW_ONLY_NOTE = (
    "heads up: this channel isn't age-restricted, and unhinged mode only takes effect "
    "in age-restricted channels. everywhere else booper stays normal."
)

#: How long a failed model load is remembered before the next reply retries it.
LOAD_RETRY_SECONDS = 60.0
#: In-memory chain buffer bounds (never persisted).
CHAIN_MAX_ENTRIES = 512
CHAIN_TTL_SECONDS = 3600.0


def channel_is_nsfw(channel: Any) -> bool:
    """Is this channel age-restricted *now*? Threads inherit from their parent.

    Reads the live flag every call. Fails closed: a thread whose parent is not
    cached, a DM, or anything without an `is_nsfw` is "not NSFW".
    """
    if channel is None:
        return False
    parent = getattr(channel, "parent", None)
    if parent is None and getattr(channel, "parent_id", None) is not None:
        return False  # a thread with an unresolvable parent
    target = parent if parent is not None else channel
    check = getattr(target, "is_nsfw", None)
    if not callable(check):
        return False
    try:
        return bool(check())
    except Exception:
        return False


def may_toggle(permissions: Any) -> bool:
    """Only Manage Server (or a superset, which discord.py folds in) may toggle."""
    return bool(permissions is not None and getattr(permissions, "manage_guild", False))


@dataclass(frozen=True)
class ToggleResult:
    ok: bool
    message: str
    #: Text to post visibly in the channel (only when mode was just enabled).
    announce: str | None = None


@dataclass(frozen=True)
class UnhingedReply(Reply):
    """A reply the unhinged model wrote. The adapter files its chain after sending."""

    author_id: str = ""
    channel_id: str = ""
    guild_id: str | None = None
    chain: tuple[ConversationTurn, ...] = ()


class UnhingedState:
    """Which guilds have it on. A small JSON file, written atomically.

    Keyed by guild *pseudonym* like every other store; it is per-guild, never
    per-person, so `!babble forget` has nothing to find here.
    """

    def __init__(self, path, ids: Pseudonymiser) -> None:
        self.path = path
        self.ids = ids
        self._lock = threading.Lock()
        self._guilds: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        guilds = raw.get("guilds") if isinstance(raw, dict) else None
        if isinstance(guilds, dict):
            self._guilds = {
                str(k): dict(v) for k, v in guilds.items() if isinstance(v, dict)
            }

    def enabled(self, guild_id: object) -> bool:
        if guild_id is None:
            return False
        with self._lock:
            return bool(self._guilds.get(self.ids.guild(guild_id), {}).get("enabled"))

    def any_enabled(self) -> bool:
        with self._lock:
            return any(v.get("enabled") for v in self._guilds.values())

    def set(self, guild_id: object, enabled: bool) -> None:
        key = self.ids.guild(guild_id)
        with self._lock:
            if enabled:
                self._guilds[key] = {"enabled": True, "since": utcnow_iso()}
            else:
                self._guilds.pop(key, None)
            payload = {"version": STATE_VERSION, "guilds": self._guilds}
            atomic_write_text(self.path, json.dumps(payload, indent=2, sort_keys=True) + "\n")


class _Ctx:
    """Per-message scratch shared between the brain's hooks and the shim."""

    def __init__(self) -> None:
        self.history: tuple[ConversationTurn, ...] = ()
        self.current: str = ""


class UnhingedMode:
    def __init__(
        self,
        settings: Settings,
        log: Any,
        brain: Any,
        *,
        loader: Callable[..., Any] | None = None,
        captioner: Any = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings
        self.log = log or NullLog()
        self.brain = brain
        self.state = UnhingedState(settings.unhinged_path, brain.ids)
        self._loader = loader
        self._captioner = captioner
        self._clock = clock
        self._gen: Any = None
        self._gen_lock = threading.Lock()
        self._load_failed_at: float | None = None
        self._chains: OrderedDict[str, tuple[float, str, str, str | None, tuple[ConversationTurn, ...]]] = (
            OrderedDict()
        )
        self._chain_lock = threading.Lock()

    # --- policy ----------------------------------------------------------

    @property
    def captioner_enabled(self) -> bool:
        """Should the adapter bother fetching image attachments at all?"""
        return self._captioner is not None or bool(getattr(self.settings, "captioner_enabled", False))

    def _get_captioner(self) -> Any:
        if self._captioner is None and getattr(self.settings, "captioner_enabled", False):
            self._captioner = Captioner(
                self.settings.captioner_model,
                threads=self.settings.captioner_threads,
                timeout=self.settings.captioner_timeout_seconds,
                log=self.log,
            )
        return self._captioner

    @property
    def configured(self) -> bool:
        return bool(str(getattr(self.settings, "unhinged_model_dir", "") or "").strip())

    def enabled(self, guild_id: object) -> bool:
        return self.state.enabled(guild_id)

    def active(self, guild_id: object, channel: Any) -> bool:
        """Would the unhinged model answer here, right now?"""
        return self.enabled(guild_id) and channel_is_nsfw(channel)

    # --- the model -------------------------------------------------------

    def _load(self) -> Any:
        """Load once, lazily. Raises `UnhingedUnavailable`."""
        from .unhinged_backend import UnhingedUnavailable

        with self._gen_lock:
            if self._gen is not None:
                return self._gen
            if not self.configured:
                raise UnhingedUnavailable("BABBLE_UNHINGED_MODEL_DIR is not set")
            loader = self._loader
            if loader is None:
                from .unhinged_backend import load_unhinged_generator as loader
            try:
                self._gen = loader(self.settings.unhinged_model_dir, self.log)
            except UnhingedUnavailable:
                raise
            except Exception as exc:  # a broken runtime is "unavailable", not a crash
                raise UnhingedUnavailable(f"{type(exc).__name__}: {exc}") from exc
            return self._gen

    def preload(self) -> dict:
        """Load the model (and warm the captioner) ahead of the first reply.

        Blocking: call off the event loop. Only does anything when some guild
        already has the mode on, so a deployment that never uses it pays no
        RAM. Both stay resident afterwards; nothing here unloads them.
        """
        started = self._clock()
        if not (self.configured and self.state.any_enabled()):
            return {"generator": False, "captioner": False}
        gen = self._generator_or_none() is not None
        captioner = self._warm_captioner()
        result = {"generator": gen, "captioner": captioner}
        self.log.event("unhinged.preloaded", seconds=round(self._clock() - started, 2), **result)
        return result

    def _warm_captioner(self) -> bool:
        cap = self._get_captioner()
        if cap is None:
            return False
        try:
            return bool(cap._warm())
        except Exception as exc:  # warming is best-effort; captions retry later
            self.log.event("bot.error", where="captioner_warm", error=f"{type(exc).__name__}: {exc}")
            return False

    def _generator_or_none(self) -> Any:
        """The loaded generator, or None (with a short retry back-off)."""
        if self._gen is None and self._load_failed_at is not None:
            if self._clock() - self._load_failed_at < LOAD_RETRY_SECONDS:
                return None
        try:
            gen = self._load()
        except Exception as exc:
            self._load_failed_at = self._clock()
            self.log.event("bot.error", where="unhinged_load", error=f"{type(exc).__name__}: {exc}")
            return None
        self._load_failed_at = None
        return gen

    # --- toggling --------------------------------------------------------

    def enable(self, guild_id: object, channel: Any, user_id: object, permissions: Any) -> ToggleResult:
        """`/unhinged on`. Blocking (may load the model): call off the event loop."""
        if not may_toggle(permissions):
            return ToggleResult(False, REFUSAL_PERMISSION)
        if guild_id is None:
            return ToggleResult(False, "unhinged mode only works in servers.")
        try:
            self._load()
        except Exception as exc:
            self._load_failed_at = self._clock()
            self.log.event(
                "bot.error", where="unhinged_enable", reason="unavailable",
                error=f"{type(exc).__name__}: {exc}",
            )
            return ToggleResult(False, UNAVAILABLE)
        self._load_failed_at = None
        self.state.set(guild_id, True)
        if self._captioner is None and getattr(self.settings, "captioner_enabled", False):
            # Warm the captioner in the background so the first image isn't
            # the one that pays for loading it.
            threading.Thread(target=self._warm_captioner, name="captioner-warm", daemon=True).start()
        nsfw = channel_is_nsfw(channel)
        self.log.event(
            "unhinged.on",
            guild=self.log.guild(guild_id),
            channel=self.log.channel(getattr(channel, "id", 0)),
            user=self.log.user(user_id),
            nsfw=nsfw,
        )
        message = "unhinged mode is on for this server."
        if not nsfw:
            message += " " + NSFW_ONLY_NOTE
        return ToggleResult(True, message, announce=WARNING)

    def disable(self, guild_id: object, channel: Any, user_id: object, permissions: Any) -> ToggleResult:
        if not may_toggle(permissions):
            return ToggleResult(False, REFUSAL_PERMISSION)
        if guild_id is None:
            return ToggleResult(False, "unhinged mode only works in servers.")
        was_on = self.state.enabled(guild_id)
        self.state.set(guild_id, False)
        self.log.event(
            "unhinged.off",
            guild=self.log.guild(guild_id),
            channel=self.log.channel(getattr(channel, "id", 0)),
            user=self.log.user(user_id),
            was_on=was_on,
        )
        return ToggleResult(True, "unhinged mode is off." if was_on else "unhinged mode was already off.")

    def status(self, guild_id: object, channel: Any) -> str:
        if guild_id is None:
            return "unhinged mode only works in servers."
        if not self.enabled(guild_id):
            avail = "" if self.configured else " (not available on this deployment)"
            return f"unhinged mode is off{avail}."
        if channel_is_nsfw(channel):
            return "unhinged mode is on, and active in this channel."
        return (
            "unhinged mode is on for this server, but this channel isn't age-restricted, "
            "so booper is normal here. it only takes effect in age-restricted channels."
        )

    # --- replying --------------------------------------------------------

    def handler_for(
        self, channel: Any, guild_id: object, images: Any = None
    ) -> Callable[[IncomingMessage], list]:
        """A `handle_message` replacement bound to this channel's *live* flag.

        The flag is read when the handler runs (after the bot lock is won), not
        when the message arrived, so a channel that lost its age restriction in
        the meantime is answered by the normal model.

        `images` is the message's image attachments: a sequence of raw bytes,
        or a zero-argument callable returning one (called from the worker
        thread, and only if the unhinged model is actually about to answer, so
        nothing is downloaded for a first-contact consent notice or a normal
        reply). It is used for captioning only and never retained.
        """

        def handle(msg: IncomingMessage) -> list:
            return self.handle_message(
                msg,
                nsfw=lambda: channel_is_nsfw(channel),
                still_enabled=lambda: self.enabled(guild_id),
                images=images,
            )

        handle.__name__ = "handle_message"
        return handle

    def handle_message(
        self,
        msg: IncomingMessage,
        *,
        nsfw: Callable[[], bool],
        still_enabled: Callable[[], bool] | None = None,
        images: Any = None,
    ) -> list:
        if still_enabled is not None and not still_enabled():
            return self.brain.handle_message(msg)
        # Whatever happens next, Claude is off for this guild: oracle=None.
        view = copy.copy(self.brain)
        view.bot_user_id = self.brain.bot_user_id
        view.oracle = None
        gen = None
        if nsfw():
            gen = self._generator_or_none()
        if gen is None:
            return view.handle_message(msg)

        ctx = _Ctx()
        brain_cls = type(self.brain)

        def history(m: IncomingMessage, *, allowed: bool) -> tuple[ConversationTurn, ...]:
            if not allowed:
                ctx.history = ()
                return ()
            chain = self._chain_for(m)
            if chain is None:
                chain = brain_cls._conversation_history(view, m, allowed=allowed)
            ctx.history = tuple(chain)
            return ctx.history

        def generation_prompt(_history: Any, current_user: str) -> str:
            ctx.current = current_user
            return current_user

        view._conversation_history = history
        view._generation_prompt = generation_prompt
        view.generator = lambda prompt: self._generate(gen, ctx, msg, prompt, images)

        replies = view.handle_message(msg)
        out: list = []
        for reply in replies:
            if reply.kind != "generation":
                out.append(reply)
                continue
            base = {f.name: getattr(reply, f.name) for f in fields(Reply)}
            base.update(exchange=None, continues=False, jackpot=None)
            chain = (*ctx.history, ConversationTurn(ctx.current, reply.content))
            out.append(
                UnhingedReply(
                    **base,
                    author_id=str(msg.author_id),
                    channel_id=str(msg.channel_id),
                    guild_id=str(msg.guild_id) if msg.guild_id is not None else None,
                    chain=self._bound(chain),
                )
            )
        return out

    def _caption_turn(self, ctx: _Ctx, msg: IncomingMessage, prompt: str, images: Any) -> None:
        """Fold `[image: ...]` tags into the current turn. Never raises.

        Runs once per message (not per blocklist retry). If at least one image
        was captioned, the attachment URLs are dropped from the turn so an
        image-only message is just its tag(s); anything skipped changes nothing.
        """
        ctx.current = ctx.current or prompt
        if images is None:
            return
        started = time.perf_counter()
        captions: list[str] = []
        try:
            captioner = self._get_captioner()
            if captioner is not None:
                data = images() if callable(images) else images
                captions = list(captioner.caption_images(list(data or ())))
        except Exception as exc:  # a captioning problem must never cost the reply
            self.log.event("bot.error", where="unhinged_caption", error=type(exc).__name__)
            captions = []
        if not captions:
            return
        text = ctx.current
        for url in msg.attachment_urls:
            text = text.replace(str(url), " ")
        ctx.current = with_image_tags(" ".join(text.split()), captions)
        self.log.event(
            "unhinged.caption",
            guild=self.log.guild(msg.guild_id),
            channel=self.log.channel(msg.channel_id),
            ms=round((time.perf_counter() - started) * 1000, 1),
            count=len(captions),
        )

    def _generate(
        self, gen: Any, ctx: _Ctx, msg: IncomingMessage, prompt: str, images: Any = None
    ) -> Generation:
        self._caption_turn(ctx, msg, prompt, images)
        turns = self._render(ctx.history, ctx.current or prompt)
        started = time.perf_counter()
        blocklist = self.brain.blocklist
        text = ""
        for attempt in (1, 2):
            text = str(gen.reply(turns) or "")
            if not blocklist.matches(text):
                break
            self.log.event(
                "unhinged.blocked",
                guild=self.log.guild(msg.guild_id),
                channel=self.log.channel(msg.channel_id),
                attempt=attempt,
                regenerated=attempt == 1,
            )
            text = NEUTRAL_FALLBACK
        ms = (time.perf_counter() - started) * 1000
        self.log.event(
            "unhinged.reply",
            guild=self.log.guild(msg.guild_id),
            channel=self.log.channel(msg.channel_id),
            ms=round(ms, 1),
            chars=len(text),
            turns=len(turns),
        )
        return Generation(text=text, ms=ms)

    def _render(
        self, history: tuple[ConversationTurn, ...], current: str
    ) -> list[tuple[str, str]]:
        flat: list[tuple[str, str]] = []
        for turn in history:
            flat.append(("user", turn.user))
            flat.append(("assistant", turn.assistant))
        flat.append(("user", current))
        limit = max(1, int(getattr(self.settings, "unhinged_history_turns", 8)))
        flat = flat[-limit:]
        while len(flat) > 1 and flat[0][0] != "user":
            flat.pop(0)
        return flat

    def _bound(self, chain: tuple[ConversationTurn, ...]) -> tuple[ConversationTurn, ...]:
        limit = max(1, int(getattr(self.settings, "unhinged_history_turns", 8)))
        return tuple(chain[-limit:])

    # --- in-memory conversation chains ----------------------------------

    def remember(self, bot_message_id: object, reply: UnhingedReply) -> None:
        """File the chain under the id of the message just posted. Memory only."""
        now = self._clock()
        with self._chain_lock:
            self._chains[str(bot_message_id)] = (
                now, reply.author_id, reply.channel_id, reply.guild_id, reply.chain,
            )
            self._chains.move_to_end(str(bot_message_id))
            while len(self._chains) > CHAIN_MAX_ENTRIES:
                self._chains.popitem(last=False)

    def _chain_for(self, msg: IncomingMessage) -> tuple[ConversationTurn, ...] | None:
        """The chain this message replies to: same author, channel and guild."""
        if not msg.reply_to_is_bot or not msg.reply_to_message_id:
            return None
        guild = str(msg.guild_id) if msg.guild_id is not None else None
        with self._chain_lock:
            entry = self._chains.get(str(msg.reply_to_message_id))
            if entry is None:
                return None
            stamp, author, channel, entry_guild, chain = entry
            if self._clock() - stamp > CHAIN_TTL_SECONDS:
                self._chains.pop(str(msg.reply_to_message_id), None)
                return None
        if author != str(msg.author_id) or channel != str(msg.channel_id) or entry_guild != guild:
            return None
        return chain
