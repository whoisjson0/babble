"""`/unhinged`: permission, NSFW gating, jackpot kill-switch, routing, safety.

Everything runs against a fake generator and plain stand-ins for discord
objects; the real runtime (`babble/unhinged_backend.py`) is never loaded.
"""

from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace

import pytest

from babble.blocklist import Blocklist, normalise
from babble.bot import BabbleClient
from babble.core import Babble, IncomingMessage
from babble.slots import SlotMachine
from babble.unhinged_backend import UnhingedUnavailable
from babble.unhinged_mode import (
    NEUTRAL_FALLBACK,
    UNAVAILABLE,
    WARNING,
    UnhingedMode,
    UnhingedReply,
    channel_is_nsfw,
)

from conftest import FakeDiscord
from test_slots import SECRET, FakeOracle

ALICE = "alice-1"
GUILD = "guild-1"


class FakeUnhinged:
    def __init__(self, *replies: str) -> None:
        self.replies = list(replies) or ["you absolute walnut"]
        self.calls: list[list[tuple[str, str]]] = []

    def reply(self, history):
        self.calls.append(list(history))
        i = min(len(self.calls) - 1, len(self.replies) - 1)
        return self.replies[i]


class Chan:
    def __init__(self, nsfw: bool, id_: int = 7) -> None:
        self.nsfw = nsfw
        self.id = id_
        self.sent: list[str] = []

    def is_nsfw(self) -> bool:
        return self.nsfw

    async def send(self, text):
        self.sent.append(text)


class Thread:
    def __init__(self, parent: Chan | None, id_: int = 8) -> None:
        self.parent = parent
        self.parent_id = 99 if parent is None else parent.id  # 99: an uncached parent
        self.id = id_

    def is_nsfw(self) -> bool:  # always True: the parent must decide, not this
        return True


ADMIN = SimpleNamespace(manage_guild=True)
PLEB = SimpleNamespace(manage_guild=False)


def loader_for(gen):
    return lambda model_dir, log=None: gen


@pytest.fixture
def unhinged_gen():
    return FakeUnhinged()


@pytest.fixture
def mode(settings, brain, log, unhinged_gen):
    settings.unhinged_model_dir = "/models/unhinged"
    return UnhingedMode(settings, log, brain, loader=loader_for(unhinged_gen))


def say(mode, text="yo", *, chan, user=ALICE, mid="m1", reply_to=None, guild=GUILD):
    msg = IncomingMessage(
        message_id=mid,
        author_id=user,
        content=text,
        channel_id=str(chan.id),
        guild_id=guild,
        mentions_bot=reply_to is None,
        reply_to_message_id=reply_to,
        reply_to_is_bot=reply_to is not None,
    )
    return mode.handler_for(chan, guild)(msg)


def onboard(brain, user=ALICE):
    FakeDiscord(brain).onboard(user)


# --- permission and the slash command -------------------------------------


def test_only_manage_server_may_toggle(mode):
    chan = Chan(True)
    assert not mode.enable(GUILD, chan, "u", PLEB).ok
    assert not mode.enabled(GUILD)
    assert mode.enable(GUILD, chan, "u", ADMIN).ok
    assert not mode.disable(GUILD, chan, "u", PLEB).ok
    assert mode.enabled(GUILD)
    assert mode.disable(GUILD, chan, "u", ADMIN).ok
    assert not mode.enabled(GUILD)


class FakeInteraction:
    def __init__(self, channel, *, manage: bool) -> None:
        self.guild_id = 1
        self.channel = channel
        self.permissions = SimpleNamespace(manage_guild=manage)
        self.user = SimpleNamespace(id=5)
        self.sent: list[tuple[str, bool]] = []
        self.deferred = False
        outer = self

        class Response:
            async def send_message(self, text, ephemeral=False):
                outer.sent.append((text, ephemeral))

            async def defer(self, ephemeral=False, thinking=False):
                outer.deferred = True

        class Followup:
            async def send(self, text, ephemeral=False):
                outer.sent.append((text, ephemeral))

        self.response = Response()
        self.followup = Followup()


@pytest.fixture
def client(settings, log, brain, unhinged_gen):
    settings.unhinged_model_dir = "/models/unhinged"
    c = BabbleClient(settings, log, brain=brain)
    c.unhinged._loader = loader_for(unhinged_gen)
    return c


def test_command_is_registered_on_the_tree(client):
    assert any(c.name == "unhinged" for c in client.tree.get_commands())


def test_non_admin_gets_an_ephemeral_refusal(client):
    chan = Chan(True)
    inter = FakeInteraction(chan, manage=False)
    asyncio.run(client._unhinged(inter, "on"))
    ((text, ephemeral),) = inter.sent
    assert ephemeral and "manage server" in text
    assert not client.unhinged.enabled(1)
    assert chan.sent == []


def test_enabling_posts_a_visible_warning(client, read_log):
    chan = Chan(True)
    inter = FakeInteraction(chan, manage=True)
    asyncio.run(client._unhinged(inter, "on"))
    assert chan.sent == [WARNING]  # posted in the channel, not as an ephemeral
    assert all(ephemeral for _, ephemeral in inter.sent)
    assert client.unhinged.enabled(1)
    (event,) = read_log("unhinged.on")
    assert event["nsfw"] is True


def test_enabling_from_a_non_nsfw_channel_says_it_only_applies_to_nsfw(client):
    inter = FakeInteraction(Chan(False), manage=True)
    asyncio.run(client._unhinged(inter, "on"))
    assert client.unhinged.enabled(1)
    assert "only takes effect in age-restricted" in inter.sent[0][0]


def test_unavailable_deployment_does_not_enable_or_warn(settings, log, brain):
    client = BabbleClient(settings, log, brain=brain)  # model dir unset
    chan = Chan(True)
    inter = FakeInteraction(chan, manage=True)
    asyncio.run(client._unhinged(inter, "on"))
    assert inter.sent == [(UNAVAILABLE, True)]
    assert chan.sent == []
    assert not client.unhinged.enabled(1)


def test_off_and_status(client, read_log):
    asyncio.run(client._unhinged(FakeInteraction(Chan(True), manage=True), "on"))
    status = FakeInteraction(Chan(False), manage=False)
    asyncio.run(client._unhinged(status, "status"))
    assert "isn't age-restricted" in status.sent[0][0]
    asyncio.run(client._unhinged(FakeInteraction(Chan(True), manage=True), "off"))
    assert not client.unhinged.enabled(1)
    assert len(read_log("unhinged.off")) == 1


# --- unavailable model ----------------------------------------------------


def test_unset_model_dir_refuses_to_enable(settings, brain, log):
    mode = UnhingedMode(settings, log, brain)  # default dir is empty
    result = mode.enable(GUILD, Chan(True), "u", ADMIN)
    assert not result.ok and result.message == UNAVAILABLE and result.announce is None
    assert not mode.enabled(GUILD)


def test_runtime_unavailable_refuses_to_enable(settings, brain, log):
    settings.unhinged_model_dir = "/nope"

    def loader(model_dir, log=None):
        raise UnhingedUnavailable("no engine")

    mode = UnhingedMode(settings, log, brain, loader=loader)
    assert mode.enable(GUILD, Chan(True), "u", ADMIN).message == UNAVAILABLE
    assert not mode.enabled(GUILD)


def test_model_loads_lazily_and_once(settings, brain, log, unhinged_gen):
    settings.unhinged_model_dir = "/models/unhinged"
    loads = []

    def loader(model_dir, log=None):
        loads.append(model_dir)
        return unhinged_gen

    mode = UnhingedMode(settings, log, brain, loader=loader)
    assert loads == []
    mode.enable(GUILD, Chan(True), "u", ADMIN)
    onboard(brain)
    say(mode, chan=Chan(True))
    say(mode, chan=Chan(True), mid="m2")
    assert loads == ["/models/unhinged"]


def test_load_failure_at_reply_time_falls_back_to_the_normal_model(settings, brain, log, generator, unhinged_gen):
    settings.unhinged_model_dir = "/m"
    mode = UnhingedMode(settings, log, brain, loader=loader_for(unhinged_gen))
    mode.enable(GUILD, Chan(True), "u", ADMIN)
    onboard(brain)

    def broken(model_dir, log=None):
        raise UnhingedUnavailable("gone")

    mode._gen = None
    mode._loader = broken
    (reply,) = say(mode, chan=Chan(True))
    assert reply.content == generator.text


# --- NSFW gating ----------------------------------------------------------


def test_nsfw_channel_uses_unhinged_and_plain_channel_uses_normal(mode, brain, generator, unhinged_gen):
    mode.enable(GUILD, Chan(False), "u", ADMIN)
    onboard(brain)
    (r1,) = say(mode, chan=Chan(True))
    assert r1.content == "you absolute walnut"
    (r2,) = say(mode, chan=Chan(False), mid="m2")
    assert r2.content == generator.text
    assert len(unhinged_gen.calls) == 1


def test_a_guild_that_never_enabled_is_never_active(mode):
    assert not mode.enabled(GUILD)
    assert not mode.active(GUILD, Chan(True))


def test_removing_the_nsfw_flag_stops_it_immediately(mode, brain, generator):
    mode.enable(GUILD, Chan(True), "u", ADMIN)
    onboard(brain)
    chan = Chan(True)
    assert say(mode, chan=chan)[0].content == "you absolute walnut"
    chan.nsfw = False
    assert say(mode, chan=chan, mid="m2")[0].content == generator.text


def test_flag_is_read_at_reply_time_not_arrival_time(mode, brain, generator):
    mode.enable(GUILD, Chan(True), "u", ADMIN)
    onboard(brain)
    chan = Chan(True)
    msg = IncomingMessage(
        message_id="m1", author_id=ALICE, content="hi", channel_id="7", guild_id=GUILD, mentions_bot=True
    )
    handler = mode.handler_for(chan, GUILD)  # built while age-restricted...
    chan.nsfw = False  # ...flag removed while waiting for the bot lock
    assert handler(msg)[0].content == generator.text


def test_disabling_between_arrival_and_reply_is_honoured(mode, brain, generator):
    mode.enable(GUILD, Chan(True), "u", ADMIN)
    onboard(brain)
    chan = Chan(True)
    msg = IncomingMessage(
        message_id="m1", author_id=ALICE, content="hi", channel_id="7", guild_id=GUILD, mentions_bot=True
    )
    handler = mode.handler_for(chan, GUILD)
    mode.disable(GUILD, chan, "u", ADMIN)
    assert handler(msg)[0].content == generator.text


def test_threads_inherit_from_their_parent(mode, brain, generator):
    mode.enable(GUILD, Chan(True), "u", ADMIN)
    onboard(brain)
    assert say(mode, chan=Thread(Chan(True)))[0].content == "you absolute walnut"
    assert say(mode, chan=Thread(Chan(False)), mid="m2")[0].content == generator.text
    assert say(mode, chan=Thread(None), mid="m3")[0].content == generator.text  # fails closed


def test_channel_is_nsfw_fails_closed():
    assert not channel_is_nsfw(None)
    assert not channel_is_nsfw(SimpleNamespace(id=1))  # DM-like: no is_nsfw
    assert channel_is_nsfw(Chan(True))
    assert not channel_is_nsfw(Chan(False))


# --- jackpot disabled -----------------------------------------------------


@pytest.fixture
def jackpot_brain(settings, generator, log):
    settings.slots_enabled = True
    machine = SlotMachine(settings.slots_path, pity=1, daily_cap=1000, cooldown_minutes=0, secret=SECRET)
    oracle = FakeOracle()
    brain = Babble(
        settings, generator=generator, log=log, bot_user_id="bot-9999", slots=machine, oracle=oracle
    )
    return brain, oracle, machine


def _plain_ping(brain, mid):
    return brain.handle_message(
        IncomingMessage(message_id=mid, author_id=ALICE, content="hi", channel_id="7", mentions_bot=True)
    )


@pytest.mark.parametrize("nsfw", [True, False])
def test_jackpot_is_off_for_the_whole_guild_while_on(settings, jackpot_brain, log, unhinged_gen, nsfw):
    brain, oracle, machine = jackpot_brain
    settings.unhinged_model_dir = "/m"
    mode = UnhingedMode(settings, log, brain, loader=loader_for(unhinged_gen))
    onboard(brain)
    # control: without the mode, pity=1 makes every reply a jackpot
    assert _plain_ping(brain, "c")[0].jackpot is not None
    state_before = machine.path.read_text()

    mode.enable(GUILD, Chan(True), "u", ADMIN)
    for i in range(3):
        for reply in say(mode, "hello there", chan=Chan(nsfw), mid=f"m{i}"):
            assert reply.jackpot is None
    assert oracle.requests == []
    assert machine.path.read_text() == state_before  # not even a roll

    mode.disable(GUILD, Chan(True), "u", ADMIN)
    assert _plain_ping(brain, "after")[0].jackpot is not None
    assert say(mode, "again", chan=Chan(nsfw), mid="m9")[0].jackpot is not None


def test_the_real_brain_is_not_mutated_by_the_view(settings, jackpot_brain, log, unhinged_gen):
    brain, oracle, _ = jackpot_brain
    settings.unhinged_model_dir = "/m"
    mode = UnhingedMode(settings, log, brain, loader=loader_for(unhinged_gen))
    mode.enable(GUILD, Chan(True), "u", ADMIN)
    onboard(brain)
    say(mode, chan=Chan(True))
    assert brain.oracle is oracle and callable(brain.generator)


# --- routing and history --------------------------------------------------


def test_history_is_rendered_as_role_turns(mode, brain, unhinged_gen):
    mode.enable(GUILD, Chan(True), "u", ADMIN)
    onboard(brain)
    chan = Chan(True)
    (r1,) = say(mode, "first", chan=chan, mid="m1")
    assert isinstance(r1, UnhingedReply)
    mode.remember("b1", r1)
    (r2,) = say(mode, "second", chan=chan, mid="m2", reply_to="b1")
    mode.remember("b2", r2)
    say(mode, "third", chan=chan, mid="m3", reply_to="b2")

    assert unhinged_gen.calls[0] == [("user", "first")]
    assert unhinged_gen.calls[1] == [
        ("user", "first"),
        ("assistant", "you absolute walnut"),
        ("user", "second"),
    ]
    assert unhinged_gen.calls[2][-1] == ("user", "third")
    assert len(unhinged_gen.calls[2]) == 5


def test_history_is_capped_and_starts_on_a_user_turn(settings, mode, brain, unhinged_gen):
    settings.unhinged_history_turns = 4
    mode.enable(GUILD, Chan(True), "u", ADMIN)
    onboard(brain)
    chan = Chan(True)
    prev = None
    for i in range(6):
        (r,) = say(mode, f"t{i}", chan=chan, mid=f"m{i}", reply_to=prev)
        prev = f"b{i}"
        mode.remember(prev, r)
    last = unhinged_gen.calls[-1]
    assert len(last) <= 4 and last[0][0] == "user" and last[-1] == ("user", "t5")


def test_chains_do_not_cross_people_or_channels(mode, brain, unhinged_gen):
    mode.enable(GUILD, Chan(True), "u", ADMIN)
    onboard(brain)
    onboard(brain, "bob-2")
    (r1,) = say(mode, "mine", chan=Chan(True, 7), mid="m1")
    mode.remember("b1", r1)
    say(mode, "not mine", chan=Chan(True, 7), user="bob-2", mid="m2", reply_to="b1")
    say(mode, "other room", chan=Chan(True, 9), mid="m3", reply_to="b1")
    assert unhinged_gen.calls[1] == [("user", "not mine")]
    assert unhinged_gen.calls[2] == [("user", "other room")]


def test_no_history_once_consent_is_withdrawn(mode, brain, unhinged_gen):
    mode.enable(GUILD, Chan(True), "u", ADMIN)
    onboard(brain)
    chan = Chan(True)
    (r1,) = say(mode, "one", chan=chan, mid="m1")
    mode.remember("b1", r1)
    brain.consent.withdraw(ALICE)
    say(mode, "two", chan=chan, mid="m2", reply_to="b1")
    assert unhinged_gen.calls[-1] == [("user", "two")]


def test_generation_runs_off_the_event_loop(client, brain, unhinged_gen):
    seen = []
    original = unhinged_gen.reply
    unhinged_gen.reply = lambda history: seen.append(threading.current_thread()) or original(history)
    client.unhinged.enable("g", Chan(True), "u", ADMIN)
    onboard(brain)
    msg = IncomingMessage(
        message_id="m", author_id=ALICE, content="hi", channel_id="7", guild_id="g", mentions_bot=True
    )

    async def go():
        out = await client._think(client.unhinged.handler_for(Chan(True), "g"), msg)
        return threading.current_thread(), out

    main, out = asyncio.run(go())
    assert out[0].content == "you absolute walnut"
    assert seen and seen[0] is not main


# --- blocklist ------------------------------------------------------------


def _block(brain, *terms):
    brain.blocklist = Blocklist(frozenset(normalise(t) for t in terms))


def test_blocked_reply_is_regenerated_once(settings, brain, log, read_log):
    settings.unhinged_model_dir = "/m"
    gen = FakeUnhinged("you total zorgblat", "you total walnut")
    mode = UnhingedMode(settings, log, brain, loader=loader_for(gen))
    _block(brain, "zorgblat")
    mode.enable(GUILD, Chan(True), "u", ADMIN)
    onboard(brain)
    (r,) = say(mode, chan=Chan(True))
    assert r.content == "you total walnut"
    assert len(gen.calls) == 2
    (event,) = read_log("unhinged.blocked")
    assert "zorgblat" not in json.dumps(event)


def test_twice_blocked_falls_back_to_a_neutral_line(settings, brain, log, read_log):
    settings.unhinged_model_dir = "/m"
    gen = FakeUnhinged("zorgblat one", "zorgblat two")
    mode = UnhingedMode(settings, log, brain, loader=loader_for(gen))
    _block(brain, "zorgblat")
    mode.enable(GUILD, Chan(True), "u", ADMIN)
    onboard(brain)
    (r,) = say(mode, chan=Chan(True))
    assert r.content == NEUTRAL_FALLBACK
    assert len(gen.calls) == 2
    assert len(read_log("unhinged.blocked")) == 2


def test_reply_event_carries_no_text(mode, brain, read_log):
    mode.enable(GUILD, Chan(True), "u", ADMIN)
    onboard(brain)
    say(mode, "secret sauce", chan=Chan(True))
    (event,) = read_log("unhinged.reply")
    assert event["chars"] == len("you absolute walnut") and "ms" in event
    blob = json.dumps(event)
    assert "walnut" not in blob and "secret" not in blob


# --- no capture of unhinged replies --------------------------------------


def test_unhinged_replies_are_never_retained_for_grading_or_training(mode, brain):
    mode.enable(GUILD, Chan(True), "u", ADMIN)
    onboard(brain)
    (r,) = say(mode, "talk to me", chan=Chan(True))
    assert r.exchange is None and r.continues is False and r.jackpot is None
    brain.remember("b1", r)
    assert brain.exchanges.get("b1") is None
    assert all("walnut" not in row.text for row in brain.corpus.all())

    # a thumbs-up, and a marked correction, on it file nothing
    assert FakeDiscord(brain).react(ALICE, "b1") == []
    say(mode, ">> a better answer", chan=Chan(True), mid="m2", reply_to="b1")
    assert brain.store.all() == []


def test_the_users_own_message_is_captured_exactly_as_before(mode, brain):
    mode.enable(GUILD, Chan(True), "u", ADMIN)
    onboard(brain)
    say(mode, "a very distinctive utterance", chan=Chan(True))
    assert [row.text for row in brain.corpus.all()] == ["a very distinctive utterance"]
    # someone who never opted in is still not captured
    say(mode, "stranger words", chan=Chan(True), user="carol-3", mid="m9")
    assert brain.corpus.totals().rows == 1


# --- persistence ----------------------------------------------------------


def test_state_survives_a_restart(settings, brain, log, unhinged_gen):
    settings.unhinged_model_dir = "/m"
    a = UnhingedMode(settings, log, brain, loader=loader_for(unhinged_gen))
    a.enable(GUILD, Chan(True), "u", ADMIN)
    raw = json.loads(settings.unhinged_path.read_text())
    assert raw["version"] == 1 and GUILD not in json.dumps(raw)  # keyed by pseudonym
    b = UnhingedMode(settings, log, brain, loader=loader_for(unhinged_gen))
    assert b.enabled(GUILD) and not b.enabled("guild-2")
    b.disable(GUILD, Chan(True), "u", ADMIN)
    assert not UnhingedMode(settings, log, brain).enabled(GUILD)
    assert not list(settings.unhinged_path.parent.glob("*.tmp"))


def test_a_corrupt_state_file_means_off(settings, brain, log):
    settings.unhinged_path.write_text("{not json")
    assert not UnhingedMode(settings, log, brain).enabled(GUILD)


def test_preload_does_nothing_when_no_guild_has_it_on(settings, brain, log, unhinged_gen):
    settings.unhinged_model_dir = "/models/unhinged"
    loads = []
    mode = UnhingedMode(settings, log, brain, loader=lambda d, log=None: loads.append(d) or unhinged_gen)
    assert mode.preload() == {"generator": False, "captioner": False}
    assert loads == []


def test_preload_loads_the_model_after_a_restart_when_a_guild_has_it_on(settings, brain, log, unhinged_gen, read_log):
    settings.unhinged_model_dir = "/models/unhinged"
    first = UnhingedMode(settings, log, brain, loader=loader_for(unhinged_gen))
    assert first.enable(GUILD, Chan(True), "u", ADMIN).ok
    loads = []
    restarted = UnhingedMode(settings, log, brain, loader=lambda d, log=None: loads.append(d) or unhinged_gen)
    assert restarted.preload()["generator"] is True
    assert loads == ["/models/unhinged"]
    onboard(brain)
    say(restarted, chan=Chan(True))
    assert loads == ["/models/unhinged"]  # resident: the reply reused it
    assert any(e.get("event") == "unhinged.preloaded" for e in read_log())


def test_preload_warms_the_captioner_when_enabled(settings, brain, log, unhinged_gen):
    settings.unhinged_model_dir = "/models/unhinged"
    mode = UnhingedMode(settings, log, brain, loader=loader_for(unhinged_gen))
    mode.state.set(GUILD, True)
    warmed = []
    mode._captioner = SimpleNamespace(_warm=lambda: warmed.append(1) or True)
    assert mode.preload() == {"generator": True, "captioner": True}
    assert warmed == [1]
