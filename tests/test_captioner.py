"""Image captioner: guards, formatting, timeout, and the unhinged wiring.

Everything uses a fake captioner/backend; no model, torch or network is loaded.
Tests that need real image decoding use Pillow and skip if it is absent.
"""

from __future__ import annotations

import io
import threading
import time
from types import SimpleNamespace

import pytest

from babble.captioner import (
    MAX_IMAGE_BYTES,
    MAX_IMAGES,
    Captioner,
    clean_caption,
    select_attachments,
    with_image_tags,
)
from babble.config import Settings
from babble.core import IncomingMessage
from babble.unhinged_mode import UnhingedMode

from conftest import FakeDiscord
from test_unhinged_mode import ADMIN, GUILD, ALICE, Chan, FakeUnhinged, loader_for, onboard

URL = "https://cdn.example/a.png"


class FakeCaptioner:
    def __init__(self, *captions: str, boom: bool = False) -> None:
        self.captions = list(captions) or ["a burnt grilled cheese sandwich on a plate"]
        self.boom = boom
        self.seen: list[list[bytes]] = []

    def caption_images(self, images):
        self.seen.append(list(images))
        if self.boom:
            raise RuntimeError("model exploded")
        return [self.captions[min(i, len(self.captions) - 1)] for i, _ in enumerate(list(images)[:2])]


def att(ctype="image/png", size=1000, filename="a.png"):
    return SimpleNamespace(content_type=ctype, size=size, filename=filename)


# --- formatting -------------------------------------------------------------


def test_clean_caption_is_short_lowercase_without_period_or_brackets():
    assert clean_caption("A Burnt Grilled Cheese on a plate.\n") == "a burnt grilled cheese on a plate"
    assert clean_caption("[image: sneaky]") == "image: sneaky"
    assert len(clean_caption("word " * 40).split()) == 15
    assert clean_caption("  . ") == ""


def test_tags_one_per_image_and_image_only_is_just_tags():
    assert with_image_tags("look at this", ["a cat"]) == "look at this [image: a cat]"
    assert with_image_tags("", ["a cat", "a dog"]) == "[image: a cat] [image: a dog]"


# --- attachment guards ------------------------------------------------------


def test_select_attachments_type_size_and_count():
    ok = att()
    picked = select_attachments(
        [att("video/mp4"), att("image/svg+xml"), att(size=MAX_IMAGE_BYTES + 1), ok, att("image/jpeg"), att("image/webp")]
    )
    assert picked[0] is ok and len(picked) == MAX_IMAGES == 2
    assert select_attachments([att(ctype=None, filename="x.JPG")]) != []  # extension fallback
    assert select_attachments([att(ctype=None, filename="x.exe")]) == []
    assert select_attachments([att("image/gif", size=MAX_IMAGE_BYTES)]) != []


def test_oversized_bytes_are_skipped_without_touching_the_model():
    calls = []
    c = Captioner(backend=lambda im: calls.append(im) or "x", prepare=lambda b: b)
    assert c.caption(b"x" * (MAX_IMAGE_BYTES + 1)) is None
    assert calls == []


def test_caption_images_caps_at_two():
    c = Captioner(backend=lambda im: f"pic {im.decode()}", prepare=lambda b: b)
    assert c.caption_images([b"1", b"2", b"3"]) == ["pic 1", "pic 2"]


def test_backend_failure_and_timeout_skip_the_image(read_log, log):
    release = threading.Event()

    def slow(im):
        release.wait(5)
        return "late"

    c = Captioner(backend=slow, prepare=lambda b: b, timeout=0.1, log=log)
    t = time.perf_counter()
    assert c.caption(b"x") is None
    assert time.perf_counter() - t < 2
    release.set()
    assert [e["where"] for e in read_log("bot.error")] == ["captioner_timeout"]

    def broken(im):
        raise RuntimeError("secret caption text")

    c2 = Captioner(backend=broken, prepare=lambda b: b, log=log)
    assert c2.caption(b"x") is None
    assert "secret" not in str(read_log("bot.error"))


def test_load_failure_backs_off_and_does_not_raise(monkeypatch):
    now = [0.0]
    c = Captioner(clock=lambda: now[0], prepare=lambda b: b, timeout=1)
    loads = []

    def bad_load():
        loads.append(1)
        raise ImportError("no transformers")

    monkeypatch.setattr(c, "_load", bad_load)
    assert c.caption(b"x") is None and c.caption(b"x") is None
    assert len(loads) == 1  # backed off
    now[0] = 1000.0
    c.caption(b"x")
    assert len(loads) == 2


def test_real_decode_downscales_and_rejects_junk():
    Image = pytest.importorskip("PIL.Image")
    seen = []
    c = Captioner(backend=lambda im: seen.append(im.size) or "A Tiny Square.")
    buf = io.BytesIO()
    Image.new("RGB", (3000, 1500), "red").save(buf, "PNG")
    assert c.caption(buf.getvalue()) == "a tiny square"
    assert seen[0] == (768, 384)
    assert c.caption(b"definitely not an image") is None
    gif = io.BytesIO()
    frames = [Image.new("RGB", (10, 10), col) for col in ("red", "blue")]
    frames[0].save(gif, "GIF", save_all=True, append_images=frames[1:])
    assert c.caption(gif.getvalue()) == "a tiny square" and seen[-1] == (10, 10)


# --- wiring into unhinged mode ---------------------------------------------


@pytest.fixture
def gen():
    return FakeUnhinged()


def make_mode(settings, brain, log, gen, captioner):
    settings.unhinged_model_dir = "/m"
    mode = UnhingedMode(settings, log, brain, loader=loader_for(gen), captioner=captioner)
    mode.enable(GUILD, Chan(True), "u", ADMIN)
    onboard(brain)
    return mode


def send(mode, text="", *, images=None, urls=(URL,), chan=None, mid="m1", user=ALICE):
    chan = chan or Chan(True)
    msg = IncomingMessage(
        message_id=mid, author_id=user, content=text, channel_id=str(chan.id),
        guild_id=GUILD, mentions_bot=True, attachment_urls=tuple(urls),
    )
    return mode.handler_for(chan, GUILD, images)(msg)


def test_tag_is_appended_to_the_user_turn(settings, brain, log, gen, read_log):
    mode = make_mode(settings, brain, log, gen, FakeCaptioner())
    send(mode, "rate my lunch", images=[b"img"])
    assert gen.calls[-1] == [("user", "rate my lunch [image: a burnt grilled cheese sandwich on a plate]")]
    (ev,) = read_log("unhinged.caption")
    assert ev["count"] == 1 and "ms" in ev
    assert "grilled" not in str(ev)  # no caption text in the log


def test_image_only_message_is_just_the_tags(settings, brain, log, gen):
    mode = make_mode(settings, brain, log, gen, FakeCaptioner("a cat", "a dog"))
    send(mode, "", images=[b"1", b"2"], urls=("https://cdn.example/1.png", "https://cdn.example/2.png"))
    assert gen.calls[-1] == [("user", "[image: a cat] [image: a dog]")]


def test_more_than_two_images_only_two_tags(settings, brain, log, gen):
    mode = make_mode(settings, brain, log, gen, FakeCaptioner("a", "b", "c"))
    send(mode, "pics", images=[b"1", b"2", b"3"])
    assert gen.calls[-1][-1][1].count("[image:") == 2


def test_lazy_image_fetcher_runs_only_when_unhinged_answers(settings, brain, log, gen):
    fetched = []
    mode = make_mode(settings, brain, log, gen, FakeCaptioner())
    send(mode, "hi", images=lambda: fetched.append(1) or [b"img"])
    assert fetched == [1]
    # a non-NSFW channel is answered by the ordinary model: no fetch
    send(mode, "hi", images=lambda: fetched.append(2) or [b"img"], chan=Chan(False), mid="m2")
    assert fetched == [1]
    # an unconsented stranger gets the consent notice, not a generation: no fetch
    send(mode, "hi", images=lambda: fetched.append(3) or [b"img"], mid="m3", user="stranger-9")
    assert fetched == [1]


def test_captioner_failure_never_breaks_the_reply(settings, brain, log, gen, read_log):
    mode = make_mode(settings, brain, log, gen, FakeCaptioner(boom=True))
    (reply,) = send(mode, "look", images=[b"img"])
    assert reply.content == "you absolute walnut"
    assert gen.calls[-1][-1][1] == f"look {URL}"  # turn unchanged
    assert read_log("unhinged.caption") == []


def test_fetcher_failure_never_breaks_the_reply(settings, brain, log, gen):
    def bad():
        raise TimeoutError("download")

    mode = make_mode(settings, brain, log, gen, FakeCaptioner())
    (reply,) = send(mode, "look", images=bad)
    assert reply.content == "you absolute walnut"


def test_nothing_captioned_means_turn_unchanged(settings, brain, log, gen):
    cap = FakeCaptioner()
    cap.caption_images = lambda images: []  # every image skipped (timeout etc.)
    mode = make_mode(settings, brain, log, gen, cap)
    send(mode, "look", images=[b"x"])
    assert gen.calls[-1][-1][1] == f"look {URL}"


def test_disabled_setting_builds_no_captioner_and_ignores_images(settings, brain, log, gen):
    assert Settings.from_env().captioner_enabled is False
    mode = make_mode(settings, brain, log, gen, None)
    assert not mode.captioner_enabled and mode._get_captioner() is None
    fetched = []
    send(mode, "look", images=lambda: fetched.append(1) or [b"x"])
    assert fetched == [] and gen.calls[-1][-1][1] == f"look {URL}"


def test_enabled_setting_builds_captioner_from_settings(settings, brain, log, gen):
    settings.captioner_enabled = True
    settings.captioner_threads = 1
    settings.captioner_model = "some/model"
    mode = make_mode(settings, brain, log, gen, None)
    cap = mode._get_captioner()
    assert isinstance(cap, Captioner) and cap.model == "some/model" and cap.threads == 1


def test_normal_model_path_never_sees_tags(brain):
    FakeDiscord(brain).onboard(ALICE)
    cap = FakeCaptioner()
    msg = IncomingMessage(message_id="m", author_id=ALICE, content="hi", channel_id="1",
                          guild_id=GUILD, mentions_bot=True, attachment_urls=(URL,))
    brain.handle_message(msg)  # the plain brain has no notion of images
    assert cap.seen == []


def test_nothing_is_stored(settings, brain, log, gen):
    mode = make_mode(settings, brain, log, gen, FakeCaptioner("a very unique grilled cheese"))
    (reply,) = send(mode, "check this", images=[b"img-bytes"])
    assert [r.text for r in brain.corpus.all()] == [f"check this {URL}"]  # capture unchanged
    assert reply.exchange is None
    for root in (settings.data_dir, settings.log_dir):
        for path in root.rglob("*"):
            if path.is_file():
                blob = path.read_bytes()
                assert b"grilled cheese" not in blob and b"img-bytes" not in blob, path
