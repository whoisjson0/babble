"""Image captioner for unhinged mode: turns an image into `a burnt grilled cheese`.

booper-unhinged was fine-tuned on user turns like `[image: a plate of ramen]`,
so when someone posts a picture to it, `unhinged_mode` captions the picture
here and appends that tag to the turn the model sees. Nothing about an image
is ever kept: the bytes live in memory for the length of one `caption` call,
the caption lives in the generation history (and the in-memory chain buffer)
like any other turn text, and nothing is written to the corpus, the stores or
the logs (the log carries a count and a duration, never a caption).

Model: Florence-2-base (`<CAPTION>` task) through transformers' *native*
`Florence2ForConditionalGeneration` -- the default checkpoint is the
converted `florence-community/Florence-2-base`, the native-class port of
`microsoft/Florence-2-base` (the original repo needs `trust_remote_code`,
which this module deliberately never enables). It was picked over
SmolVLM-256M by benchmark; see the README. `transformers` and `Pillow` are
imported lazily, only when the captioner is enabled and an image arrives, so
a deployment without them (or with the feature off) is unaffected.

Guards: only png/jpeg/webp/gif attachments up to 8 MB, at most 2 per message,
the image is downscaled to <= 768 px on its longest side before the model, a
per-caption timeout (the image is skipped, never the reply), and the model
runs on one dedicated worker thread with torch's thread count capped so it
cannot starve live serving. Every failure path returns "no caption".
"""

from __future__ import annotations

import io
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeout
from typing import Any, Callable, Iterable, Sequence

DEFAULT_MODEL = "florence-community/Florence-2-base"
MAX_IMAGES = 2
MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_SIDE = 768
MAX_PIXELS = 64_000_000  # decompression-bomb guard, checked before decoding
MAX_WORDS = 15
LOAD_TIMEOUT_SECONDS = 120.0
LOAD_RETRY_SECONDS = 60.0

ALLOWED_TYPES = frozenset({"image/png", "image/jpeg", "image/webp", "image/gif"})
_EXT_TYPES = {
    ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".webp": "image/webp", ".gif": "image/gif",
}
_PIL_FORMATS = frozenset({"PNG", "JPEG", "WEBP", "GIF"})


def attachment_type(attachment: Any) -> str:
    """The declared MIME type, falling back to the file extension."""
    ctype = str(getattr(attachment, "content_type", "") or "").split(";")[0].strip().lower()
    if ctype:
        return ctype
    name = str(getattr(attachment, "filename", "") or "").lower()
    dot = name.rfind(".")
    return _EXT_TYPES.get(name[dot:], "") if dot >= 0 else ""


def select_attachments(attachments: Iterable[Any], limit: int = MAX_IMAGES) -> list[Any]:
    """The attachments worth downloading: allowed type, <= 8 MB, first `limit`.

    Duck-typed on `content_type`, `filename` and `size` (a discord.Attachment).
    """
    picked: list[Any] = []
    for att in attachments:
        if attachment_type(att) not in ALLOWED_TYPES:
            continue
        size = getattr(att, "size", None)
        if isinstance(size, int) and size > MAX_IMAGE_BYTES:
            continue
        picked.append(att)
        if len(picked) >= limit:
            break
    return picked


def clean_caption(raw: str) -> str:
    """A short lowercase noun phrase: no brackets/newlines, no final period."""
    text = re.sub(r"[\[\]\r\n\t]+", " ", str(raw or ""))
    text = re.sub(r"\s+", " ", text).strip().lower()
    text = text.rstrip(" .!?,;:")
    words = text.split(" ") if text else []
    return " ".join(words[:MAX_WORDS]).rstrip(" .,;:")


def prepare_image(data: bytes) -> Any:
    """Decode, validate and downscale. Returns an RGB PIL image or raises."""
    from PIL import Image  # lazy: only needed when an image actually arrives

    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("image too large")
    with Image.open(io.BytesIO(data)) as im:
        if im.format not in _PIL_FORMATS:
            raise ValueError(f"unsupported format {im.format}")
        if im.width * im.height > MAX_PIXELS:
            raise ValueError("image has too many pixels")
        im.seek(0)  # animated gif / webp: first frame
        rgb = im.convert("RGB")
    rgb.thumbnail((MAX_SIDE, MAX_SIDE))
    return rgb


class Captioner:
    """Lazy-loading, thread-capped, time-boxed image captioner."""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        *,
        threads: int = 2,
        timeout: float = 8.0,
        log: Any = None,
        backend: Callable[[Any], str] | None = None,
        prepare: Callable[[bytes], Any] = None,  # type: ignore[assignment]
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.model = model
        self.threads = max(1, int(threads))
        self.timeout = float(timeout)
        self.log = log
        self._backend = backend  # injected in tests: PIL image -> raw caption
        self._prepare = prepare or prepare_image
        self._clock = clock
        self._executor: ThreadPoolExecutor | None = None
        self._lock = threading.Lock()
        self._load_failed_at: float | None = None

    # --- model -----------------------------------------------------------

    def _load(self) -> Callable[[Any], str]:
        """Runs on the worker thread. Imports and loads once."""
        import torch
        from transformers import AutoProcessor, Florence2ForConditionalGeneration

        torch.set_num_threads(self.threads)
        proc = AutoProcessor.from_pretrained(self.model)
        model = Florence2ForConditionalGeneration.from_pretrained(self.model, dtype=torch.float32).eval()

        def run(image: Any) -> str:
            torch.set_num_threads(self.threads)
            inputs = proc(text="<CAPTION>", images=image, return_tensors="pt")
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=40, num_beams=1, do_sample=False)
            return proc.batch_decode(out, skip_special_tokens=True)[0]

        return run

    def _ensure_backend(self) -> Callable[[Any], str]:
        if self._backend is None:
            self._backend = self._load()
        return self._backend

    def _pool(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="captioner")
            return self._executor

    def _warm(self) -> bool:
        """Load the model without charging it to a caption's timeout."""
        if self._backend is not None:
            return True
        if self._load_failed_at is not None and self._clock() - self._load_failed_at < LOAD_RETRY_SECONDS:
            return False
        try:
            self._pool().submit(self._ensure_backend).result(timeout=LOAD_TIMEOUT_SECONDS)
        except BaseException as exc:  # noqa: BLE001 - any failure means "no captions for now"
            self._load_failed_at = self._clock()
            self._log_error("captioner_load", exc)
            return False
        self._load_failed_at = None
        return True

    # --- captioning ------------------------------------------------------

    def caption(self, image_bytes: bytes) -> str | None:
        """One caption, or None if skipped (bad image, failure, timeout)."""
        try:
            if not isinstance(image_bytes, (bytes, bytearray)) or len(image_bytes) > MAX_IMAGE_BYTES:
                return None
            image = self._prepare(bytes(image_bytes))
        except Exception as exc:  # noqa: BLE001
            self._log_error("captioner_image", exc)
            return None
        if not self._warm():
            return None
        backend = self._backend
        future = self._pool().submit(lambda: backend(image))  # type: ignore[misc]
        try:
            text = clean_caption(future.result(timeout=self.timeout))
        except FutureTimeout:
            future.cancel()
            self._log_error("captioner_timeout", TimeoutError(f"> {self.timeout}s"))
            return None
        except Exception as exc:  # noqa: BLE001
            self._log_error("captioner", exc)
            return None
        return text or None

    def caption_images(self, images: Sequence[bytes]) -> list[str]:
        """Captions for up to `MAX_IMAGES` images; skipped ones are omitted."""
        out: list[str] = []
        for data in list(images)[:MAX_IMAGES]:
            text = self.caption(data)
            if text:
                out.append(text)
        return out

    def _log_error(self, where: str, exc: BaseException) -> None:
        if self.log is not None:
            try:  # the error class only: never anything derived from image content
                self.log.event("bot.error", where=where, error=type(exc).__name__)
            except Exception:  # noqa: BLE001
                pass


def image_tag(caption: str) -> str:
    return f"[image: {caption}]"


def with_image_tags(text: str, captions: Sequence[str]) -> str:
    """Append one `[image: ...]` tag per caption; an image-only turn is just tags."""
    tags = " ".join(image_tag(c) for c in captions)
    return " ".join(filter(None, [text.strip(), tags])).strip()
