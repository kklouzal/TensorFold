"""The image request time limit bounds URL fetching only (not decode work, not the caller's work between images)."""

from __future__ import annotations

import base64
import dataclasses
import io
import time

import pytest

from tensorfold.vision import images
from tensorfold.vision.images import ImageInputError, ImageSource, iter_images, load_images

Image = pytest.importorskip("PIL.Image")


def png():
    output = io.BytesIO()
    Image.new("RGB", (2, 3), (10, 20, 30)).save(output, format="PNG")
    return output.getvalue()


def data_url():
    return "data:image/png;base64," + base64.b64encode(png()).decode("ascii")


def limits(**kwargs):
    return dataclasses.replace(images.DEFAULT_LIMITS, **kwargs)


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


def test_caller_work_between_images_is_not_charged():
    out = []
    for image in iter_images([ImageSource(data_url())] * 3, limits=limits(total_timeout_seconds=0.05)):
        time.sleep(0.03)                                    # the frontend's preprocessing of this image
        out.append(image)
    assert len(out) == 3


def test_inline_decode_time_is_not_charged(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(images.time, "monotonic", clock)
    decode = images._decode

    def slow_decode(*args, **kwargs):
        clock.now += 20.0                                   # a busy CPU: 20 s per image
        return decode(*args, **kwargs)

    monkeypatch.setattr(images, "_decode", slow_decode)
    assert len(load_images([ImageSource(data_url())] * 4, limits=limits(total_timeout_seconds=30.0))) == 4


def test_url_fetch_time_is_summed_over_the_request(monkeypatch):
    clock = Clock()
    monkeypatch.setattr(images.time, "monotonic", clock)
    deadlines = []

    def fetch(url, *, max_bytes, deadline, max_redirects, max_url_chars):
        deadlines.append(deadline - clock.now)
        clock.now += 8.0
        return png(), "image/png"

    monkeypatch.setattr(images, "fetch_image", fetch)
    url = ImageSource("https://example.com/a.png")
    lim = limits(total_timeout_seconds=20.0, timeout_seconds=10.0)
    assert len(load_images([url, ImageSource(data_url()), url], limits=lim, allow_urls=True)) == 3
    assert deadlines == [10.0, 10.0]                        # each fetch: min(left 20 / 12, per-image 10)
    deadlines.clear()
    lim = limits(total_timeout_seconds=16.0, timeout_seconds=10.0)
    with pytest.raises(ImageInputError, match="total time limit for fetching image URLs"):
        load_images([url, url, url], limits=lim, allow_urls=True)
    assert deadlines == [10.0, 8.0]                         # 16 s of fetching used by two; the third is refused
    deadlines.clear()
    lim = limits(total_timeout_seconds=12.0, timeout_seconds=10.0)
    load_images([url, url], limits=lim, allow_urls=True)
    assert deadlines == [10.0, 4.0]


def test_total_byte_limit_message_still_names_bytes():
    data = png()
    with pytest.raises(ImageInputError, match="total encoded byte limit"):
        load_images([ImageSource(data_url())] * 2, limits=limits(max_total_encoded_bytes=len(data)))
