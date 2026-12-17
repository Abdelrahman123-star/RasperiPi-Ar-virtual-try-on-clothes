"""Outfits are built off the render thread; only the newest request is shown."""

import threading
import time
from pathlib import Path

from tryon.fit_watch import OutfitLoader
from tryon.garments import default_body_profile, halo_loader


def _wait(loader, seconds=3.0):
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        done = loader.poll()
        if done is not None or not loader.busy:
            return done
        time.sleep(0.01)
    raise AssertionError("loader did not finish")


def test_request_returns_at_once_and_the_newest_wins(monkeypatch):
    release = threading.Event()
    built = []

    def slow_load(folder, profile, groomed=True):
        release.wait(2.0)
        built.append(folder.name)
        raise halo_loader.HaloGarmentError("test stub")

    monkeypatch.setattr(halo_loader, "load_halo_garment", slow_load)
    loader = OutfitLoader()
    t0 = time.perf_counter()
    loader.request([Path("first")], True, default_body_profile())
    loader.request([Path("second")], True, default_body_profile())
    loader.request([Path("third")], True, default_body_profile())
    assert time.perf_counter() - t0 < 0.5 and loader.busy
    release.set()
    assert _wait(loader) is not None
    assert built == ["first", "third"]  # "second" was replaced before it started
    assert not loader.busy


def test_a_refit_of_the_same_clothes_keeps_the_textures():
    loader = OutfitLoader()
    loader.request([], True, default_body_profile())
    assert _wait(loader)[2] is False
    loader.request([], True, default_body_profile())
    assert _wait(loader)[2] is True
