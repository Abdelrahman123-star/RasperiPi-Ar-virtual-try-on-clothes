"""Background builder: new or changed photo folders become wearable garments while the mirror runs.

A daemon thread looks at data/wardrobe_inputs/ every few seconds (file names, sizes and times only,
no photo reading). When something changed and then stayed the same for one more check (so a photo
that is still being copied is not built half-written), it runs `python -m tryon.reconstruct --all`
as a separate, lower-priority process. The mirror's threads never build anything: they only see
`poll_finished()` turn True once, then rescan the wardrobe (metadata only). Fully offline.

The folder state of the last build is kept in data/wardrobe/.inputs_signature.json, so starting
the mirror with no new photos costs one folder listing, not a build process (~2-3 s of imports).
"""

from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import threading
from pathlib import Path

from tryon.config import PROJECT_ROOT
from tryon.platform import popen_low_priority
from tryon.reconstruct.pipeline import CATEGORIES, PIPELINE_VERSION

log = logging.getLogger(__name__)

DEFAULT_INTERVAL_S = 5.0
SIGNATURE_FILENAME = ".inputs_signature.json"


def inputs_signature(inputs_dir: Path) -> tuple:
    """Builder version + (relative path, size, mtime_ns) of every file one folder deep.

    Cheap (no file contents). The builder version is included so a newly supported garment type
    (e.g. dress) gets built once after an update even if the photos did not change."""
    out: list[tuple] = [("builder", PIPELINE_VERSION, ",".join(CATEGORIES))]
    if not inputs_dir.is_dir():
        return ()
    for item in inputs_dir.iterdir():
        if not item.is_dir():
            continue
        for f in item.iterdir():
            if f.is_file():
                try:
                    st = f.stat()
                except OSError:
                    continue  # removed while scanning
                out.append((f"{item.name}/{f.name}", st.st_size, st.st_mtime_ns))
    return tuple(sorted(out))


def build_command(inputs_dir: Path) -> list[str]:
    return [sys.executable, "-m", "tryon.reconstruct", "--all", str(inputs_dir)]


def _load_signature(path: Path) -> tuple | None:
    try:
        return tuple(tuple(x) for x in json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return None


class WardrobeInputWatcher:
    def __init__(self, inputs_dir: Path, wardrobe_dir: Path, interval_s: float = DEFAULT_INTERVAL_S) -> None:
        self.inputs_dir = Path(inputs_dir)
        self.sig_path = Path(wardrobe_dir) / SIGNATURE_FILENAME
        self.interval_s = float(interval_s)
        self._stop = threading.Event()
        self._finished = threading.Event()
        self._thread: threading.Thread | None = None
        self._proc: subprocess.Popen | None = None
        self._built_sig = _load_signature(self.sig_path)

    def needs_build(self) -> bool:
        return self.changed_since_build(inputs_signature(self.inputs_dir))

    def build_now(self) -> None:
        """Synchronous build (mirror startup, before the window opens)."""
        self._build(inputs_signature(self.inputs_dir))
        self._finished.clear()

    @property
    def building(self) -> bool:
        return self._proc is not None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, name="wardrobe-input-watcher", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        proc = self._proc
        if proc is not None:
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.terminate()  # item is rebuilt next time (metadata.json is written last)
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def poll_finished(self) -> bool:
        """True once after each finished build (cheap; safe to call every frame)."""
        if self._finished.is_set():
            self._finished.clear()
            return True
        return False

    def changed_since_build(self, sig: tuple) -> bool:
        return sig != self._built_sig

    def _run(self) -> None:
        pending: tuple | None = None
        while not self._stop.wait(self.interval_s):
            sig = inputs_signature(self.inputs_dir)
            if not self.changed_since_build(sig):
                pending = None
                continue
            if sig != pending:  # changed: wait one more interval until the files stop changing
                pending = sig
                continue
            self._build(sig)
            pending = None

    def _build(self, sig: tuple) -> None:
        log.info("New or changed photos in %s: building garments in the background", self.inputs_dir)
        env = os.environ.copy()
        src = str(PROJECT_ROOT / "src")
        env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        try:
            self._proc = popen_low_priority(build_command(self.inputs_dir), cwd=str(PROJECT_ROOT), env=env)
            code = self._proc.wait()
        except OSError as exc:
            log.warning("Background garment build could not start: %s", exc)
            return
        finally:
            self._proc = None
        self._built_sig = sig  # also after failures: unsupported folders are not retried in a loop
        try:
            self.sig_path.parent.mkdir(parents=True, exist_ok=True)
            self.sig_path.write_text(json.dumps(sig), encoding="utf-8")
        except OSError as exc:
            log.warning("Could not save %s: %s", self.sig_path, exc)
        log.info("Background garment build finished (exit %d)", code)
        self._finished.set()
