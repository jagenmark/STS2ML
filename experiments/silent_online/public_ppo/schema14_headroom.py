"""Generation-boundary scheduling for paired CPU evaluation and low memory."""
from contextlib import contextmanager
import os
import time
import uuid


class WindowTimeout(RuntimeError):
    """The learner has not confirmed the resource window yet."""


class Schedule:
    def __init__(self, folder, desktop):
        self.folder = folder
        self.desktop = desktop
        self.recover = 0
        self.request = None
        self.reason = "desktop" if desktop else "full"

    def choose(self, free):
        # The evaluator has an exclusive CPU lock. Its request is delete-on-close
        # on Windows, including process death. Never change an in-flight dispatch.
        self.request = next(self.folder.glob("eval-*.request"), None)
        if free["ram"] < 5.5 or free["commit"] < 10:
            self.recover = 2
        elif free["ram"] >= 6 and free["commit"] >= 11:
            self.recover = max(0, self.recover - 1)
        elif self.recover:
            self.recover = 2
        self.reason = ("eval" if self.request else "desktop" if self.desktop
                       else "pressure" if self.recover else "full")
        return self.reason != "full"

    def acknowledge(self, row):
        if self.request is None or row["active_groups"] > 4 or max(
                row["micro_rows"], row["target_rows"]) > 256:
            return
        try:
            self.request.with_suffix(".ready").touch(exist_ok=False)
        except FileExistsError:
            pass
        except OSError as exc:
            # Missing acknowledgement defers the optional job only.
            print("eval acknowledgement unavailable", type(exc).__name__, flush=True)


@contextmanager
def evaluation_window(folder, check, timeout=150):
    request = folder / ("eval-" + uuid.uuid4().hex + ".request")
    ready = request.with_suffix(".ready")
    fd = os.open(request, os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_TEMPORARY", 0))
    try:
        until = time.monotonic() + timeout
        while not ready.exists():
            check()
            if time.monotonic() >= until:
                raise WindowTimeout("No low-memory update acknowledged")
            time.sleep(1)
        yield
    finally:
        os.close(fd)
        if os.name != "nt":
            request.unlink(missing_ok=True)
        ready.unlink(missing_ok=True)
