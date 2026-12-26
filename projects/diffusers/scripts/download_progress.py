"""Temporary HF download diagnostics. Remove after Diffusers CI passes."""

from contextlib import contextmanager
from threading import Event, Thread
from time import monotonic


@contextmanager
def watch_download(repo, cache, interval=300):
    blobs = cache / ("models--" + repo.replace("/", "--")) / "blobs"
    stop = Event()
    start = monotonic()

    def report():
        previous = None
        while True:
            try:
                files = list(blobs.glob("*"))
                size = sum(p.stat().st_size for p in files)
                pending = sum(p.suffix == ".incomplete" for p in files)
                if previous is not None:
                    print(
                        f"[download] {repo} elapsed={monotonic() - start:.0f}s "
                        f"cached={size / 2**20:.1f} MiB "
                        f"delta={(size - previous) / 2**20:+.1f} MiB "
                        f"incomplete={pending}", flush=True,
                    )
                previous = size
            except OSError as exc:
                print(f"[download] {repo} cache scan skipped: {exc}", flush=True)
            if stop.wait(interval):
                return

    worker = Thread(target=report, daemon=True)
    worker.start()
    try:
        yield
    finally:
        stop.set()
        worker.join(timeout=1)
