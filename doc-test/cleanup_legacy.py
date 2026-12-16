"""Only the two NFS mounts and three targets from preview run 49850137474."""
from contextlib import contextmanager
from datetime import datetime, timezone
import errno
import hashlib
import json
import os
from pathlib import Path
import stat
from urllib.request import Request, urlopen

CACHE = Path("/root/.cache")
A2 = "3159b69339af"
A3 = "888e8efeae21"
MODEL = "Qwen3-8B_torch_dist_a3_ac8036e43df859c436dc49aabd1a7d6efbf34811_8npu"
TRACKER = "latest_checkpointed_iteration.txt"
SHARDS = {f"__{rank}_0.distcp" for rank in range(8)}
EXPECTED_BYTES = 16_382_561_161
DIR_FLAGS = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY


def check_idle():
    for status in ("in_progress", "queued", "waiting", "pending", "requested"):
        url = ("https://api.github.com/repos/cosdt-ci-test/workflows/actions/workflows/"
               f"doc-test.yml/runs?status={status}&per_page=1")
        req = Request(url, headers={"Authorization": "Bearer " + os.environ["GH_TOKEN"]})
        with urlopen(req, timeout=20) as response:
            if json.load(response)["total_count"]:
                raise RuntimeError(f"doc-test is {status}; retry after it finishes")


def fingerprint():
    matches = []
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        left, right = line.split(" - ", 1)
        root, target = left.split()[3:5]
        fs, source = right.split()[:2]
        if target == str(CACHE) and fs in {"nfs", "nfs4"}:
            matches.append(hashlib.sha256(f"{source}:{root}".encode()).hexdigest()[:12])
    if len(matches) != 1:
        raise RuntimeError("Expected a single default NFS cache mount")
    return matches[0]


def mount_id(fd):
    # Reject nested mounts even if a bind mount shares the same st_dev.
    lines = Path(f"/proc/self/fdinfo/{fd}").read_text().splitlines()
    return next(line for line in lines if line.startswith("mnt_id:"))


def opened(parent, name, flags):
    fd = os.open(name, flags | os.O_NOFOLLOW, dir_fd=parent)
    try:
        if mount_id(fd) != mount_id(parent):
            raise ValueError("nested mount")
    except BaseException:
        os.close(fd)
        raise
    return fd


def timestamp(value):
    return datetime.strptime("2026-" + value, "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()


class Mismatch(ValueError):
    pass


@contextmanager
def directory(parent, name):
    fd = opened(parent, name, DIR_FLAGS)
    try:
        info = os.fstat(fd)
        if (info.st_uid, info.st_gid) != (0, 0):
            raise Mismatch(f"unexpected owner on {name}")
        yield fd
    finally:
        os.close(fd)


def identity(info):
    # Reading a marker can change atime. Compare the inode and change timestamps instead.
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns, info.st_blocks


def verified_file(parent, name, expected=None):
    fd = opened(parent, name, os.O_PATH)
    try:
        info = os.fstat(fd)
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size == 0
                or (info.st_uid, info.st_gid) != (0, 0)):
            raise Mismatch(f"unexpected file type, links, size or owner on {name}")
        if expected is not None:
            with os.fdopen(opened(parent, name, os.O_RDONLY | os.O_NONBLOCK), "rb") as stream:
                if identity(os.fstat(stream.fileno())) != identity(info) or stream.read(len(expected) + 1) != expected:
                    raise Mismatch(f"content mismatch on {name}")
        return info
    finally:
        os.close(fd)


def remove_if_empty(parent, name, fd, apply, report):
    if os.listdir(fd):
        report(f"Kept non-empty directory {name}")
        return
    if not os.path.samestat(os.stat(name, dir_fd=parent, follow_symlinks=False), os.fstat(fd)):
        raise Mismatch(f"directory changed: {name}")
    if apply:
        try:
            os.rmdir(name, dir_fd=parent)
        except OSError as error:
            if error.errno not in (errno.ENOTEMPTY, errno.EEXIST):
                raise
            report(f"Kept {name}: new entries")
            return
    report(f"{'Removed' if apply else 'Would remove'} empty directory {name}")


def marker(root, apply, report):
    with directory(root, "probe") as fd:
        if "marker" in os.listdir(fd):
            info = verified_file(fd, "marker", b"probe\n")
            if int(info.st_mtime) != timestamp("12-14 11:22:08"):
                raise Mismatch("marker timestamp differs from run 49273540280")
            if apply:
                if identity(verified_file(fd, "marker", b"probe\n")) != identity(info):
                    raise Mismatch("marker changed")
                os.unlink("marker", dir_fd=fd)
            report(f"{'Removed' if apply else 'Would remove'} probe/marker (6 bytes)")
        if apply or not os.listdir(fd):
            remove_if_empty(root, "probe", fd, apply, report)


def inventory(model, release):
    if set(os.listdir(model)) != {TRACKER, "release"}:
        raise Mismatch("unexpected conversion contents")
    names = set(os.listdir(release))
    if names - SHARDS not in ({".metadata", "metadata.json"}, {".metadata", "common.pt"}) or not SHARDS <= names:
        raise Mismatch("unexpected release file list")
    files = {name: verified_file(release, name) for name in sorted(names)}
    files[TRACKER] = verified_file(model, TRACKER, b"release")
    times = [int(item.st_mtime) for item in files.values()]
    if (min(times), max(times)) != (timestamp("12-15 16:40:27"), timestamp("12-15 16:40:32")):
        raise Mismatch("mtime range differs from preview")
    if sum(item.st_size for item in files.values()) != EXPECTED_BYTES:
        raise Mismatch("logical byte count differs from preview")
    return files


def conversion(root, apply, report):
    with directory(root, "torch-dist") as parent:
        if MODEL in os.listdir(parent):
            with directory(parent, MODEL) as model, directory(model, "release") as release:
                files = inventory(model, release)
                size = sum(f.st_blocks * 512 for f in files.values())
                report(f"Verified {MODEL}: {len(files)} files, {size / 2**30:.3f} GiB")
                if not apply:
                    return
                repeated = inventory(model, release)
                if any(identity(repeated[name]) != identity(info) for name, info in files.items()):
                    raise Mismatch("conversion changed before cleanup")
                # Remove the completion marker first so a partial conversion cannot be reused.
                for name in [TRACKER, *sorted(files.keys() - {TRACKER})]:
                    fd = model if name == TRACKER else release
                    if identity(verified_file(fd, name)) != identity(files[name]):
                        raise RuntimeError(f"file changed during cleanup: {name}")
                    os.unlink(name, dir_fd=fd)
                    report(f"Removed {name}")
                remove_if_empty(model, "release", release, apply, report)
                remove_if_empty(parent, MODEL, model, apply, report)
        else:
            report("No matching eight-device conversion")
        remove_if_empty(root, "torch-dist", parent, apply, report)


def checkpoints(root, apply, report):
    # Even known run directories are out of scope: preview found no remaining files.
    with directory(root, "checkpoints") as parent:
        if "slime" in os.listdir(parent):
            with directory(parent, "slime") as child:
                remove_if_empty(parent, "slime", child, apply, report)
        remove_if_empty(root, "checkpoints", parent, apply, report)


def clean(root, key, apply, report):
    operations = {A2: [marker], A3: [conversion, checkpoints]}.get(key)
    if not operations:
        report("Skipped: this mount was not in preview 49850137474")
        return
    for operation in operations:
        try:
            operation(root, apply, report)
        except FileNotFoundError:
            report(f"{operation.__name__}: absent or incomplete")
        except ValueError as exc:
            report(f"{operation.__name__}: skipped ({exc})")
        except OSError as exc:
            if exc.errno not in (errno.ELOOP, errno.ENOTDIR):
                raise
            report(f"{operation.__name__}: skipped link or non-directory")


if __name__ == "__main__":
    apply = os.getenv("APPLY") == "true"
    key = fingerprint()
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary, open("cache-cleanup.log", "w") as log:
        def report(message):
            print(message, flush=True)
            print(message, file=log, flush=True)
            print("- " + message, file=summary, flush=True)

        report(f"{os.environ['LABEL']} / {key} / {'apply' if apply else 'preview'}")
        if apply:
            check_idle()
        root = os.open(CACHE, DIR_FLAGS)
        try:
            clean(root, key, apply, report)
        finally:
            os.close(root)
