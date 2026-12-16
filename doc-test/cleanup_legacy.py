"""One-off, allowlisted cleanup on ARC's default NFS mount. No user-supplied paths."""
from datetime import datetime, timezone
import errno
import hashlib
import json
import os
from pathlib import Path
import re
import stat
from urllib.request import Request, urlopen

CACHE = Path("/root/.cache")
COMMIT = "ac8036e43df859c436dc49aabd1a7d6efbf34811"
# Same source:root fingerprints as the no-volume probes. All times are UTC.
A2 = "3159b69339af"
CN = "291b476d9d54"
AI = "8c9214c272c7"
OTHER = "888e8efeae21"
# (mount, dies, run, conversion start, finish) from convert.log.
CONVERSIONS = [
    (CN, 4, 49329478465, "12-14 16:41:08", "12-14 16:42:03"),
    (CN, 8, 49457244366, "12-15 03:48:07", "12-15 03:48:33"),
    (AI, 8, 49457244366, "12-15 03:56:13", "12-15 03:56:39"),
    (OTHER, 8, 49579024434, "12-15 16:40:04", "12-15 16:40:32"),
]
# Exact TemporaryDirectory names from the completed Slime jobs. Usually already gone.
CHECKPOINTS = {
    CN: ["49536741648-1-docker-inf7np8h", "49614943434-1-pip-_nu8nck5"],
    AI: ["49536741648-1-pip-gnq3if_l"],
    OTHER: ["49579024434-1-docker-t_joqdim", "49605383454-1-docker-hu03bid4",
            "49614943434-1-docker-5_jirsny", "49830810965-1-docker-vv7krnvc"],
}
DIR_FLAGS = os.O_DIRECTORY | os.O_NOFOLLOW | os.O_RDONLY


def check_idle():
    for status in ("in_progress", "queued", "waiting", "pending", "requested"):
        url = ("https://api.github.com/repos/cosdt-ci-test/workflows/actions/workflows/"
               f"doc-test.yml/runs?status={status}&per_page=1")
        req = Request(url, headers={"Authorization": "Bearer " + os.environ["GH_TOKEN"]})
        with urlopen(req, timeout=20) as response:
            if json.load(response)["total_count"]:
                raise RuntimeError(f"doc-test is {status}; retry cleanup after it finishes")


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


def inspect_tree(fd, conversion, prefix=""):
    """Reject the entire candidate on unexpected layout, links or unrelated files."""
    plan = []
    for name in sorted(os.listdir(fd)):
        rel = prefix + name
        info = os.stat(name, dir_fd=fd, follow_symlinks=False)
        if stat.S_ISDIR(info.st_mode):
            allowed = {"release"} if conversion else {"iter_0000001", "rollout"}
            if rel not in allowed:
                raise ValueError("unexpected subdirectory")
            child = opened(fd, name, DIR_FLAGS)
            try:
                plan.extend(inspect_tree(child, conversion, rel + "/"))
            finally:
                os.close(child)
        else:
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError("link or special file")
            if rel != "latest_checkpointed_iteration.txt" and not (
                rel == "rollout/global_dataset_state_dict_1.pt" and not conversion
            ) and not (prefix in ("release/", "iter_0000001/") and
                       re.fullmatch(r"(__[0-7]_0\.distcp|\.metadata|metadata\.json|common\.pt)", name)):
                raise ValueError("unrecognized checkpoint file")
            probe = opened(fd, name, os.O_PATH)
            os.close(probe)
        plan.append((rel, info))
    return plan


def remove_empty(fd, name, report):
    try:
        os.rmdir(name, dir_fd=fd)
        report(f"Removed empty directory: {name}")
    except OSError as exc:
        if exc.errno in (errno.ENOTEMPTY, errno.EEXIST):
            report(f"Kept non-empty directory: {name}")
        elif exc.errno != errno.ENOENT:
            raise


def clean(root, key, apply, report):
    def visit(parent, name, operation):
        try:
            fd = opened(parent, name, DIR_FLAGS)
            try:
                operation(fd)
            finally:
                os.close(fd)
        except FileNotFoundError:
            report(f"Absent: {name}")
        except (ValueError, OSError) as exc:
            report(f"Skipped {name}: {exc}")

    def marker(fd):
        name = "marker"
        info = os.stat(name, dir_fd=fd, follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size != 6:
            raise ValueError("unexpected marker type or size")
        if abs(info.st_mtime - timestamp("12-14 11:22:08")) > 60:
            raise ValueError("marker timestamp does not match run 49273540280")
        with os.fdopen(opened(fd, name, os.O_RDONLY | os.O_NONBLOCK), "rb") as f:
            if f.read(7) != b"probe\n" or os.fstat(f.fileno()) != info:
                raise ValueError("marker changed")
        if os.stat(name, dir_fd=fd, follow_symlinks=False) != info:
            raise ValueError("marker changed")
        if apply:
            os.unlink(name, dir_fd=fd)
            report("Removed probe/marker")
        else:
            report("Would remove probe/marker")

    def prune(parent, name, conversion=None):
        def candidate(fd):
            plan = inspect_tree(fd, conversion)
            if conversion and plan:
                _, cards, run, start, end = conversion
                for rel, info in plan:
                    if not timestamp(start) - 120 <= info.st_mtime <= timestamp(end) + 120:
                        raise ValueError(f"mtime outside run {run}")
                    if rel.startswith("release/__") and int(rel.split("__")[1].split("_")[0]) >= cards:
                        raise ValueError("unexpected rank")
                if not any(rel == "latest_checkpointed_iteration.txt" for rel, _ in plan):
                    raise ValueError("no release marker")
                with os.fdopen(opened(fd, "latest_checkpointed_iteration.txt", os.O_RDONLY | os.O_NONBLOCK), "rb") as f:
                    if f.read(16).strip() != b"release":
                        raise ValueError("unexpected release marker")
            size = sum(i.st_blocks * 512 for _, i in plan)
            report(f"{'Cleaning' if apply else 'Would clean'} {name}: {size / 2**30:.3f} GiB")
            if not apply:
                return
            if inspect_tree(fd, conversion) != plan:
                raise ValueError("contents changed before cleanup")
            for rel, info in plan:
                if stat.S_ISDIR(info.st_mode):
                    remove_empty(fd, rel, report)
                    continue
                folder, _, leaf = rel.rpartition("/")
                current = opened(fd, folder, DIR_FLAGS) if folder else os.dup(fd)
                try:
                    if os.stat(leaf, dir_fd=current, follow_symlinks=False) != info:
                        raise ValueError("file changed during cleanup")
                    os.unlink(leaf, dir_fd=current)
                finally:
                    os.close(current)
            if not os.path.samestat(os.fstat(fd), os.stat(name, dir_fd=parent, follow_symlinks=False)):
                raise ValueError("directory changed during cleanup")
            remove_empty(parent, name, report)
        visit(parent, name, candidate)

    def conversions(fd):
        for entry in CONVERSIONS:
            if entry[0] == key:
                prune(fd, f"Qwen3-8B_torch_dist_a3_{COMMIT}_{entry[1]}npu", entry)

    def checkpoints(fd):
        def slime(child):
            for name in CHECKPOINTS[key]:
                prune(child, name)
        visit(fd, "slime", slime)
        if apply:
            remove_empty(fd, "slime", report)

    if key == A2:
        visit(root, "probe", marker)
        if apply:
            remove_empty(root, "probe", report)
    elif key in CHECKPOINTS:
        visit(root, "torch-dist", conversions)
        if apply:
            remove_empty(root, "torch-dist", report)
        visit(root, "checkpoints", checkpoints)
    else:
        report("Unknown mount; skipped")


if __name__ == "__main__":
    apply = os.environ.get("APPLY") == "true"
    key = fingerprint()
    if apply:
        check_idle()
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as summary:
        def report(message):
            print(message, flush=True)
            print("- " + message, file=summary, flush=True)

        report(f"{os.environ['LABEL']} / {key} / {'apply' if apply else 'preview'}")
        root = os.open(CACHE, DIR_FLAGS)
        try:
            clean(root, key, apply, report)
        finally:
            os.close(root)
