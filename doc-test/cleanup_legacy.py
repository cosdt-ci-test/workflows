"""Read-only inventory of five legacy cache directories on the ARC NFS mount."""
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import time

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


TARGETS = ("probe", "torch-dist", "checkpoints", "cargo", "bazel")
FIRST_RUN = timestamp("12-14 11:15:28")  # 49273540280, not a file creation date
CARGO_CONFIG = b"""[source.crates-io]
replace-with = "rsproxy-sparse"

[source.rsproxy-sparse]
registry = "sparse+https://rsproxy.cn/index/"

[net]
git-fetch-with-cli = true
"""


class Usage:
    def __init__(self):
        self.counts = Counter()
        self.owners = Counter()
        self.first = self.last = None

    def add(self, info, duplicate):
        self.owners[f"{info.st_uid}:{info.st_gid}"] += 1
        if not duplicate:
            self.counts["allocated_bytes"] += info.st_blocks * 512
        if stat.S_ISREG(info.st_mode):
            self.counts["files"] += 1
            self.counts["hardlinked"] += int(info.st_nlink > 1)
            if not duplicate:
                self.counts["logical_bytes"] += info.st_size
            when = info.st_mtime
            self.counts["older_files"] += int(when < FIRST_RUN)
            self.first = min(self.first, when) if self.first is not None else when
            self.last = max(self.last, when) if self.last is not None else when
        elif stat.S_ISLNK(info.st_mode):
            self.counts["symlinks"] += 1
        elif stat.S_ISDIR(info.st_mode):
            self.counts["dirs"] += 1
        else:
            self.counts["special"] += 1

    def summary(self):
        def utc(t):
            return datetime.fromtimestamp(t, timezone.utc).isoformat(timespec="seconds") if t is not None else "-"
        return dict(self.counts, owners=self.owners, earliest=utc(self.first), latest=utc(self.last))


def matches(fd, name, expected, info):
    if info.st_nlink != 1 or info.st_size > 1024:
        return False
    with os.fdopen(opened(fd, name, os.O_RDONLY | os.O_NONBLOCK), "rb") as stream:
        return os.fstat(stream.fileno()) == info and stream.read(1025).strip() == expected.strip()


def inspect(root, key, name, nested):
    """Count st_blocks per inode within this target. Never follow symlinks or cross mounts."""
    try:
        fd = opened(root, name, DIR_FLAGS)
    except FileNotFoundError:
        return {"status": "absent"}
    except (OSError, ValueError) as exc:
        return {"status": f"skipped: {exc}"}

    total = Usage()
    children = {}
    seen = set()
    checks = {}
    candidates = {}
    if name == "torch-dist":
        for mount, cards, run, start, end in CONVERSIONS:
            if key == mount:
                path = f"Qwen3-8B_torch_dist_a3_{COMMIT}_{cards}npu"
                candidates[path] = (cards, run, timestamp(start) - 120, timestamp(end) + 120)
    deadline = time.monotonic() + 105
    visited = 0
    issues = Counter()

    def visit(parent, prefix, group=None):
        nonlocal visited
        with os.scandir(parent) as entries:
            for entry in entries:
                visited += 1
                if visited > 250_000 or time.monotonic() > deadline:
                    raise TimeoutError("scan budget reached")
                rel = prefix + entry.name
                if CACHE / name / rel in nested:
                    issues["mounts_skipped"] += 1
                    continue
                try:
                    info = entry.stat(follow_symlinks=False)
                    if info.st_dev != base.st_dev:
                        issues["mounts_skipped"] += 1
                        continue
                    inode = (info.st_dev, info.st_ino)
                    duplicate = inode in seen
                    if info.st_nlink > 1 and not stat.S_ISDIR(info.st_mode):
                        seen.add(inode)
                    total.add(info, duplicate)
                    bucket = group
                    if bucket is None:
                        label = entry.name if stat.S_ISDIR(info.st_mode) else "(direct files)"
                        bucket = children.setdefault(label, Usage())
                    bucket.add(info, duplicate)
                    if name == "checkpoints" and rel in ("slime/" + n for n in CHECKPOINTS.get(key, [])):
                        checks[rel] = "historical job name" if stat.S_ISDIR(info.st_mode) else "unexpected type"
                    if stat.S_ISDIR(info.st_mode):
                        child = opened(parent, entry.name, DIR_FLAGS)
                        try:
                            visit(child, rel + "/", bucket)
                        finally:
                            os.close(child)
                    elif stat.S_ISREG(info.st_mode):
                        if name == "cargo" and rel == "config.toml":
                            checks[rel] = "matches Slime" if matches(parent, entry.name, CARGO_CONFIG, info) else "different or linked"
                        if name == "probe" and rel == "marker":
                            ok = (key == A2 and abs(info.st_mtime - timestamp("12-14 11:22:08")) <= 60
                                  and info.st_size == 6 and matches(parent, entry.name, b"probe\n", info))
                            checks[rel] = "matches run 49273540280" if ok else "not confirmed"
                        top, _, leaf = rel.partition("/")
                        if top in candidates and leaf == "latest_checkpointed_iteration.txt":
                            checks[rel] = "release" if matches(parent, entry.name, b"release", info) else "unexpected"
                except TimeoutError:
                    raise
                except (ValueError, OSError) as exc:
                    issues[type(exc).__name__] += 1

    try:
        base = os.fstat(fd)
        total.add(base, False)
        visit(fd, "")
    except (TimeoutError, OSError, RecursionError) as exc:
        issues[type(exc).__name__] += 1
    finally:
        os.close(fd)
    for path, (cards, run, start, end) in candidates.items():
        item = children.get(path)
        if item is None:
            continue
        ok = (item.first is not None and start <= item.first <= item.last <= end
              and checks.get(path + "/latest_checkpointed_iteration.txt") == "release"
              and not any(item.counts[k] for k in ("symlinks", "hardlinked", "special")) and not issues)
        checks[path] = f"{cards} NPU, run {run}: " + ("name/time/marker match" if ok else "unconfirmed")
    return {"status": "partial" if issues else "present", "issues": issues,
            "directory_owner": f"{base.st_uid}:{base.st_gid}", "checks": checks,
            "total": total.summary(), "children": {k: v.summary() for k, v in children.items()}}


def main():
    key = fingerprint()
    nested = {Path(line.split()[4]) for line in Path("/proc/self/mountinfo").read_text().splitlines()}
    label = os.environ["LABEL"]
    print(f"Read-only preview: {label}, mount {key}", flush=True)
    result = {}
    root = os.open(CACHE, DIR_FLAGS)
    try:
        for name in TARGETS:
            print(f"Inspecting {name}", flush=True)
            result[name] = inspect(root, key, name, nested)
    finally:
        os.close(root)

    def safe(value):
        return re.sub(r"[^a-zA-Z0-9_. /:()-]", "_", value)[:180]

    lines = [f"### Cache preview · {label} · `{key}`", "",
             "Read-only. File mtimes in UTC. Older = before 2026-12-14 11:15:28 UTC.",
             "Usage is not reclaimable space. Do not sum repeated mount IDs or parent/child rows.", "",
             "| Path | Status | Allocated GiB | Logical GiB | Files | Links (sym/hard) | Older | UID:GID | First / last |",
             "|---|---|---:|---:|---:|---|---:|---|---|"]

    def row(path, status, usage):
        u = Counter(usage)
        owners = ", ".join(sorted(usage.get("owners", {}))[:6])
        lines.append(f"| `{safe(path)}` | {safe(status)} | {u['allocated_bytes']/2**30:.6f} | "
                     f"{u['logical_bytes']/2**30:.6f} | {u['files']} | {u['symlinks']}/{u['hardlinked']} | "
                     f"{u['older_files']} | {owners} | {u['earliest']} / {u['latest']} |")

    notes = []
    for name, item in result.items():
        if "total" not in item:
            lines.append(f"| `{name}` | {safe(item['status'])} | — | — | — | — | — | — | — |")
            continue
        row(name, item["status"], item["total"])
        children = sorted(item["children"].items(), key=lambda pair: -pair[1].get("allocated_bytes", 0))
        for path, usage in children[:15]:
            row(name + "/" + path, "part of " + name, usage)
        for path, finding in item["checks"].items():
            notes.append(f"- `{safe(name + '/' + path)}` — {finding}")
        if item["issues"]:
            notes.append(f"- {name}: {dict(item['issues'])}")
    lines.extend(["", "#### Historical evidence (not proof of exclusive ownership)", "",
                  *notes, "", "Full first-level breakdown, exact byte counts and owners in cache-preview.json."])
    text = "\n".join(lines) + "\n"
    print(text)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
        stream.write(text)
    Path("cache-preview.json").write_text(
        json.dumps(dict(label=label, mount=key, directories=result), indent=2), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
