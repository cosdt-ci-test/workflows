"""Read-only audit of legacy doc-test directory names visible to an ARC job."""
import hashlib
import os
from pathlib import Path
import stat
import time


def mounts():
    table = {}
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        left, right = line.split(" - ", 1)
        root, target, flags = left.split()[3:6]
        fs, source = right.split()[:2]
        # Match the previous cache probe without exposing internal server names.
        fingerprint = hashlib.sha256(f"{source}:{root}".encode()).hexdigest()[:12]
        table[Path(target.replace(r"\040", " "))] = (fs, flags.split(",")[0], fingerprint, root)
    return table


def size(n):
    return f"{n / 2**30:.3f} GiB ({n:,} B)"


def usage(path, device, table, deadline):
    """Count local blocks once per inode, never descend into links or other mounts."""
    seen = set()
    blocks = logical = files = links = errors = 0

    def count(info):
        nonlocal blocks, logical, files, links
        if info.st_nlink > 1 and not stat.S_ISDIR(info.st_mode):
            if info.st_ino in seen:
                return
            seen.add(info.st_ino)
        blocks += info.st_blocks * 512
        if stat.S_ISREG(info.st_mode):
            logical += info.st_size
            files += 1
        if stat.S_ISLNK(info.st_mode):
            links += 1

    def failed(_):
        nonlocal errors
        errors += 1

    for directory, dirs, names, fd in os.fwalk(path, follow_symlinks=False, onerror=failed):
        count(os.fstat(fd))
        children = dirs.copy()
        dirs.clear()
        for name in children + names:
            if time.monotonic() >= deadline:
                return "partial: time limit", blocks, logical, files, links
            try:
                info = os.stat(name, dir_fd=fd, follow_symlinks=False)
            except OSError as exc:
                failed(exc)
                continue
            if info.st_dev != device or Path(directory) / name in table:
                errors += 1
            elif stat.S_ISDIR(info.st_mode):
                dirs.append(name)
            else:
                count(info)
    status = f"partial: {errors} errors or excluded mounts" if errors else "present"
    return status, blocks, logical, files, links


def inspect(path, table, deadline):
    for parent in reversed(path.parents):
        try:
            mode = parent.lstat().st_mode
        except FileNotFoundError:
            return f"parent unavailable: {parent}"
        if not stat.S_ISDIR(mode):
            return f"parent not a directory or symlink: {parent}"
    try:
        info = path.lstat()
    except FileNotFoundError:
        return "absent under visible parent"
    if not stat.S_ISDIR(info.st_mode):
        return "symlink (not followed)" if stat.S_ISLNK(info.st_mode) else "not a directory"
    if path in table:
        return "mount point (not scanned)"
    status, blocks, logical, files, links = usage(path, info.st_dev, table, deadline)
    return (f"{status} | {size(blocks)} | {size(logical)} | {files} | {links} | "
            f"{info.st_uid}:{info.st_gid} | {info.st_dev}:{info.st_ino}")


def main():
    table = mounts()
    report = [f"### Cache directory audit · {os.environ['PROBE_LABEL']}",
              f"Runner `{os.getenv('RUNNER_NAME', 'unknown')}`", "",
              "Container view only. A missing parent does not establish host-side absence.",
              "Counts exclude symlink targets and nested mounts. Do not sum across jobs or aliases.", ""]
    for path in (Path("/data/ci-cache"), Path("/root/.cache")):
        mount = next(p for p in (path, *path.parents) if p in table)
        fs, mode, key, root = table[mount]
        report.append(f"- `{path}`: mount `{mount}`, {fs} {mode}, ID `{key}`, "
                      f"mount root matches a legacy name: {Path(root).name in ('doc-test', 'doc-test-probe')}")
    report += ["", "| Directory | Status | Allocated | File sizes | Files | Links | UID:GID | Device:inode |",
               "|---|---|---:|---:|---:|---:|---|---|"]
    deadline = time.monotonic() + 600
    for base in (Path("/data/ci-cache"), Path("/root/.cache"), Path("/root/.cache/cosdt-ci-test")):
        for name in ("doc-test", "doc-test-probe"):
            path = base / name
            try:
                row = inspect(path, table, deadline)
            except OSError as exc:
                row = f"{type(exc).__name__} (errno {exc.errno})"
            report.append(f"| `{path}` | {row} |")
    # Previous probes wrote a tiny marker. Never enumerate the shared cache root.
    marker = Path("/root/.cache/probe/marker")
    try:
        present = marker.parent.resolve() == marker.parent and stat.S_ISREG(marker.lstat().st_mode)
        status = "regular file" if present else "not a regular file or symlinked parent"
    except OSError as exc:
        status = type(exc).__name__
    report += ["", f"Earlier probe marker `{marker}`: {status}"]
    text = "\n".join(report) + "\n"
    print(text)
    Path("cache-probe.md").write_text(text, encoding="utf-8")
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
        summary.write(text)


if __name__ == "__main__":
    main()
