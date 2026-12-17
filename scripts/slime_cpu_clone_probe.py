"""Temporary Linux CPU-only control for Slime checkpoint tensor staging."""
import argparse
import ctypes
import hashlib
import json
import multiprocessing as mp
import os
import resource
import runpy
import statistics
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

GIB = 1 << 30
# Synthetic float32 optimizer states. Match the observed CPU bytes per TP=8
# rank in run 49970017723, including the 298 MiB, 48 MiB and 16 KiB copies.
LAYER = [12 << 20, 8 << 20, 48 << 20, 24 << 20, 16384, 16384, 512, 512]
SIZES = ([298 << 20] + LAYER * 36 + [16384, 298 << 20]) * 3
LOGS = Path(os.environ.get("PROBE_LOGS", "slime-cpu-clone-logs")).resolve()
CG = Path("/sys/fs/cgroup")
V1 = (CG / "memory/memory.usage_in_bytes").is_file()
NODE_ROOT = Path("/sys/devices/system/node")
THP_ROOT = Path("/sys/kernel/mm/transparent_hugepage")
AFFINITY_EXIT = 42


class AffinityError(RuntimeError):
    """Placement could not be verified, so exclude this worker group."""


def read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def fields(path, keys):
    values = {}
    for line in read(path).splitlines():
        key, _, value = line.partition(":")
        if key in keys:
            values[key] = value.strip()
    return values


def expand(spec):
    ids = set()
    for part in spec.split(","):
        if part:
            lo, _, hi = part.partition("-")
            ids.update(range(int(lo), int(hi or lo) + 1))
    return ids


def topology():
    cpus = os.sched_getaffinity(0)
    mems = expand(fields("/proc/self/status", ["Mems_allowed_list"]).get("Mems_allowed_list", ""))
    nodes = {}
    for path in sorted(NODE_ROOT.glob("node[0-9]*/cpulist")):
        node = int(path.parent.name[4:])
        eligible = sorted(cpus & expand(read(path)))
        if eligible and (not mems or node in mems):
            nodes[node] = eligible
    return nodes


def fingerprint(value):
    return hashlib.sha256(value.encode()).hexdigest()[:12] if value else None


def round_environment():
    # A container runtime may mask or virtualize boot_id. Never log the raw IDs.
    return {
        "pod_hash": fingerprint(os.uname().nodename),
        "boot_hash": fingerprint(read("/proc/sys/kernel/random/boot_id")),
        "page_bytes": os.sysconf("SC_PAGE_SIZE"),
        "thp": {name: read(THP_ROOT / name) or None
                for name in ("enabled", "defrag", "shmem_enabled", "hpage_pmd_size")},
        "cpus": sorted(os.sched_getaffinity(0)),
        "memory_nodes": fields("/proc/self/status", ["Mems_allowed_list"]).get("Mems_allowed_list"),
    }


def host_sample():
    # These counters cover the whole machine, including other Pods.
    counters = {}
    for line in read("/proc/vmstat").splitlines():
        key, _, value = line.partition(" ")
        if key.startswith(("compact_", "allocstall", "thp_fault_", "thp_collapse_",
                           "pgscan_", "pgsteal_", "pgmajfault", "numa_")) and value.strip().isdigit():
            counters[key] = int(value)
    nodes = {}
    for path in sorted(NODE_ROOT.glob("node[0-9]*/meminfo")):
        stats = {}
        for line in read(path).splitlines():
            label, _, value = line.partition(":")
            key = label.rsplit(" ", 1)[-1]
            if key in ("MemFree", "MemTotal", "AnonPages", "FilePages", "AnonHugePages"):
                stats[key] = int(value.split()[0])
        nodes[path.parent.name] = stats
    return dict(time=time.time(), monotonic=time.monotonic(), vmstat=counters,
                node_kib=nodes, memory=memory())


def memory():
    base = CG / "memory" if V1 else CG
    stats = read(base / "memory.stat").splitlines()
    return {
        "host_kib": {k: int(v.split()[0]) for k, v in fields(
            "/proc/meminfo", ["MemFree", "MemAvailable", "Dirty", "Writeback", "SwapFree"]).items()},
        "host_pressure": read("/proc/pressure/memory"),
        "usage": read(base / ("memory.usage_in_bytes" if V1 else "memory.current")),
        "limit": read(base / ("memory.limit_in_bytes" if V1 else "memory.max")),
        "events": read(base / ("memory.failcnt" if V1 else "memory.events")),
        "pressure": read(base / "memory.pressure"),
        "numa": read(base / "memory.numa_stat"),
        "reclaim": [s for s in stats if s.startswith(("pgscan", "pgsteal", "pgmajfault", "workingset_refault"))],
        "cpu_stat": read(CG / ("cpu/cpu.stat" if V1 else "cpu.stat")),
    }


def guard_memory(snapshot, payload, workers):
    # All sources and destinations coexist. Reserve headroom for Python,
    # libtorch, thread pools and the rest of the Pod.
    overhead = GIB if payload >= GIB else 384 << 20
    needed = workers * (2 * payload + overhead) + 2 * GIB
    available = snapshot["host_kib"].get("MemAvailable", 0) * 1024
    if snapshot["limit"].isdigit() and snapshot["usage"].isdigit():
        available = min(available, int(snapshot["limit"]) - int(snapshot["usage"]))
    if available < needed:
        raise RuntimeError(f"Need {needed/GIB:.1f} GiB including headroom, available {available/GIB:.1f} GiB")


def usage():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return dict(user_s=r.ru_utime, system_s=r.ru_stime, minor_faults=r.ru_minflt,
                major_faults=r.ru_majflt, voluntary=r.ru_nvcsw, involuntary=r.ru_nivcsw)


def operations(method):
    return ("clone", "warm_copy_") if method == "clone" else ("memmove", "warm_memmove")


def case_order(round_id):
    # Four rounds balance both the method order and the affinity order.
    methods = ("clone", "memmove") if round_id <= 2 else ("memmove", "clone")
    bindings = (False, True) if round_id % 2 else (True, False)
    for count in (8, 1):
        for method in methods:
            for bound in bindings:
                yield count, method, bound


def worker(rank, node, cpus, method, sizes, gate, folder):
    stream = folder / f"rank-{rank}.jsonl"

    def record(event, **values):
        with stream.open("a") as file:
            print(json.dumps(dict(event=event, rank=rank, time=time.time(), **values)), file=file)

    def check_affinity(stage, bind=False):
        error = None
        actual = None
        if bind:
            try:
                os.sched_setaffinity(0, cpus)
            except OSError as exc:
                error = f"sched_setaffinity: {exc}"
        try:
            actual = sorted(os.sched_getaffinity(0))
        except OSError as exc:
            error = error or f"sched_getaffinity: {exc}"
        status = fields("/proc/thread-self/status", ["Mems_allowed_list", "Cpus_allowed_list"])
        if cpus and not error:
            missing = sorted(set(cpus) - set(actual))
            extra = sorted(set(actual) - set(cpus))
            if missing or (stage != "before_bind" and extra):
                error = f"missing CPUs {missing}, extra CPUs {extra}"
        record("affinity", stage=stage, node=node, requested=cpus, actual=actual,
               status=status, error=error)
        if error:
            # The parent reaps peers blocked at the barrier before starting another group.
            raise SystemExit(AFFINITY_EXIT)
        return actual

    # Apply placement before importing torch and first-touching source pages.
    check_affinity("before_bind")
    if cpus:
        check_affinity("after_bind", bind=True)
    import torch
    check_affinity("after_import")
    torch.set_num_threads(1)
    affinity = check_affinity("after_set_num_threads")

    def snapshot(op, phase):
        # Hold all workers with their buffers live while rank 0 samples the host.
        gate.wait()
        if rank == 0:
            with (folder / "host.jsonl").open("a") as file:
                print(json.dumps(dict(op=op, phase=phase, **host_sample())), file=file)
        gate.wait()

    record("setup", pid=os.getpid(), node=node, torch=torch.__version__,
           threads=torch.get_num_threads(), affinity=affinity,
           status=fields("/proc/self/status", ["Mems_allowed_list", "Cpus_allowed_list"]))
    snapshot("source", "before")
    tick = time.monotonic()
    src = [torch.full((size // 4,), rank + 1., dtype=torch.float32, device="cpu") for size in sizes]
    record("source_ready", seconds=time.monotonic() - tick)
    dst = []
    # Both warm controls reuse the first copy's destination, without another allocation.
    for op in operations(method):
        if op.startswith("warm_"):
            for tensor in dst:
                tensor.zero_()
        if cpus:
            check_affinity(f"before_{op}")
        record("ready", op=op, status=fields("/proc/self/status", ["VmRSS", "RssAnon", "Threads"]))
        snapshot(op, "before")
        before = usage()
        started = last = time.monotonic()
        by_size = {}
        for i, (tensor, size) in enumerate(zip(src, sizes)):
            start = time.monotonic()
            if op == "clone":
                dst.append(tensor.clone())
            elif op == "warm_copy_":
                dst[i].copy_(tensor)
            else:
                if op == "memmove":
                    dst.append(torch.empty_like(tensor))
                ctypes.memmove(dst[i].data_ptr(), tensor.data_ptr(), size)
            now = time.monotonic()
            elapsed = now - start
            item = by_size.setdefault(size, {"count": 0, "total_s": 0., "max_s": 0., "slow": 0})
            item["count"] += 1
            item["total_s"] += elapsed
            item["max_s"] = max(item["max_s"], elapsed)
            item["slow"] += int(elapsed >= 2)
            if elapsed >= 2 or now - last >= 15:
                record("progress", op=op, completed=i + 1, size=size, copy_s=elapsed,
                       elapsed_s=now - started, usage=usage(), memory=memory() if rank == 0 else None)
                last = now
        duration = time.monotonic() - started
        delta = {k: v-before[k] for k, v in usage().items()}
        if cpus:
            check_affinity(f"after_{op}")
        record("copied", op=op, seconds=duration, gib_s=sum(sizes) / GIB / duration,
               start=started, by_size=by_size, memory=memory(),
               status=fields("/proc/self/status", ["VmRSS", "RssAnon", "Threads"]), **delta)
        snapshot(op, "after")
        # Validate results outside the measured section, with all destinations live.
        for a, b in zip(src, dst):
            if a.data_ptr() == b.data_ptr() or not torch.equal(a, b):
                raise RuntimeError(f"{op} rank {rank}: incorrect copy")
        record("verified", op=op)
        gate.wait()


def host_changes(before, after):
    changes = {key: value - before["vmstat"][key] for key, value in after["vmstat"].items()
               if key in before["vmstat"] and value >= before["vmstat"][key]}
    return {
        "free_kib": [s["memory"]["host_kib"].get("MemFree") for s in (before, after)],
        "node_free_kib": {k: [before["node_kib"][k].get("MemFree"), v.get("MemFree")]
                          for k, v in after["node_kib"].items() if k in before["node_kib"]},
        "vmstat_delta": changes,
    }


def run_case(folder, count, nodes, method, sizes):
    folder.mkdir(parents=True)
    guard_memory(memory(), sum(sizes), count)
    ctx = mp.get_context("spawn")
    gate = ctx.Barrier(count, timeout=1200)
    workers = []
    start = time.monotonic()
    next_report = start + 30
    try:
        for rank in range(count):
            node = list(nodes)[rank % len(nodes)] if nodes else None
            args = (rank, node, nodes.get(node), method, sizes, gate, folder)
            proc = ctx.Process(target=worker, args=args)
            proc.start()
            workers.append(proc)
        while any(p.is_alive() for p in workers):
            if any(p.exitcode not in (None, 0) for p in workers):
                break
            now = time.monotonic()
            if now - start > 1800:
                raise TimeoutError(f"{folder.name} exceeded 30 minutes")
            if now >= next_report:
                print(f"{folder.name}: {now-start:.0f}s elapsed", flush=True)
                with (folder / "progress.jsonl").open("a") as file:
                    print(json.dumps(host_sample()), file=file)
                next_report = now + 30
            time.sleep(0.25)
        exits = [p.exitcode for p in workers]
        if AFFINITY_EXIT in exits and all(code in (None, 0, AFFINITY_EXIT) for code in exits):
            reasons = []
            for rank, code in enumerate(exits):
                if code == AFFINITY_EXIT:
                    last = json.loads((folder / f"rank-{rank}.jsonl").read_text().splitlines()[-1])
                    if last["event"] != "affinity" or not last["error"]:
                        raise RuntimeError(f"Unexpected worker exit for rank {rank}")
                    reasons.append(f"Rank {rank}, node {last['node']}, {last['stage']}: {last['error']}")
            raise AffinityError("; ".join(reasons))
        if any(code != 0 for code in exits):
            raise RuntimeError(f"{folder.name} worker exits: {exits}")
    finally:
        for proc in workers:
            if proc.is_alive():
                proc.kill()
            proc.join()
    records = [json.loads(line) for f in sorted(folder.glob("rank-*.jsonl"))
               for line in f.read_text().splitlines()]
    samples = [json.loads(line) for line in (folder / "host.jsonl").read_text().splitlines()]
    host = {(s["op"], s["phase"]): s for s in samples}
    summaries = []
    for op in operations(method):
        copied = [e for e in records if e["event"] == "copied" and e["op"] == op]
        verified = {e["rank"] for e in records if e["event"] == "verified" and e["op"] == op}
        if len(copied) != count or verified != set(range(count)):
            raise RuntimeError(f"{folder.name}: incomplete {op} samples")
        times = [e["seconds"] for e in copied]
        finish = [e["start"] + e["seconds"] for e in copied]
        summaries.append(dict(processes=count, affinity="node" if nodes else "default", method=op,
                              min_s=min(times), median_s=statistics.median(times), max_s=max(times),
                              finish_gap_s=max(finish) - min(finish),
                              system_s=sum(e["system_s"] for e in copied),
                              user_s=sum(e["user_s"] for e in copied),
                              host=host_changes(host[op, "before"], host[op, "after"]),
                              slow=sum(item["slow"] for e in copied for item in e["by_size"].values()),
                              minor_faults=sum(e["minor_faults"] for e in copied),
                              major_faults=sum(e["major_faults"] for e in copied)))
    return summaries


def report(result):
    (LOGS / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    env = result["rounds"][0]
    lines = [f"### Slime CPU clone · {result['mode']} · {result['status']}",
             f"{result['bytes_per_process']/GIB:.3f} GiB per process · 1 PyTorch thread · "
             f"{len(result['nodes'])} eligible NUMA nodes · {result['requested_rounds']} rounds",
             f"Pod hash `{env['pod_hash']}` · boot hash `{env['boot_hash'] or 'unavailable'}` · "
             f"THP `{env['thp']['enabled'] or 'unavailable'}`", "",
             "#### Eight-process clone · execution order", "",
             "| Round | Affinity | Median s | Max s | Finish gap s | Kernel CPU s | Free GiB before → after | "
             "Compact stalls | Alloc stalls | THP alloc / fallback |",
             "|---:|---|---:|---:|---:|---:|---|---:|---:|---:|"]
    for row in result["cases"]:
        if row["method"] != "clone" or row["processes"] != 8:
            continue
        d = row["host"]["vmstat_delta"]
        stalls = [v for k, v in d.items() if k.startswith("allocstall_")]
        alloc = d.get("allocstall", sum(stalls) if stalls else "—")
        free = " → ".join(f"{n/2**20:.1f}" if n is not None else "—" for n in row["host"]["free_kib"])
        lines.append(f"| {row['round']} | {row['affinity']} | {row['median_s']:.3f} | {row['max_s']:.3f} "
                     f"| {row['finish_gap_s']:.3f} | {row['system_s']:.3f} | {free} "
                     f"| {d.get('compact_stall', '—')} | {alloc} "
                     f"| {d.get('thp_fault_alloc', '—')} / {d.get('thp_fault_fallback', '—')} |")
    lines += ["", "VM counters are host-wide changes during each copy window. Other workloads can contribute. "
              "Kernel CPU time is summed across workers. Missing counters are shown as —.", "",
              "<details><summary>All copy results by round</summary>", "",
              "| Round | Processes | Affinity | Copy | Min s | Median s | Max s | Finish gap s | Copies ≥ 2 s | Minor faults | Major faults |",
              "|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in result["cases"]:
        lines.append(("| {round} | {processes} | {affinity} | {method} | {min_s:.3f} | {median_s:.3f} | "
                      "{max_s:.3f} | {finish_gap_s:.3f} | {slow} | {minor_faults} | {major_faults} |").format(**row))
    lines += ["", "</details>", "", "Finish gap is the difference between the earliest and latest copy completion. "
              "Fault counts are summed across processes. Node affinity restricts CPUs before first touch. "
              "No memory binding, NPU transfers, HCCL or checkpoint writes are included."]
    if result.get("warning"):
        lines.extend(["", result["warning"]])
    if result["invalid_groups"]:
        lines.extend(["", "#### Excluded groups (not included in timing statistics)", ""])
        for group in result["invalid_groups"]:
            lines.append(f"- `{group['path']}` ({', '.join(group['operations'])}) — {group['reason']}")
        lines.append(f"\nValid measurements: {len(result['cases'])}. See rank logs for CPU masks.")
    summary = "\n".join(lines) + "\n"
    (LOGS / "summary.md").write_text(summary)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as out:
            out.write(summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Use reduced tensors for local testing")
    args = parser.parse_args()
    rounds = int(os.getenv("PROBE_ROUNDS", "1"))
    if not 1 <= rounds <= 4:
        parser.error("PROBE_ROUNDS must be between 1 and 4")
    sizes = [max(4, x // 1024) for x in SIZES] if args.smoke else SIZES
    nodes = topology()
    LOGS.mkdir(parents=True, exist_ok=True)
    os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    versions = {}
    for package in ("torch", "torch-npu", "slime", "sglang"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    helper = Path(__file__).resolve().parents[1] / "doc-test/slime/checkpoint_trace.py"
    storage = runpy.run_path(str(helper))["checkpoint_environment"](Path("/root/.cache"))
    result = dict(status="RUNNING", mode=os.getenv("INSTALL_MODE", "local"), smoke=args.smoke,
                  slime_commit=os.getenv("SLIME_ASCEND_COMMIT"), versions=versions, python=sys.version,
                  cpus=sorted(os.sched_getaffinity(0)), nodes=nodes, storage=storage,
                  requested_rounds=rounds, rounds=[], invalid_groups=[],
                  bytes_per_process=sum(sizes), tensors=len(sizes), memory=memory(), cases=[])
    if len(nodes) < 2:
        result["warning"] = "Fewer than two eligible nodes. Cross-node placement cannot be compared."
        print("::warning::" + result["warning"])
    print(json.dumps({k: v for k, v in result.items() if k not in ("memory", "cpus", "nodes")}))
    try:
        for round_id in range(1, rounds + 1):
            env = round_environment()
            result["rounds"].append(dict(round=round_id, **env))
            print(f"Round {round_id}/{rounds} · Pod {env['pod_hash']} · boot {env['boot_hash']}", flush=True)
            for count, method, bound in case_order(round_id):
                name = f"round-{round_id:02d}/{count}-{'node' if bound else 'default'}-{method}"
                print(f"Starting {name}", flush=True)
                result["current_case"] = name
                (LOGS / "result.json").write_text(json.dumps(result, indent=2) + "\n")
                # The Pod's allowed CPU set can change while the probe runs.
                current = topology()
                try:
                    if bound and not current:
                        raise AffinityError("No eligible NUMA node in the current CPU and memory masks")
                    rows = run_case(LOGS / name, count, current if bound else {}, method, sizes)
                except AffinityError as exc:
                    result["invalid_groups"].append(dict(path=name, operations=operations(method),
                                                         reason=str(exc), nodes=current))
                    print(f"::warning::Excluded {name}: {exc}", flush=True)
                    continue
                for row in rows:
                    row["round"] = round_id
                    print(json.dumps({k: v for k, v in row.items() if k != "host"}), flush=True)
                result["cases"].extend(rows)
        result.pop("current_case")
        result["status"] = "PARTIAL" if result["invalid_groups"] or result.get("warning") else "PASS"
    except Exception as error:
        result.update(status="FAIL", error=str(error))
        raise
    finally:
        report(result)


if __name__ == "__main__":
    main()
