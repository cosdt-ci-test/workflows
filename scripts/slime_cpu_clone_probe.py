"""Temporary Linux CPU-only control for Slime checkpoint tensor staging."""
import argparse
import ctypes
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
    for path in sorted(Path("/sys/devices/system/node").glob("node[0-9]*/cpulist")):
        node = int(path.parent.name[4:])
        eligible = sorted(cpus & expand(read(path)))
        if eligible and (not mems or node in mems):
            nodes[node] = eligible
    return nodes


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
    return ("clone",) if method == "clone" else ("memmove", "warm_memmove")


def worker(rank, node, cpus, method, sizes, gate, folder):
    # Apply placement before importing torch and first-touching source pages.
    if cpus:
        os.sched_setaffinity(0, cpus)
    import torch
    torch.set_num_threads(1)
    if cpus and os.sched_getaffinity(0) != set(cpus):
        raise RuntimeError(f"Rank {rank} failed to retain CPU affinity for node {node}")
    stream = folder / f"rank-{rank}.jsonl"

    def record(event, **values):
        with stream.open("a") as file:
            print(json.dumps(dict(event=event, rank=rank, time=time.time(), **values)), file=file)

    record("setup", pid=os.getpid(), node=node, torch=torch.__version__,
           threads=torch.get_num_threads(), affinity=sorted(os.sched_getaffinity(0)),
           status=fields("/proc/self/status", ["Mems_allowed_list", "Cpus_allowed_list"]))
    tick = time.monotonic()
    src = [torch.full((size // 4,), rank + 1., dtype=torch.float32, device="cpu") for size in sizes]
    record("source_ready", seconds=time.monotonic() - tick)
    dst = []
    # The second memmove reuses exactly the same already touched pages.
    for op in operations(method):
        if op == "warm_memmove":
            for tensor in dst:
                tensor.zero_()
        record("ready", op=op, memory=memory() if rank == 0 else None,
               status=fields("/proc/self/status", ["VmRSS", "RssAnon", "Threads"]))
        gate.wait()
        before = usage()
        started = last = time.monotonic()
        by_size = {}
        for i, (tensor, size) in enumerate(zip(src, sizes)):
            start = time.monotonic()
            if op == "clone":
                dst.append(tensor.clone())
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
        record("copied", op=op, seconds=duration, gib_s=sum(sizes) / GIB / duration,
               start=started, by_size=by_size, memory=memory(),
               status=fields("/proc/self/status", ["VmRSS", "RssAnon", "Threads"]), **delta)
        gate.wait()
        # Validate results outside the measured section, with all destinations live.
        for a, b in zip(src, dst):
            if a.data_ptr() == b.data_ptr() or not torch.equal(a, b):
                raise RuntimeError(f"{op} rank {rank}: incorrect copy")
        record("verified", op=op)
        gate.wait()


def run_case(folder, count, nodes, method, sizes):
    folder.mkdir()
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
                next_report = now + 30
            time.sleep(0.25)
        if any(p.exitcode != 0 for p in workers):
            raise RuntimeError(f"{folder.name} worker exits: {[p.exitcode for p in workers]}")
    finally:
        for proc in workers:
            if proc.is_alive():
                proc.kill()
            proc.join()
    records = [json.loads(line) for f in sorted(folder.glob("rank-*.jsonl"))
               for line in f.read_text().splitlines()]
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
                              slow=sum(item["slow"] for e in copied for item in e["by_size"].values()),
                              minor_faults=sum(e["minor_faults"] for e in copied),
                              major_faults=sum(e["major_faults"] for e in copied)))
    return summaries


def report(result):
    (LOGS / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [f"### Slime CPU clone · {result['mode']} · {result['status']}",
             f"{result['bytes_per_process']/GIB:.3f} GiB per process · 1 PyTorch thread · "
             f"{len(result['nodes'])} eligible NUMA nodes", "",
             "| Processes | Affinity | Copy | Min s | Median s | Max s | Finish gap s | Copies ≥ 2 s | Minor faults | Major faults |",
             "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in result["cases"]:
        lines.append(("| {processes} | {affinity} | {method} | {min_s:.3f} | {median_s:.3f} | "
                      "{max_s:.3f} | {finish_gap_s:.3f} | {slow} | {minor_faults} | {major_faults} |").format(**row))
    lines += ["", "Finish gap is the difference between the earliest and latest copy completion. "
              "Fault counts are summed across processes. Node affinity restricts CPUs before first touch. "
              "No memory binding, NPU transfers, HCCL or checkpoint writes are included."]
    if result.get("warning"):
        lines.extend(["", result["warning"]])
    summary = "\n".join(lines) + "\n"
    (LOGS / "summary.md").write_text(summary)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as out:
            out.write(summary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Use reduced tensors for local testing")
    args = parser.parse_args()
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
                  bytes_per_process=sum(sizes), tensors=len(sizes), memory=memory(), cases=[])
    if len(nodes) < 2:
        result["warning"] = "Fewer than two eligible nodes. Cross-node placement cannot be compared."
        print("::warning::" + result["warning"])
    print(json.dumps({k: v for k, v in result.items() if k not in ("memory", "cpus", "nodes")}))
    try:
        # Fresh processes for each cold case. Run the paired eight-rank cases first.
        for count in (8, 1):
            for bound in (False, True):
                if bound and not nodes:
                    continue
                for method in (("memmove", "clone") if bound else ("clone", "memmove")):
                    name = f"{count}-{'node' if bound else 'default'}-{method}"
                    print(f"Starting {name}", flush=True)
                    result["current_case"] = name
                    (LOGS / "result.json").write_text(json.dumps(result, indent=2) + "\n")
                    rows = run_case(LOGS / name, count, nodes if bound else {}, method, sizes)
                    result["cases"].extend(rows)
                    print(json.dumps(rows), flush=True)
        result.pop("current_case")
        result["status"] = "PASS" if len(nodes) >= 2 else "PARTIAL"
    except Exception as error:
        result.update(status="FAIL", error=str(error))
        raise
    finally:
        report(result)


if __name__ == "__main__":
    main()
