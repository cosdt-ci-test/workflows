"""Per-rank checkpoint diagnostics for Slime pip and Docker jobs."""
import ast
import hashlib
import json
from contextlib import ExitStack, contextmanager
from pathlib import Path

MODULE = Path("/workspace/Megatron-LM/megatron/core/dist_checkpointing/strategies/async_utils.py")
# MegatronAdaptor registers this function over FileSystemWriterAsync.preload_tensors.
ADAPTOR = Path("/workspace/MegatronAdaptor/megatron_adaptor/patches/megatron/megatron_basic.py")


def checkpoint_environment(directory):
    """Match the cache probe's ID without logging storage endpoints or export paths."""
    info = {}
    try:
        mounts = Path("/proc/self/mountinfo").read_text().splitlines()
        parents = (directory, *directory.parents)
        nearest = len(parents)
        for line in mounts:
            left, right = line.split(" - ", 1)
            root, target = left.split()[3:5]
            mount = Path(target.replace(r"\040", " "))
            if mount not in parents or parents.index(mount) >= nearest:
                continue
            nearest = parents.index(mount)
            fs, source = right.split()[:2]
            info["fs"] = fs
            info["mount_id"] = hashlib.sha256(f"{source}:{root}".encode()).hexdigest()[:12]
    except (OSError, ValueError):
        pass
    nodes = {}
    for path in Path("/sys/devices/system/node").glob("node[0-9]*/cpulist"):
        try:
            nodes[path.parent.name] = path.read_text().strip()
        except OSError:
            pass
    info["numa_cpus"] = nodes
    return info


# Insert inside execute_sync so Ray workers write independently of Ray log deduplication.
PROBE = """
import os as _os
import time as _time
import json as _json
from pathlib import Path as _Path
from contextlib import contextmanager as _contextmanager
_rank = torch.distributed.get_rank()

def _read(path):
    try:
        return _Path(path).read_text().strip()
    except OSError:
        return ""

def _resources():
    fields = dict(cpu_seconds=_time.process_time())
    try:
        import resource
        usage = resource.getrusage(resource.RUSAGE_SELF)
        fields.update(minor_faults=usage.ru_minflt, major_faults=usage.ru_majflt)
    except (ImportError, OSError):
        pass
    for line in _read("/proc/thread-self/status").splitlines():
        key, _, value = line.partition(":")
        if key in ("Cpus_allowed_list", "Mems_allowed_list", "VmRSS", "RssAnon", "Threads"):
            fields[key] = value.strip()
    # /proc/*/stat fields after the command name start at field 3 (state).
    thread = _read("/proc/thread-self/stat").rpartition(")")[2].split()
    if len(thread) > 36 and thread[36].isdigit():
        fields["cpu"] = int(thread[36])  # field 39, last CPU used by this thread
    for line in _read("/proc/meminfo").splitlines():
        key, _, value = line.partition(":")
        if key in ("MemAvailable", "MemFree", "SwapFree", "Dirty", "Writeback"):
            fields[key] = value.strip()
    for key, path in {
        "schedstat": "/proc/thread-self/schedstat",
        "host_memory_pressure": "/proc/pressure/memory",
        "memory_current": "/sys/fs/cgroup/memory.current",
        "memory_limit": "/sys/fs/cgroup/memory.max",
        "memory_pressure": "/sys/fs/cgroup/memory.pressure",
        "memory_events": "/sys/fs/cgroup/memory.events",
        "cpu_stat": "/sys/fs/cgroup/cpu.stat",
        "memory_v1": "/sys/fs/cgroup/memory/memory.usage_in_bytes",
        "memory_limit_v1": "/sys/fs/cgroup/memory/memory.limit_in_bytes",
        "memory_failcnt_v1": "/sys/fs/cgroup/memory/memory.failcnt",
        "cpu_stat_v1": "/sys/fs/cgroup/cpu/cpu.stat",
    }.items():
        value = _read(path)
        if value:
            fields[key] = value
    # cgroup v1 may expose reclaim counters even when memory.pressure is absent.
    base = "/sys/fs/cgroup/memory/" if "memory_v1" in fields else "/sys/fs/cgroup/"
    numa = _read(base + "memory.numa_stat")
    fields["cgroup_numa"] = [line for line in numa.splitlines()
                             if line.startswith(("anon ", "anon=", "file ", "file="))]
    counters = _read(base + "memory.stat")
    fields["cgroup_reclaim"] = [line for line in counters.splitlines()
                                if line.startswith(("pgscan", "pgsteal", "workingset_refault",
                                                    "pgmajfault ", "total_pgmajfault "))]
    return fields

def _event(stage, event, **fields):
    try:
        if stage in ("preload", "write"):
            fields.update(_resources())
        row = dict(rank=_rank, pid=_os.getpid(), stage=stage, event=event,
                   timestamp=_time.time(), monotonic=_time.monotonic(), **fields)
        line = _json.dumps(row)
        with open(_trace_dir + f"/rank-{_rank}.jsonl", "a") as stream:
            print(line, file=stream)
        print("[checkpoint]", line, flush=True)
    except OSError:
        pass

@_contextmanager
def _phase(stage):
    _event(stage, "enter")
    start = _time.monotonic()
    try:
        yield
    except BaseException as error:
        _event(stage, "error", seconds=_time.monotonic()-start, error=str(error)[:500])
        raise
    else:
        _event(stage, "exit", seconds=_time.monotonic()-start)

_preload = getattr(self.preload_fn, "func", self.preload_fn)
_event("execute_sync", "enter", backend=str(torch.distributed.get_backend()),
       preload_module=getattr(_preload, "__module__", None),
       world_size=torch.distributed.get_world_size(),
       settings={k: _os.getenv(k) for k in ("ASCEND_RT_VISIBLE_DEVICES", "HCCL_CONNECT_TIMEOUT",
                 "HCCL_EXEC_TIMEOUT", "HCCL_SOCKET_IFNAME", "HCCL_NPU_SOCKET_PORT_RANGE",
                 "SGLANG_CACHE_DIR", "TRITON_CACHE_DIR", "LOCAL_RANK", "CPU_AFFINITY_CONF")})
"""


def instrument_preload(source, trace_dir):
    """Time the adaptor's synchronous device copies, CPU clones and original sync."""
    copies = {"d2h": 'tensor.to("cpu", non_blocking=False)', "clone": "tensor.clone()"}
    sync = "torch.cuda.synchronize()"
    start = source.index("def preload_tensors(")
    end = source.index("\n    return result", start)
    body = source[start:end]
    if any(body.count(expr) != 1 for expr in (*copies.values(), sync, "    result = []")):
        raise ValueError("Unexpected MegatronAdaptor preload_tensors implementation")
    setup = """
    import json
    import os
    import time
    rank = torch.distributed.get_rank()
    stats = dict(rank=rank, pid=os.getpid(), tensors=0, nbytes=0, copy_s=0., max_copy_s=0.,
                 d2h_s=0., d2h_bytes=0, clone_s=0., clone_bytes=0, sync_s=None)

    def report(stage, **fields):
        try:
            # Include progress even for ranks killed before preload returns.
            import resource
            usage = resource.getrusage(resource.RUSAGE_SELF)
            fields.update(minor_faults=usage.ru_minflt, major_faults=usage.ru_majflt)
        except (ImportError, OSError):
            pass
        try:
            with open(_trace_dir + f"/transfer-{rank}.jsonl", "a") as log:
                print(json.dumps(dict(stats, stage=stage, monotonic=time.monotonic(),
                                      cpu_s=time.process_time(), **fields)), file=log)
        except OSError as error:
            print(f"Cannot write checkpoint transfer trace: {error}", flush=True)

    # Sample progress in case a peer times out before preload returns.
    last_report = 0.

    def timed_copy(kind, tensor, copy):
        nonlocal last_report
        size = tensor.numel() * tensor.element_size()
        now = time.monotonic()
        if not stats[kind + "_bytes"] or now - last_report >= 10:
            report("copy_enter", kind=kind, size=size)
            last_report = now
        tick = time.monotonic()
        output = copy()
        elapsed = time.monotonic() - tick
        stats["tensors"] += 1
        stats["nbytes"] += size
        stats["copy_s"] += elapsed
        stats["max_copy_s"] = max(stats["max_copy_s"], elapsed)
        stats[kind + "_s"] += elapsed
        stats[kind + "_bytes"] += size
        if elapsed >= 2:
            report("slow_copy", kind=kind, seconds=elapsed, size=size)
        return output

    report("start", module=__name__)
"""
    pos = body.index("    result = []")
    body = body[:pos] + f"    _trace_dir = {str(trace_dir)!r}\n" + setup + body[pos:]
    for kind, expr in copies.items():
        body = body.replace(expr, f'timed_copy("{kind}", tensor, lambda: {expr})')
    body = body.replace(sync, '''report("sync_enter")
        tick = time.monotonic()
        torch.cuda.synchronize()
        stats["sync_s"] = time.monotonic() - tick
    report("done")''')
    patched = source[:start] + body + source[end:]
    compile(patched, str(ADAPTOR), "exec")
    return patched


def instrument(source, trace_dir):
    tree = ast.parse(source)
    method = next(node for node in ast.walk(tree)
                  if isinstance(node, ast.FunctionDef) and node.name == "execute_sync")
    phases = {"self.preload_fn": "preload", "self.async_fn": "write",
              "torch.distributed.barrier": "barrier", "finalize_fn": "finalize"}
    found = set()
    lines = source.splitlines(keepends=True)
    for node in ast.walk(method):
        if not isinstance(node, (ast.Assign, ast.Expr)):
            continue
        call = node.value
        if not isinstance(call, ast.Call):
            continue
        phase = phases.get(ast.unparse(call.func))
        if phase:
            found.add(phase)
            start = node.lineno - 1
            lines[start] = (" " * node.col_offset + f'with _phase("{phase}"):\n'
                            + "    " + lines[start])
    if found != set(phases.values()):
        raise ValueError(f"Unexpected Megatron execute_sync layout: {found}")
    first = method.body[0]
    prefix = " " * first.col_offset
    setup = f"_trace_dir = {str(trace_dir)!r}\n" + PROBE
    lines.insert(first.lineno - 1, "".join(prefix + line + "\n" for line in setup.splitlines()))
    result = "".join(lines)
    compile(result, str(MODULE), "exec")
    return result


@contextmanager
def trace_save(log_dir, directory, meta):
    trace_dir = log_dir / "checkpoint-trace"
    trace_dir.mkdir(exist_ok=True)
    meta["checkpoint_environment"] = checkpoint_environment(directory)
    print("Checkpoint environment:", json.dumps(meta["checkpoint_environment"]), flush=True)
    try:
        with ExitStack() as restore:
            for module, patch in ((MODULE, instrument), (ADAPTOR, instrument_preload)):
                try:
                    original = module.read_text()
                    patched = patch(original, trace_dir)
                except (OSError, ValueError, SyntaxError, StopIteration) as error:
                    print(f"::warning::Checkpoint trace unavailable for {module.name}: {error}", flush=True)
                    continue
                restore.callback(module.write_text, original)
                module.write_text(patched)
            yield
    finally:
        files = {}
        for path in directory.rglob("*"):
            try:
                if path.is_file():
                    stat = path.stat()
                    files[str(path.relative_to(directory))] = [stat.st_size, stat.st_mtime]
            except OSError:
                continue
        (trace_dir / "files.json").write_text(json.dumps(files, indent=2))
        ranks = {}
        for path in sorted(trace_dir.glob("rank-*.jsonl")):
            starts = {}
            for line in path.read_text().splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                rank = ranks.setdefault(str(row["rank"]), {})
                rank["last"] = row["stage"] + "." + row["event"]
                if "preload_module" in row:
                    rank["preload_module"] = row["preload_module"]
                if "train_affinity" in meta:
                    if rank["last"] == "execute_sync.enter":
                        rank["local_rank"] = row["settings"].get("LOCAL_RANK")
                        rank["affinity_conf"] = row["settings"].get("CPU_AFFINITY_CONF")
                    if rank["last"] == "preload.enter":
                        rank["preload_cpus"] = row.get("Cpus_allowed_list")
                if "seconds" in row:
                    rank[row["stage"] + "_seconds"] = round(row["seconds"], 3)
                if row["event"] == "enter":
                    starts[row["stage"]] = row
                elif row["stage"] in starts:
                    start = starts[row["stage"]]
                    for key in ("minor_faults", "major_faults", "cpu_seconds"):
                        if key in row and key in start:
                            rank[row["stage"] + "_" + key] = round(row[key] - start[key], 3)
                if rank["last"] == "barrier.enter":
                    rank["barrier_at"] = row["monotonic"]
        for path in trace_dir.glob("transfer-*.jsonl"):
            for line in path.read_text().splitlines():
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if str(event["rank"]) in ranks:
                    ranks[str(event["rank"])]["transfer"] = event
        arrivals = [v["barrier_at"] for v in ranks.values() if "barrier_at" in v]
        for rank in ranks.values():
            if "barrier_at" in rank:
                rank["barrier_lag_seconds"] = round(rank.pop("barrier_at") - min(arrivals), 3)
        meta["checkpoint_trace"] = ranks
        if meta.get("train_affinity", {}).get("status") == "requested":
            from training_affinity import check_binding

            check_binding(meta["train_affinity"], ranks)
        print("Checkpoint timings:", json.dumps(ranks), flush=True)
        missing = set(map(str, range(meta["allocated_npu_count"]))) - ranks.keys()
        if missing:
            print("::warning::No execute_sync trace for ranks", sorted(missing))
        incomplete = [
            key for key, rank in ranks.items()
            if ("preload_seconds" in rank or rank["last"] == "preload.enter")
            and rank.get("transfer", {}).get("stage") != "done"
        ]
        if incomplete:
            print("::warning::Incomplete checkpoint transfer trace for ranks", incomplete)
