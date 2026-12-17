"""Temporary timing probes for the Slime Docker job's Megatron checkpoint save."""
import ast
import json
from contextlib import contextmanager
from pathlib import Path

MODULE = Path("/workspace/Megatron-LM/megatron/core/dist_checkpointing/strategies/async_utils.py")
# MegatronAdaptor registers this function over FileSystemWriterAsync.preload_tensors.
ADAPTOR = Path("/workspace/MegatronAdaptor/megatron_adaptor/patches/megatron/megatron_basic.py")

# Insert inside execute_sync so Ray workers write independently of Ray log deduplication.
PROBE = """
import os as _os
import time as _time
import json as _json
from pathlib import Path as _Path
from contextlib import contextmanager as _contextmanager
_rank = torch.distributed.get_rank()

def _event(stage, event, **fields):
    try:
        if stage in ("preload", "write"):
            fields["cpu_seconds"] = _time.process_time()
            for key, path in {
                "schedstat": "/proc/thread-self/schedstat",
                "memory_current": "/sys/fs/cgroup/memory.current",
                "memory_pressure": "/sys/fs/cgroup/memory.pressure",
                "memory_events": "/sys/fs/cgroup/memory.events",
                "cpu_stat": "/sys/fs/cgroup/cpu.stat",
                "memory_v1": "/sys/fs/cgroup/memory/memory.usage_in_bytes",
            }.items():
                try:
                    fields[key] = _Path(path).read_text().strip()
                except OSError:
                    pass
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
    start = _time.monotonic()
    _event(stage, "enter")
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
                 "SGLANG_CACHE_DIR", "TRITON_CACHE_DIR")})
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
    source = MODULE.read_text()
    patched = instrument(source, trace_dir)
    try:
        original = ADAPTOR.read_text()
        timed = instrument_preload(original, trace_dir)
    except (OSError, ValueError, SyntaxError) as error:
        print(f"::warning::Checkpoint transfer trace unavailable: {error}", flush=True)
        timed = None
    try:
        if timed is not None:
            ADAPTOR.write_text(timed)
        MODULE.write_text(patched)
        yield
    finally:
        MODULE.write_text(source)
        if timed is not None:
            ADAPTOR.write_text(original)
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
            for line in path.read_text().splitlines():
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                rank = ranks.setdefault(str(row["rank"]), {})
                rank["last"] = row["stage"] + "." + row["event"]
                if "preload_module" in row:
                    rank["preload_module"] = row["preload_module"]
                if "seconds" in row:
                    rank[row["stage"] + "_seconds"] = round(row["seconds"], 3)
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
