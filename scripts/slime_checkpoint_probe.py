"""Manual A3 experiment. Use only the Slime image, synthetic data and Pod-local files."""

import json
import os
import statistics
import sys
import time
from datetime import timedelta
from functools import partial
from pathlib import Path

from slime_cpu_clone_probe import (
    GIB,
    LOGS,
    SIZES,
    fields,
    guard_memory,
    host_changes,
    host_sample,
    memory,
    round_environment,
    usage,
)

RANK = int(os.environ.get("LOCAL_RANK", "0"))
RANKS = 8
CPU_KEYS = {"master", "exp_avg", "exp_avg_sq"}
CASES = ("sync_clone", "sync_reuse", "update_first_clone", "update_first_reuse")
OPS = ("clone", "warm_copy", "reuse")


def record(case, **data):
    row = {"rank": RANK, "case": case, **data}
    with (LOGS / f"rank-{RANK}.jsonl").open("a") as stream:
        print(json.dumps(row), file=stream)
    if RANK == 0:
        print(json.dumps(row), flush=True)


def reuse_cpu(buckets):
    # Run the installed adaptor on all device tensors, including its final sync.
    # Only the CPU entries are passed through. Preserve planner order and byte payloads.
    device = [(path, key, (raw, [(item, t) for item, t in tensors if not t.is_cpu]))
              for path, key, (raw, tensors) in buckets]
    staged = FileSystemWriterAsync.preload_tensors(device)
    result = []
    for original, (path, key, (raw, copied)) in zip(buckets, staged, strict=True):
        copies = iter(copied)
        tensors = [(item, t) if t.is_cpu else next(copies) for item, t in original[2][1]]
        result.append((path, key, (raw, tensors)))
    return result


class ToyAdam:
    """A BF16 NPU weight plus the three FP32 CPU tensors used by offloaded AdamW."""

    def __init__(self, restored=None):
        w = restored["master"].clone() if restored else torch.tensor([1.0 + RANK / 16], device="cpu")
        self.master = torch.nn.Parameter(w)
        bf16 = restored["model"] if restored else w.bfloat16()
        self.model = bf16.to(f"npu:{RANK}")
        self.opt = torch.optim.AdamW([self.master], lr=0.1, betas=(0.9, 0.98),
                                     weight_decay=0.1, foreach=False, fused=False)
        if restored:
            state = self.opt.state_dict()
            key = state["param_groups"][0]["params"][0]
            state["state"][key] = {k: restored[k].clone() for k in ("step", "exp_avg", "exp_avg_sq")}
            self.opt.load_state_dict(state)

    def step(self):
        # Gradient of 0.5 * (w - 3)^2. Use the BF16 model in the next step.
        self.master.grad = (self.model.float() - 3.0).cpu()
        self.opt.step()
        self.model.copy_(self.master.detach())

    def tensors(self):
        state = self.opt.state[self.master]
        # Freeze the step number separately, as checkpoint metadata would do.
        return {"model": self.model, "master": self.master.detach(), "step": state["step"].clone(),
                "exp_avg": state["exp_avg"], "exp_avg_sq": state["exp_avg_sq"]}

    def snapshot(self):
        return {key: t.detach().to("cpu", copy=True) for key, t in self.tensors().items()}


def differences(actual, expected):
    return sorted(k for k, ref in expected.items()
                  if actual[k].dtype != ref.dtype or not torch.equal(actual[k], ref))


def save_case(case):
    import torch.distributed.checkpoint as dcp
    from megatron.core.dist_checkpointing.strategies.async_utils import AsyncRequest
    from megatron.core.dist_checkpointing.strategies.state_dict_saver import (
        save_state_dict_async_finalize,
        save_state_dict_async_plan,
    )
    from megatron.core.dist_checkpointing.strategies.torch import MCoreSavePlanner

    train = ToyAdam()
    train.step()
    train.step()
    expected = train.snapshot()
    source = train.tensors()
    prefix = f"rank{RANK}_"
    directory = Path(os.environ["TMPDIR"]) / case
    writer = FileSystemWriterAsync(directory, thread_count=1)
    planner = MCoreSavePlanner(flatten_state_dict=False, flatten_sharded_tensors=False,
                               dedup_replicated_tensors=False)
    payload = {prefix + k: t for k, t in source.items()}
    finalize_args, *_ = save_state_dict_async_plan(payload, writer, planner=planner)
    write, original_preload, args = writer.get_save_function_and_args()
    reuse = case.endswith("_reuse")
    early = case.startswith("update_first")
    shared = set()

    def stage():
        staged = reuse_cpu(args[1]) if reuse else original_preload()
        for _, _, (_, items) in staged:
            for item, tensor in items:
                key = item.index.fqn.removeprefix(prefix)
                if key in CPU_KEYS and tensor.data_ptr() == source[key].data_ptr():
                    shared.add(key)
        if early:
            # Deterministic counterexample, not a real asynchronous training run.
            # The optimizer mutates the source AFTER staging but BEFORE serialization.
            train.step()
        return staged

    finalize = partial(save_state_dict_async_finalize, *finalize_args)
    AsyncRequest(write, tuple(args), [finalize], preload_fn=stage).execute_sync()
    if not early:
        train.step()
    uninterrupted = train.snapshot()

    # Each rank reads only its own keys from the completed global checkpoint.
    loaded = {prefix + k: torch.empty_like(t) for k, t in expected.items()}
    dcp.load(loaded, checkpoint_id=directory, no_dist=True,
             planner=dcp.DefaultLoadPlanner(flatten_state_dict=False, flatten_sharded_tensors=False))
    saved = {k: loaded[prefix + k] for k in expected}
    resumed = ToyAdam(saved)
    resumed.step()
    after = resumed.snapshot()
    changed = differences(saved, expected)
    diverged = differences(after, uninterrupted)
    negative = early and reuse
    if negative:
        # Require exactly step-3 CPU values with step-2 metadata and BF16 weights.
        wanted = {**expected, **{k: uninterrupted[k] for k in CPU_KEYS}}
        correct = not differences(saved, wanted) and set(changed) == CPU_KEYS and "master" in diverged
    else:
        correct = not changed and not diverged
    ok = correct and shared == (CPU_KEYS if reuse else set())
    record(case, ok=ok, shared=sorted(shared), stored_step=saved["step"].item(),
           changed=changed, resume_diff=diverged, expected_master=expected["master"].item(),
           stored_master=saved["master"].item(), resumed_master=after["master"].item(),
           uninterrupted_master=uninterrupted["master"].item())
    return ok


def snapshots():
    dist.init_process_group("hccl")
    try:
        # Complete every case even if one of the value comparisons fails.
        outcomes = [save_case(case) for case in CASES]
        if not all(outcomes):
            raise RuntimeError("Unexpected checkpoint or resume values, see rank JSONL")
    finally:
        dist.destroy_process_group()


def warm_copy(tensors, destination):
    for (_, src), (_, dest) in zip(tensors, destination[0][2][1], strict=True):
        dest.copy_(src)
    torch.npu.synchronize()  # Match the final sync in the installed preloader.
    return destination


def measure_memory():
    # The large payload never goes through the file writer or HCCL. A local
    # rendezvous keeps the first and last CPU workers in the same sample.
    total = sum(SIZES)
    store = dist.FileStore(str(Path(os.environ["TMPDIR"]) / "cpu-gates"), RANKS)

    def gate(label):
        keys = [f"{label}-{i}" for i in range(RANKS)]
        store.set(keys[RANK], "ready")
        store.wait(keys, timedelta(minutes=20))

    guard_memory(memory(), total, RANKS)
    gate("memory_checked")
    if RANK == 0:
        print(f"Allocating {total / GIB:.3f} GiB per rank, {len(SIZES)} FP32 tensors", flush=True)
    started = time.monotonic()
    tensors = [(i, torch.full((size // 4,), RANK + 1.0, dtype=torch.float32, device="cpu"))
               for i, size in enumerate(SIZES)]
    record("source", seconds=time.monotonic() - started, bytes=total)
    buckets = [("memory-only", "optimizer", ([], tensors))]
    torch.npu.synchronize()

    def measure(op, fn, *args):
        gate(f"{op}_ready")
        if RANK == 0:
            print(f"Starting {op}", flush=True)
            host = host_sample()
        before = fields("/proc/self/smaps_rollup", ("AnonHugePages", "Rss"))
        gate(f"{op}_start")
        initial = usage()
        start = time.monotonic()
        staged = fn(*args)
        end = time.monotonic()
        delta = {k: v - initial[k] for k, v in usage().items()}
        # Keep arrivals even when another rank never reaches the same gate.
        record(f"{op}_finished", end=end, seconds=end - start)
        gate(f"{op}_end")
        if RANK == 0:
            change = host_changes(host, host_sample())
            (LOGS / f"{op}-host.json").write_text(json.dumps(change, indent=2))
        after = fields("/proc/self/smaps_rollup", ("AnonHugePages", "Rss"))
        out = staged[0][2][1]
        shared = sum(x.nbytes for (_, x), (_, y) in zip(tensors, out, strict=True)
                     if x.data_ptr() == y.data_ptr())
        ok = shared == (total if op == "reuse" else 0)
        if op != "reuse":
            ok = ok and all(torch.equal(x, y) for (_, x), (_, y) in zip(tensors, out, strict=True))
        record(op, ok=ok, start=start, end=end, seconds=end - start, shared_bytes=shared,
               before=before, after=after, **delta)
        if not ok:
            raise RuntimeError(f"Rank {RANK}: {op} data or storage mismatch")
        if op == "clone":
            # A no-op warm copy would now fail the equality test.
            for _, dest in out:
                dest[0] = -1
        return staged

    cloned = measure("clone", FileSystemWriterAsync.preload_tensors, buckets)
    measure("warm_copy", warm_copy, tensors, cloned)
    del cloned
    measure("reuse", reuse_cpu, buckets)


def summary():
    LOGS.mkdir(parents=True, exist_ok=True)
    cases = {name: [] for name in CASES + OPS}
    for path in sorted(LOGS.glob("rank-*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row["case"] in cases:
                cases[row["case"]].append(row)
    outcome = os.environ["PROBE_OUTCOME"]
    passed = outcome == "success" and all(
        len(rows) == RANKS and sorted(r["rank"] for r in rows if r["ok"]) == list(range(RANKS))
        for rows in cases.values()
    )
    status = "PASS" if passed else "FAIL"
    lines = [f"### Slime · A3 Checkpoint 快速实验 · {status}", "",
             "8 个进程一起保存，每个进程读回自己的分片，检查第 2 步的存档和恢复后的第 3 步。",
             "提前更新是人为构造的反例。最后一行的存档和续训都应为 0/8，符合预期应为 8/8。", "",
             "| 写入顺序 | CPU 数据 | 存档一致 | 续训一致 | 符合预期 |",
             "|---|---|---:|---:|---:|"]
    for name in CASES:
        rows = cases[name]
        order = "先更新再写" if name.startswith("update_first") else "先写再更新"
        mode = "复用" if name.endswith("reuse") else "克隆"
        if not rows:
            lines.append(f"| {order} | {mode} | — | — | 0/{RANKS} |")
            continue
        lines.append(f"| {order} | {mode} | {sum(not r['changed'] for r in rows)}/{len(rows)} "
                     f"| {sum(not r['resume_diff'] for r in rows)}/{len(rows)} "
                     f"| {sum(r['ok'] for r in rows)}/{RANKS} |")
    lines += ["", f"### 仅内存 · 每个进程 {sum(SIZES)/GIB:.3f} GiB，共 {RANKS} 个进程", "",
              "| 操作 | 进程 | 中位秒 | 最慢秒 | 最后完成的 Rank | 完成时间差 / 秒 | 内核 CPU 秒合计 | 轻微缺页合计 |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, label in zip(OPS, ("新分配并克隆", "写进已分配内存", "直接复用"), strict=True):
        rows = cases[name]
        if not rows:
            lines.append(f"| {label} | 0/{RANKS} | — | — | — | — | — | — |")
            continue
        times = [r["seconds"] for r in rows]
        finish = [r["end"] for r in rows]
        last_rank = max(rows, key=lambda r: r["end"])["rank"]
        lines.append(f"| {label} | {len(rows)}/{RANKS} | {statistics.median(times):.4f} "
                     f"| {max(times):.4f} | {last_rank} | {max(finish)-min(finish):.4f} "
                     f"| {sum(r['system_s'] for r in rows):.3f} | {sum(r['minor_faults'] for r in rows)} |")
    host = LOGS / "clone-host.json"
    if host.exists():
        sample = json.loads(host.read_text())
        free = sample["free_kib"][0]
        stalls = sample["vmstat_delta"].get("compact_stall")
        if free is not None and stalls is not None:
            lines += ["", f"克隆前主机 MemFree 为 {free / 1024**2:.1f} GiB，克隆时 compact_stall 增加 {stalls} 次。"]
    lines += ["", "大张量不落盘，完成时间差只统计复制阶段，不代表 HCCL 实际等待时间。主机计数可能受其他 Pod 影响。",
              "通过仅代表对照结果符合预期，完整 Slime 训练和恢复仍需单独验证。"]
    result = {"status": status, "worker_outcome": outcome, "cases": cases}
    (LOGS / "result.json").write_text(json.dumps(result, indent=2))
    report = "\n".join(lines) + "\n"
    print(report)
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
        f.write(report)
    if not passed:
        raise SystemExit("Missing ranks or unexpected results. Check the job logs and rank JSONL.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--summary"]:
        summary()
        raise SystemExit(0)

    import torch
    import torch.distributed as dist
    import torch_npu

    torch.npu.set_device(RANK)
    torch.set_num_threads(1)

    import megatron_adaptor  # noqa: F401 -- register the Slime image's NPU patches
    from megatron.core.dist_checkpointing.strategies.filesystem_async import (
        FileSystemWriterAsync,
    )

    module = FileSystemWriterAsync.preload_tensors.__module__
    if module != "megatron_adaptor.patches.megatron.megatron_basic":
        raise RuntimeError(f"Unexpected preload implementation: {module}")
    record("environment", part=os.environ["PROBE_PART"], module=module,
           torch=torch.__version__, torch_npu=torch_npu.__version__, **round_environment())
    if os.environ["PROBE_PART"] == "snapshot":
        snapshots()
    else:
        measure_memory()
