"""Build TorchNPU CPU ranges for Slime's single-host Ray training actors."""
import os
from pathlib import Path


def cpu_ids(spec):
    ids = set()
    for part in spec.strip().split(","):
        if part:
            first, _, last = part.partition("-")
            ids.update(range(int(first), int(last or first) + 1))
    return ids


def ranges(cpus):
    first = last = cpus[0]
    for cpu in cpus[1:]:
        if cpu != last + 1:
            yield f"{first}-{last}"
            first = cpu
        last = cpu
    yield f"{first}-{last}"


def plan(cards, nodes, allowed, memory_nodes):
    """Assign one node per logical NPU when possible, without crossing cpuset gaps."""
    pools = {}
    for node, spec in sorted(nodes.items()):
        cpus = sorted(cpu_ids(spec) & allowed)
        if cpus and (not memory_nodes or node in memory_nodes):
            pools[node] = cpus
    if len(pools) < 2 or sum(map(len, pools.values())) < cards:
        return {"status": "unavailable", "reason": "Insufficient eligible NUMA nodes or CPUs"}

    # If the Pod exposes fewer nodes than devices, split the largest CPU
    # budget per device. Never assign the same CPU to multiple training actors.
    owners = {node: [] for node in pools}
    for device, node in enumerate(pools):
        if device >= cards:
            break
        owners[node].append(device)
    for device in range(len(pools), cards):
        node = max(pools, key=lambda n: len(pools[n]) / (len(owners[n]) + 1))
        owners[node].append(device)
    devices = {}
    for node, group in owners.items():
        cpus = pools[node]
        for i, device in enumerate(group):
            share = cpus[i * len(cpus) // len(group):(i + 1) * len(cpus) // len(group)]
            devices[str(device)] = {"node": node, "cpus": ",".join(ranges(share))}

    # Mode 1 is coarse-grained CPU binding. The automatic npu_affine
    # topology option is A2-only. Repeat npuN for discontinuous ranges.
    parts = ["1"]
    for device in range(cards):
        for segment in devices[str(device)]["cpus"].split(","):
            parts.append(f"npu{device}:{segment}")
    return {"status": "requested", "config": ",".join(parts), "devices": devices}


def training_plan(cards):
    try:
        nodes = {int(path.parent.name[4:]): path.read_text()
                 for path in Path("/sys/devices/system/node").glob("node[0-9]*/cpulist")}
        status = Path("/proc/self/status").read_text().splitlines()
        mems = next((s.split(":", 1)[1] for s in status if s.startswith("Mems_allowed_list:")), "")
        return plan(cards, nodes, os.sched_getaffinity(0), cpu_ids(mems))
    except (OSError, ValueError) as exc:
        return {"status": "unavailable", "reason": str(exc)}


def check_binding(request, ranks):
    """Compare the checkpoint thread's mask with its Slime LOCAL_RANK assignment."""
    devices = request["devices"]
    seen = set()
    for rank, trace in ranks.items():
        device = trace.get("local_rank")
        expected = devices.get(device, {}).get("cpus")
        actual = trace.get("preload_cpus")
        match = bool(expected and actual and trace.get("affinity_conf") == request["config"]
                     and cpu_ids(actual) == cpu_ids(expected))
        trace["affinity_match"] = match
        if match:
            seen.add(device)
        print(f"Rank {rank} local NPU {device}: expected CPUs {expected}, preload CPUs {actual}, "
              f"match={match}", flush=True)
    request["matched_devices"] = len(seen)
    request["status"] = "verified" if len(seen) == len(devices) == len(ranks) else "unverified"
    if request["status"] != "verified":
        print(f"::warning::Confirmed CPU affinity for {len(seen)}/{len(devices)} training devices "
              "at checkpoint preload. Inspect rank traces.", flush=True)
