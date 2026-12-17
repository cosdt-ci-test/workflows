"""Check Slime's training-only TorchNPU affinity configuration without an NPU."""
from contextlib import redirect_stdout
import io
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "slime"))
import training_affinity as affinity  # noqa: E402
sys.path.pop(0)


class TrainingAffinityTest(unittest.TestCase):
    nodes = {n: f"{40 * n}-{40 * n + 39}" for n in range(8)}

    def test_hole_in_pod_cpuset(self):
        request = affinity.plan(8, self.nodes, set(range(320)) - {25}, set(range(8)))
        self.assertTrue(request["config"].startswith("1,npu0:0-24,npu0:26-39,npu1:40-79,"))
        self.assertTrue(request["config"].endswith(",npu7:280-319"))

    def test_restricted_pod_splits_nodes_without_sharing_cpus(self):
        allowed = affinity.cpu_ids("0,33-160,217-239,280-319")
        request = affinity.plan(8, self.nodes, allowed, {0, 1, 2, 3, 4, 5, 6})
        used = set()
        self.assertEqual(len(request["devices"]), 8)
        for assignment in request["devices"].values():
            cpus = affinity.cpu_ids(assignment["cpus"])
            self.assertTrue(cpus and cpus.isdisjoint(used))
            self.assertLessEqual(cpus, allowed & affinity.cpu_ids(self.nodes[assignment["node"]]))
            used.update(cpus)
        self.assertEqual(used, allowed - set(range(280, 320)))

    def test_inadequate_topology(self):
        for cpus in (set(), set(range(40)), {0, 40}):
            request = affinity.plan(8, self.nodes, cpus, set(range(8)))
            self.assertEqual(request["status"], "unavailable")
            self.assertNotIn("config", request)

    def test_verify_permuted_local_devices_and_detect_missing_or_wrong_binding(self):
        request = affinity.plan(8, self.nodes, set(range(320)), set(range(8)))
        ranks = {str(7 - i): dict(local_rank=str(i), affinity_conf=request["config"],
                                  preload_cpus=cpus) for i, cpus in self.nodes.items()}
        with redirect_stdout(io.StringIO()):
            affinity.check_binding(request, ranks)
            self.assertEqual(request["status"], "verified")
            ranks["1"]["preload_cpus"] = "0-319"
            ranks["2"]["affinity_conf"] = None
            ranks.pop("3")
            ranks["4"] = ranks["5"].copy()
            affinity.check_binding(request, ranks)
            self.assertEqual(request["status"], "unverified")
            self.assertEqual(request["matched_devices"], 4)
