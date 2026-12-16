#!/usr/bin/env python3
"""Prepare and verify the documented AReaL single-node NPU example."""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


LOG_DIR = Path(os.environ.get("POD_LOG_DIR", "/tmp/doc-test-logs"))
MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-VL-3B-Instruct")
DATASET_ID = os.environ.get("DATASET_ID", "hiyouga/geometry3k")
TRAIN_STEPS = int(os.environ.get("MAX_STEPS", "10"))
TRAIN_TIMEOUT = 5400
RETRY_AFTER = re.compile(r"\bRetry after (\d+) seconds?\b", re.IGNORECASE)
TRAIN_PROGRESS = re.compile(r"\bTrain step (\d+)/\d+ done\.")
HF_ENDPOINT = "https://hf-mirror.com"
DOC_URL = os.environ.get(
    "DOC_URL", "https://github.com/areal-project/AReaL/blob/main/docs/zh/tutorial/installation_npu.md",
)

INSTALL = r"""
set -euo pipefail
cd /workspace/AReaL
test -f pyproject.toml
printf 'AREAL_COMMIT=%s\n' "${AREAL_SOURCE_COMMIT:?AReaL source commit is required}"
rm -rf /AReaL
uv pip install --no-deps -e . --system
"""

CANN = r"""
set -e
for f in /usr/local/Ascend/ascend-toolkit/set_env.sh /usr/local/Ascend/nnal/atb/set_env.sh; do
  if [[ -f "$f" ]]; then
    source "$f"
  fi
done
cd /workspace/AReaL
exec "$@"
"""


def run_step(steps, name, command, log_name, timeout, summary):
    started = time.monotonic()
    print(f"::group::{name}", flush=True)
    try:
        with (LOG_DIR / log_name).open("w", encoding="utf-8") as log:
            with subprocess.Popen(
                ["timeout", "--kill-after=30s", str(timeout), *command],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
            ) as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                rc = process.wait()
    finally:
        print("::endgroup::", flush=True)
    steps.append({
        "name": name,
        "status": "PASS" if rc == 0 else "FAIL",
        "duration_seconds": round(time.monotonic() - started),
        "summary": summary if rc == 0 else f"退出码 {rc}，见 {log_name}",
    })
    return rc


def probe_npu():
    subprocess.run(["npu-smi", "info"], check=True)

    import torch
    import torch_npu

    expected = int(os.environ["ALLOCATED_NPU_COUNT"])
    visible = torch.npu.device_count()
    print(f"Python {sys.version.split()[0]}, torch {torch.__version__}, torch_npu {torch_npu.__version__}")
    print(f"NPU devices visible to PyTorch: {visible}, expected: {expected}")
    if not torch.npu.is_available() or visible != expected:
        raise SystemExit("NPU availability or device count does not match the Pod allocation.")
    hbm = []
    for index in range(visible):
        device = f"npu:{index}"
        if (torch.ones(1, device=device) + 1).item() != 2:
            raise SystemExit(f"NPU tensor check failed on {device}")
        hbm.append(torch.npu.mem_get_info(index)[1] // 1024**2)
    print(f"NPU HBM (MiB): {hbm}")
    (LOG_DIR / "hbm.json").write_text(json.dumps(hbm))


def download_model():
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HfHubHTTPError

    for attempt in range(1, 4):
        try:
            model_path = Path(snapshot_download(repo_id=MODEL_ID))
            break
        except HfHubHTTPError as error:
            request_error = error
            while request_error.response is None and isinstance(request_error.__cause__, HfHubHTTPError):
                request_error = request_error.__cause__
            response = request_error.response
            if response is None or response.status_code != 429 or attempt == 3:
                raise
            header = response.headers.get("Retry-After", "")
            match = RETRY_AFTER.search(str(request_error))
            delay = int(match.group(1)) if match else 30
            if header.isdecimal():
                delay = int(header)
            print(f"HF-Mirror returned HTTP 429. Waiting {delay}s before attempt {attempt + 1}/3.")
            time.sleep(delay)

    return model_path


def prepare_model():
    from cluster_cache import check_model, lookup, readable

    def validate(folder):
        check_model(folder)
        readable(folder / "preprocessor_config.json")

    model_path = lookup(MODEL_ID, validate) or download_model()
    index = json.loads((model_path / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = set(index["weight_map"].values())
    if not shards:
        raise SystemExit(f"No weight shards listed for {MODEL_ID}")
    required = shards | {"config.json", "tokenizer_config.json", "preprocessor_config.json"}
    missing = [
        name for name in sorted(required)
        if not (model_path / name).is_file() or not (model_path / name).stat().st_size
    ]
    if missing:
        raise SystemExit(f"Incomplete model snapshot for {MODEL_ID}: {', '.join(missing)}")
    print(f"Verified {len(shards)} weight shards for {MODEL_ID}")
    print(f"AREAL_MODEL_SNAPSHOT={model_path}")


def prepare(steps, meta):
    rc = run_step(steps, "按文档从源码重装 AReaL", ["bash", "-c", INSTALL], "install.log", 600, "ascend-v1.0.5")
    if rc:
        return rc
    commit = re.search(r"^AREAL_COMMIT=([a-f0-9]{40})$", (LOG_DIR / "install.log").read_text(encoding="utf-8"), re.MULTILINE)
    if commit:
        meta["areal_commit"] = commit.group(1)
        steps[-1]["summary"] += f" @ {commit.group(1)}"

    rc = run_step(
        steps, "检查 NPU 和设备计算",
        ["bash", "-c", CANN, "cann", sys.executable, "-u", __file__, "probe-npu"],
        "npu_check.log", 300, f"{meta['allocated_npu_count']} 张 NPU 均完成张量运算",
    )
    if rc:
        return rc
    meta["verified_npu_count"] = meta["allocated_npu_count"]
    meta["hbm_mib"] = json.loads((LOG_DIR / "hbm.json").read_text())

    model_log = LOG_DIR / "model_prepare.log"
    rc = run_step(
        steps, "准备模型快照和权重", [sys.executable, "-u", __file__, "prepare-model"],
        model_log.name, 1800, f"{MODEL_ID} 的权重索引和分片已校验",
    )
    if rc:
        return rc
    snapshot = re.search(r"^AREAL_MODEL_SNAPSHOT=(/[^\r\n]+)$", model_log.read_text(encoding="utf-8"), re.MULTILINE)
    if not snapshot:
        steps[-1].update(status="FAIL", summary="未得到已校验的模型快照路径，见 model_prepare.log")
        return 1
    meta["model_snapshot"] = snapshot.group(1)
    return 0


def read_training_log(log_path):
    completed = set()
    mirror_rate_limited = False
    retry_after = None
    with log_path.open(encoding="utf-8") as log:
        for line in log:
            completed.update(int(match.group(1)) for match in TRAIN_PROGRESS.finditer(line))
            if "429 Too Many Requests" in line and HF_ENDPOINT + "/" in line:
                mirror_rate_limited = True
            match = RETRY_AFTER.search(line)
            if match:
                retry_after = max(retry_after or 0, int(match.group(1)))
    if mirror_rate_limited:
        return completed, max(1, retry_after) if retry_after is not None else 30
    return completed, None


def verify(steps, meta):
    from cluster_cache import lookup, readable

    def validate_geometry(folder):
        for split in ("train", "validation", "test"):
            readable(folder / "data" / f"{split}-00000-of-00001.parquet")

    # Split eight A2 devices evenly between rollout and actor.
    # Run 49614943434: 32 GiB 910B4 ran out of HBM during HCCL broadcast.
    small = min(meta["hbm_mib"]) <= 32 * 1024
    batch_size = 8 if small else 32
    meta.update(train_batch_size=batch_size, swap_optimizer_override=small)
    train_steps = TRAIN_STEPS
    meta["max_steps"] = train_steps
    command = [
        "bash", "-c", CANN, "cann", "env", "USE_OPTIMIZED_MODEL=0",
        sys.executable, "-u", "examples/vlm/geometry3k_grpo.py",
        "--config", "examples/vlm_npu/qwen2_5_vl_3b_geometry3k_grpo.yaml",
        "cluster.n_gpus_per_node=8", "rollout.backend=vllm:d4p1t1",
        "actor.backend=megatron:d2p1t2", f"train_dataset.batch_size={batch_size}",
        f"actor.path={meta['model_snapshot']}",
        "++train_dataset.setup_timeout=300",
        f"++total_train_steps={train_steps}",
    ]
    dataset = lookup(DATASET_ID, validate_geometry, dataset=True)
    if dataset:
        command.extend([f"train_dataset.path={dataset}", f"valid_dataset.path={dataset}"])
    if small:
        command.append("++actor.mindspeed.swap_optimizer=true")
    print(f"Training command: {command[6:]}", flush=True)
    started = time.monotonic()
    deadline = started + TRAIN_TIMEOUT
    remaining = TRAIN_TIMEOUT
    train_log = LOG_DIR / "train.log"
    try:
        for attempt in range(1, 4):
            rc = run_step(steps, "Geometry3K GRPO 训练", command, train_log.name, remaining, "")
            completed, retry_after = read_training_log(train_log)
            if rc != 1 or retry_after is None or attempt == 3 or deadline - time.monotonic() <= retry_after:
                break
            print(f"::warning::HF-Mirror returned HTTP 429. Waiting {retry_after}s before attempt {attempt + 1}/3.")
            time.sleep(retry_after)
            remaining = int(deadline - time.monotonic())
            if remaining < 1:
                break
            train_log.replace(train_log.with_name(f"train-attempt-{attempt}.log"))
            steps.pop()
    finally:
        if Path("/tmp/areal/experiments/logs").is_dir():
            archive = LOG_DIR / "worker-logs.tar.gz"
            collect = subprocess.run(
                ["timeout", "120", "tar", "-C", "/tmp/areal/experiments", "-czf", str(archive), "logs"],
                check=False,
            )
            if collect.returncode:
                archive.unlink(missing_ok=True)

    step = steps[-1]
    step["duration_seconds"] = round(time.monotonic() - started)
    meta.update(training_attempts=attempt, completed_train_steps=len(completed))
    progress = f"AReaL 报告完成 {len(completed)}/{train_steps} 步"
    if attempt > 1:
        progress += f"（共尝试 {attempt} 次）"
    if rc:
        if retry_after is not None:
            progress += "，HF-Mirror 返回 HTTP 429"
        step["summary"] = f"{progress}，{step['summary']}"
        return rc
    if not set(range(1, train_steps + 1)).issubset(completed):
        step.update(status="FAIL", summary=f"{progress}，缺少训练完成记录，见 train.log")
        return 1
    step["summary"] = progress
    return 0


def main():
    os.environ["HF_ENDPOINT"] = HF_ENDPOINT
    if sys.argv[1:] == ["probe-npu"]:
        probe_npu()
        return 0
    if sys.argv[1:] == ["prepare-model"]:
        prepare_model()
        return 0

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    steps = []
    meta = {
        "model_id": MODEL_ID,
        "dataset_id": DATASET_ID,
        "max_steps": TRAIN_STEPS,
        "allocated_npu_count": int(os.environ["ALLOCATED_NPU_COUNT"]),
        "verified_npu_count": 0,
    }
    result = {
        "project": "areal",
        "doc_url": DOC_URL,
        "overall_status": "FAIL",
        "meta": meta,
        "steps": steps,
    }
    try:
        rc = prepare(steps, meta) or verify(steps, meta)
        if rc == 0:
            result["overall_status"] = "PASS"
        return rc
    finally:
        (LOG_DIR / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
