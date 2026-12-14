#!/usr/bin/env python3
"""Verify DeepSeek-V4-Flash with CPU expert offload on a single Ascend 910B."""

from collections import deque
import json
import os
import re
import shutil
import signal
import subprocess
import time
from pathlib import Path


LOG_DIR = Path(os.environ.get("POD_LOG_DIR", "/tmp/doc-test-logs"))
WORK = Path("/workspace/dsv4-doc-test")
TOOLS = WORK / "ktransformers/kt-kernel/tools/ascend_dsv4"
W8A8_ID = "sgl-npu/DeepSeek-V4-Flash-W8A8"
GGUF_ID = "kmon03f/DeepSeek-V4-Flash-KT-MXFP4-CPU-Experts"
BASE_URL = "http://127.0.0.1:18080"
HBM_LINE = re.compile(r"^\|\s*\d+\s*\|\s*[0-9a-fA-F:.]+\s*\|.*?(\d+)\s*/\s*(\d+)\s*\|\s*$")

PREPARE = r"""
set -eo pipefail
df -h / "$DSV4_WORKSPACE/apt-archives" "$DSV4_WORKSPACE"
df -i / "$DSV4_WORKSPACE/apt-archives" "$DSV4_WORKSPACE"
apt-get -o Acquire::Retries=3 update
apt-get -o Acquire::Retries=3 -o Dir::Cache::archives="$DSV4_WORKSPACE/apt-archives" install -y \
    build-essential cmake git libhwloc-dev libhwloc15 libnuma-dev patchelf pkg-config curl
cd "$DSV4_WORKSPACE"
git clone https://github.com/kvcache-ai/ktransformers.git
git clone -b dsv4-cann9-no-patch https://github.com/Pan-Boyi/sglang.git
git -C ktransformers submodule update --init third_party/llama.cpp third_party/pybind11
git -C ktransformers rev-parse HEAD
git -C sglang rev-parse HEAD
python3 -m pip install --target "$DSV4_WORKSPACE/download-tools" modelscope
"""

DOWNLOAD = r"""
set -eo pipefail
export PYTHONPATH="$DSV4_WORKSPACE/download-tools:${PYTHONPATH:-}"
python3 -u - <<'PY'
import hashlib
import json
import os
import time
from pathlib import Path
from modelscope import snapshot_download


def download(repo, destination, **options):
    for attempt in range(1, 4):
        print(f"Downloading {repo}, attempt {attempt}/3")
        try:
            snapshot_download(repo, local_dir=str(destination), **options)
            return
        except Exception as error:
            if attempt == 3:
                raise
            delay = 30 * attempt
            print(f"{repo}: {error}. Retrying in {delay}s")
            time.sleep(delay)


root = Path(os.environ["DSV4_MODEL_ROOT"])
weights = root / "DeepSeek-V4-Flash-W8A8"
download(os.environ["W8A8_ID"], weights)
index = json.loads((weights / "model.safetensors.index.json").read_text())
shards = set(index["weight_map"].values())
if not shards or any(not (weights / name).stat().st_size for name in shards):
    raise SystemExit("Incomplete W8A8 weights")
print(f"Found all {len(shards)} W8A8 shards")

gguf = Path(os.environ["DSV4_GGUF_DIR"])
download(os.environ["GGUF_ID"], gguf, allow_patterns=["SHA256SUMS", "dsv4_layer*_mxfp4.gguf"])
# Pin the community manifest before using its relative paths with sha256sum.
manifest = (gguf / "SHA256SUMS").read_bytes()
if hashlib.sha256(manifest).hexdigest() != "4df64c3f169833291892a1595021f72ad4bee4c0021d1b909c48c79fa47e2285":
    raise SystemExit("Community GGUF manifest changed. Review SHA256SUMS before use.")
PY
cd "$DSV4_GGUF_DIR"
sha256sum --check SHA256SUMS
"""

SETUP = r"""
set -eo pipefail
# setup.sh all also converts the native checkpoint. Use the published GGUF instead.
for step in deps kt-kernel sgl-kernel cann-ops check; do
    bash "$DSV4_WORKSPACE/ktransformers/kt-kernel/tools/ascend_dsv4/setup.sh" "$step"
done
"""


def run_step(result, name, filename, args, timeout, env):
    started = time.monotonic()
    print(f"Running {name}: {filename}", flush=True)
    with (LOG_DIR / filename).open("w", encoding="utf-8") as log:
        with subprocess.Popen(
            ["timeout", "--kill-after=30s", str(timeout), *args], env=env,
            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
        ) as process:
            while True:
                try:
                    returncode = process.wait(timeout=60)
                    break
                except subprocess.TimeoutExpired:
                    elapsed = round(time.monotonic() - started)
                    print(f"Running {name}: {elapsed}s elapsed (full log: {filename})", flush=True)
            passed = returncode == 0
    if not passed:
        print(f"{filename}: exit code {returncode}; last 40 lines:", flush=True)
        with (LOG_DIR / filename).open(encoding="utf-8", errors="replace") as log:
            print("".join(deque(log, maxlen=40)), end="", flush=True)
    record(result, name, started, passed, filename)
    return passed


def record(result, name, started, passed, detail):
    status = "PASS" if passed else "FAIL"
    print(f"{status} {name}: {detail}", flush=True)
    result["steps"].append({
        "name": name, "status": status, "duration_seconds": round(time.monotonic() - started),
        "summary": detail,
    })


def check_card(result):
    started = time.monotonic()
    assigned = os.environ.get("ASCEND_VISIBLE_DEVICES") or os.environ.get("NPU_VISIBLE_DEVICES")
    probe = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=30)
    (LOG_DIR / "npu-smi.log").write_text(probe.stdout + probe.stderr, encoding="utf-8")
    device = None
    if probe.returncode == 0 and os.environ.get("ALLOCATED_NPU_COUNT") == "1" and assigned and assigned.isdigit():
        rows = probe.stdout.splitlines()
        for head, tail in zip(rows, rows[1:]):
            card = re.match(r"^\|\s*(\d+)\s+(910B\d+)\s*\|", head)
            memory = HBM_LINE.match(tail)
            if card and card[1] == assigned and memory and int(memory[2]) >= 32768:
                device = assigned
                result["meta"].update(npu_model=card[2], hbm_mib=int(memory[2]), npu_device=device)
                break
    record(result, "检查单张 910B (HBM >= 32 GiB)", started, device is not None,
           f"分配设备 {assigned!r}，详见 npu-smi.log")
    return device


def runtime_model_view(models):
    source = models / "DeepSeek-V4-Flash-W8A8"
    view = WORK / "w8a8-runtime"
    view.mkdir()
    config = json.loads((source / "config.json").read_text(encoding="utf-8"))
    # The Ascend recipe uses 0 as the marker for an uncompressed layer.
    if "compress_ratios" in config:
        config["compress_ratios"] = [0 if ratio == 1 else ratio for ratio in config["compress_ratios"]]
    for path in source.iterdir():
        if path.name != "config.json":
            (view / path.name).symlink_to(path)
    (view / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return view


def serve_and_infer(result, env):
    started = time.monotonic()
    with (LOG_DIR / "serve.log").open("wb") as log:
        server = subprocess.Popen(["bash", str(TOOLS / "serve.sh"), "--foreground"], env=env,
                                  stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = started + 1800
            while server.poll() is None and time.monotonic() < deadline:
                health = subprocess.run(
                    ["curl", "--noproxy", "*", "-fsS", "--max-time", "3", BASE_URL + "/health"],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                )
                if health.returncode == 0:
                    break
                time.sleep(5)
            else:
                record(result, "启动推理服务", started, False,
                       f"服务退出码 {server.poll()} 或等待超时，见 serve.log")
                return False
            record(result, "启动推理服务", started, True, "/health 返回成功")
            started = time.monotonic()
            response = subprocess.run([
                "curl", "--noproxy", "*", "-fSs", "--max-time", "600", BASE_URL + "/generate",
                "-H", "Content-Type: application/json", "-d", json.dumps({
                    "text": "The capital of France is",
                    "sampling_params": {"temperature": 0, "max_new_tokens": 16},
                }),
            ], capture_output=True, text=True)
            (LOG_DIR / "inference.json").write_text(response.stdout, encoding="utf-8")
            (LOG_DIR / "inference.log").write_text(response.stderr, encoding="utf-8")
            try:
                payload = json.loads(response.stdout)
                generated = payload.get("text", "")
                tokens = payload.get("meta_info", {}).get("completion_tokens", 0)
                passed = response.returncode == 0 and bool(generated.strip()) and tokens > 0
            except (ValueError, TypeError, AttributeError):
                generated, passed = "", False
            record(result, "执行一次文本推理", started, passed, "详见 inference.json 和 inference.log")
            if passed:
                result["infer_preview"] = generated
            return passed
        finally:
            try:
                os.killpg(server.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait()


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    model = os.environ.get("MODEL_ID", "deepseek-ai/DeepSeek-V4-Flash")
    result = {
        "project": "ktransformers", "doc_url": os.environ.get("DOC_URL", ""),
        "overall_status": "FAIL", "steps": [], "infer_preview": "",
        "meta": {"model_id": model, "w8a8_id": W8A8_ID, "gguf_id": GGUF_ID,
                 "resident_experts": 8, "context_length": 8192},
    }
    try:
        device = check_card(result)
        if device is None:
            return 1
        WORK.mkdir(parents=True, exist_ok=True)
        (WORK / "apt-archives/partial").mkdir(parents=True, exist_ok=True)
        models = WORK / "models"
        models.mkdir(parents=True, exist_ok=True)
        free_gib = shutil.disk_usage(models).free // 1024**3
        print(f"Model storage: {models} (Pod container overlay, {free_gib} GiB filesystem free)", flush=True)
        result["meta"].update(weights_path=str(models), weights_storage="container overlay",
                              workspace_free_gib=free_gib)
        tmp = WORK / "tmp"
        tmp.mkdir(exist_ok=True)
        # Any non-root subprocess (apt's _apt user, builds, serve.sh) needs a writable TMPDIR.
        try:
            tmp.chmod(0o1777)
        except OSError as error:
            print(f"WARNING: chmod 1777 {tmp} failed: {error}", flush=True)
        env = dict(os.environ, DSV4_WORKSPACE=str(WORK), DSV4_MODEL_ROOT=str(models),
                   DSV4_GGUF_DIR=str(models / "gguf"), DSV4_LOG_DIR=str(LOG_DIR),
                   TMPDIR=str(tmp), PIP_CACHE_DIR="/root/.cache/pip",
                   PIP_RETRIES="5", PIP_DEFAULT_TIMEOUT="90",
                   MODELSCOPE_CACHE=str(WORK / "modelscope-cache"),
                   DSV4_SOC="ascend910b", DSV4_NPU_DEVICE_ID="0", DSV4_HOST="127.0.0.1",
                   DSV4_PORT="18080", DSV4_NUM_GPU_EXPERTS="8", DSV4_CONTEXT_LENGTH="8192",
                   DSV4_CHUNKED_PREFILL_SIZE="512", DSV4_MEM_FRACTION="0.81",
                   DSV4_PREFILL_STREAM="0", GGUF_ID=GGUF_ID, W8A8_ID=W8A8_ID,
                   PIP_INDEX_URL="https://mirrors.huaweicloud.com/repository/pypi/simple")
        git_env = dict(env, GIT_TERMINAL_PROMPT="0")
        if not run_step(result, "获取源码与安装系统依赖", "prepare.log", ["bash", "-c", PREPARE], 1800, git_env):
            return 1
        if not run_step(result, "下载 W8A8 和社区 GGUF 并校验", "download.log", ["bash", "-c", DOWNLOAD], 10800, env):
            return 1
        env["DSV4_MODEL_PATH"] = str(runtime_model_view(models))
        git_env["DSV4_MODEL_PATH"] = env["DSV4_MODEL_PATH"]
        if not run_step(result, "编译依赖并预检", "setup.log",
                        ["bash", "-c", SETUP], 5400, git_env):
            return 1
        if not serve_and_infer(result, env):
            return 1
        result["overall_status"] = "PASS"
        return 0
    finally:
        (LOG_DIR / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
