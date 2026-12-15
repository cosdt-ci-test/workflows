#!/usr/bin/env python3
"""Verify DeepSeek-V4-Flash with CPU expert offload on a single Ascend A3 die."""

from collections import deque
import json
import os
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
import shutil
import subprocess
import time
from pathlib import Path
from modelscope import snapshot_download

MARKER = Path(os.environ.get("KT_CACHE_MARKER", "/root/.cache/ktransformers-cache.json"))
W8A8_ID = os.environ["W8A8_ID"]
GGUF_ID = os.environ["GGUF_ID"]
root = Path(os.environ["DSV4_MODEL_ROOT"])
weights = root / "DeepSeek-V4-Flash-W8A8"
gguf = Path(os.environ["DSV4_GGUF_DIR"])
hit_file = Path(os.environ.get("KT_CACHE_HIT_FILE", "/tmp/kt-cache-hit"))


def link(destination, source):
    if destination.is_symlink():
        destination.unlink()
    elif destination.exists():
        shutil.rmtree(destination)
    destination.symlink_to(Path(source).resolve(), target_is_directory=True)


def download(repo, destination, **options):
    for attempt in range(1, 4):
        print(f"Downloading {repo}, attempt {attempt}/3")
        try:
            snapshot = snapshot_download(repo, **options)
            break
        except Exception as error:
            if attempt == 3:
                raise
            delay = 30 * attempt
            print(f"{repo}: {error}. Retrying in {delay}s")
            time.sleep(delay)
    link(destination, snapshot)
    return Path(snapshot).resolve()


state = {}
if MARKER.is_file():
    try:
        state = json.loads(MARKER.read_text())
    except ValueError:
        state = {}

files = state.get("files") or {}
hit = (
    state.get("w8a8_id") == W8A8_ID
    and state.get("gguf_id") == GGUF_ID
    and bool(files)
    and all(Path(name).is_file() and Path(name).stat().st_size == size
            for name, size in files.items())
)
if hit:
    link(weights, state["w8a8_snapshot"])
    link(gguf, state["gguf_snapshot"])
    print(f"Cache hit: {len(files)} files already validated in "
          f"{state.get('cache_device') or 'shared cache'}")
    hit_file.write_text("1")
else:
    hit_file.write_text("0")
    download(W8A8_ID, weights)
    index = json.loads((weights / "model.safetensors.index.json").read_text())
    shards = set(index["weight_map"].values())
    if not shards or any(not (weights / name).stat().st_size for name in shards):
        raise SystemExit("Incomplete W8A8 weights")
    print(f"Found all {len(shards)} W8A8 shards")
    download(GGUF_ID, gguf, allow_patterns=["SHA256SUMS", "dsv4_layer*_mxfp4.gguf"])
    manifest = (gguf / "SHA256SUMS").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != "4df64c3f169833291892a1595021f72ad4bee4c0021d1b909c48c79fa47e2285":
        raise SystemExit("Community GGUF manifest changed. Review SHA256SUMS before use.")
PY
if [ "$(cat /tmp/kt-cache-hit 2>/dev/null)" = "1" ]; then
  echo "Skipping GGUF checksum re-check: cached files were validated on a previous run"
else
  cd "$DSV4_GGUF_DIR"
  sha256sum --check SHA256SUMS
  python3 -u - <<'PY'
import json
import os
import subprocess
from pathlib import Path

marker = Path(os.environ.get("KT_CACHE_MARKER", "/root/.cache/ktransformers-cache.json"))
root = Path(os.environ["DSV4_MODEL_ROOT"])
gguf = Path(os.environ["DSV4_GGUF_DIR"]).resolve()
weights = (root / "DeepSeek-V4-Flash-W8A8").resolve()
try:
    device = subprocess.check_output(["df", "-P", "/root/.cache"], text=True).splitlines()[1].split()[0]
except (OSError, IndexError):
    device = ""
files = {}
for line in (gguf / "SHA256SUMS").read_text().splitlines():
    parts = line.split()
    if len(parts) == 2:
        path = gguf / parts[1]
        files[str(path)] = path.stat().st_size
index = json.loads((weights / "model.safetensors.index.json").read_text())
for name in sorted(set(index["weight_map"].values())):
    path = weights / name
    files[str(path)] = path.stat().st_size
marker.parent.mkdir(parents=True, exist_ok=True)
marker.write_text(json.dumps({
    "w8a8_id": os.environ["W8A8_ID"],
    "gguf_id": os.environ["GGUF_ID"],
    "w8a8_snapshot": str(weights),
    "gguf_snapshot": str(gguf),
    "cache_device": device,
    "files": files,
}, indent=2))
print(f"Recorded {len(files)} validated cache files in {marker}")
PY
fi
rm -f /tmp/kt-cache-hit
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
    # Request the larger host for CPU experts. The upstream server uses one die.
    for limit in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        if Path(limit).is_file():
            value = Path(limit).read_text().strip()
            result["meta"]["host_memory_limit_bytes"] = value
            print(f"Container RAM limit (bytes): {value}", flush=True)
            break
    # Query the logical die used by serve.sh, not the physical board count.
    import torch
    import torch_npu  # noqa: F401

    if not torch.npu.is_available() or torch.npu.device_count() != 1:
        record(result, "Check A3 device", started, False, "Expected one visible NPU")
        return False
    name = torch.npu.get_device_name(0)
    free, total = torch.npu.mem_get_info(0)
    mib = 1024**2
    result["meta"].update(npu_model=name, hbm_mib=total // mib, free_hbm_mib=free // mib,
                          runtime_device=0, soc="ascend910_93")
    # The upstream A3 example reports about 61 GiB usable per die.
    ok = total >= 60 * 1024**3
    record(result, "Check A3 HBM before downloading weights", started, ok,
           f"{name}: {free // mib}/{total // mib} MiB free")
    return ok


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
                 "resident_experts": 32, "context_length": 65536, "chunked_prefill_size": 32768},
    }
    try:
        if not check_card(result):
            return 1
        WORK.mkdir(parents=True, exist_ok=True)
        (WORK / "apt-archives/partial").mkdir(parents=True, exist_ok=True)
        # Avoid downloading weights into the container if ARC missed the mount.
        cache = Path("/root/.cache")
        mounts = Path("/proc/self/mountinfo").read_text().splitlines()
        if not any(line.split()[4] == str(cache) for line in mounts):
            raise RuntimeError("Missing shared cache mount at /root/.cache")
        # Local links preserve the upstream layout without copying ModelScope weights.
        models = WORK / "models"
        models.mkdir(parents=True, exist_ok=True)
        free_gib = shutil.disk_usage(cache).free // 1024**3
        try:
            cache_device = subprocess.check_output(
                ["df", "-P", str(cache)], text=True,
            ).splitlines()[1].split()[0]
        except (OSError, IndexError):
            cache_device = ""
        print(f"Shared cache: {cache} ({free_gib} GiB free)", flush=True)
        result["meta"]["cache_free_gib"] = free_gib
        result["meta"]["cache_device"] = cache_device
        # W8A8 is 274 GiB and the GGUF set 137 GiB; keep headroom for the
        # other jobs sharing the same SFS instance.
        required_gib = int(os.environ.get("KT_CACHE_REQUIRED_GIB", "450"))
        result["meta"]["cache_required_gib"] = required_gib
        if free_gib < required_gib:
            record(
                result, "Check shared cache capacity", time.monotonic(), False,
                f"{free_gib} GiB free < {required_gib} GiB needed on {cache_device or cache}",
            )
            return 1
        tmp = WORK / "tmp"
        tmp.mkdir(exist_ok=True)
        # Any non-root subprocess (apt's _apt user, builds, serve.sh) needs a writable TMPDIR.
        try:
            tmp.chmod(0o1777)
        except OSError as error:
            print(f"WARNING: chmod 1777 {tmp} failed: {error}", flush=True)
        env = dict(os.environ, DSV4_WORKSPACE=str(WORK), DSV4_MODEL_ROOT=str(models),
                   DSV4_GGUF_DIR=str(models / "gguf"), DSV4_LOG_DIR=str(LOG_DIR),
                   TMPDIR=str(tmp),
                   PIP_RETRIES="5", PIP_DEFAULT_TIMEOUT="90",
                   DSV4_SOC="ascend910_93", DSV4_NPU_DEVICE_ID="0", DSV4_HOST="127.0.0.1",
                   DSV4_PORT="18080", DSV4_NUM_GPU_EXPERTS="32", DSV4_CONTEXT_LENGTH="65536",
                   DSV4_CHUNKED_PREFILL_SIZE="32768", DSV4_MEM_FRACTION="0.81",
                   DSV4_PREFILL_STREAM="0", GGUF_ID=GGUF_ID, W8A8_ID=W8A8_ID,
                   PIP_INDEX_URL="https://mirrors.huaweicloud.com/repository/pypi/simple")
        git_env = dict(env, GIT_TERMINAL_PROMPT="0")
        if not run_step(result, "获取源码与安装系统依赖", "prepare.log", ["bash", "-c", PREPARE], 1800, git_env):
            return 1
        if not run_step(result, "下载 W8A8 和社区 GGUF 并校验", "download.log", ["bash", "-c", DOWNLOAD], 10800, env):
            return 1
        result["meta"]["weights_path"] = str((models / "DeepSeek-V4-Flash-W8A8").resolve())
        result["meta"]["gguf_path"] = str((models / "gguf").resolve())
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
