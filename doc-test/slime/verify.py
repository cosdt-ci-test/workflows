#!/usr/bin/env python3
"""Run the documented slime-ascend Qwen3-8B NPU example."""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


LOG_DIR = Path(os.environ.get("POD_LOG_DIR", "/tmp/doc-test-logs"))
MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen3-8B")
DOC_URL = os.environ.get(
    "DOC_URL",
    "https://gitcode.com/Ascend/slime-ascend/blob/main/docs/get_started/quick_start.md",
)
REPO = "/workspace/slime-ascend/slime"
INSTALL_MODE = os.environ.get("INSTALL_MODE", "upstream-dockerfile")
CANN_ENV = r"""
set -e
export CANN_INSTALL_PATH="${CANN_INSTALL_PATH:-/usr/local/Ascend}"
source "$CANN_INSTALL_PATH/ascend-toolkit/set_env.sh"
if [ -f "$CANN_INSTALL_PATH/nnal/atb/set_env.sh" ]; then
  source "$CANN_INSTALL_PATH/nnal/atb/set_env.sh"
fi
"""
A2_INSTALL = "set +x\n" + CANN_ENV + r"""
set +x
set -eo pipefail
export PIP_INDEX_URL=https://mirrors.huaweicloud.com/repository/pypi/simple
export GIT_COMMITTER_NAME=slime-doc-test GIT_COMMITTER_EMAIL=slime-doc-test@localhost
export GIT_TERMINAL_PROMPT=0
commit="${SLIME_ASCEND_COMMIT:?Could not resolve slime-ascend main}"
apt-get update
apt-get install -y --no-install-recommends gcc g++ cmake libnuma-dev wget git curl jq vim build-essential unzip
mkdir -p /workspace
cd /workspace
git clone --no-checkout https://gitcode.com/Ascend/slime-ascend.git
cd slime-ascend
git checkout --detach "$commit"
for attempt in 1 2 3; do
  if timeout --kill-after=10s 300s git submodule update --init --recursive; then
    break
  else
    rc=$?
  fi
  if [ "$attempt" -eq 3 ]; then exit "$rc"; fi
  echo "Retrying GitHub submodule download (attempt $((attempt + 1))/3)"
  sleep "$((5 * attempt))"
done
echo "Installing Miniforge for the official Conda setup"
installer="$(mktemp /tmp/slime-miniforge.XXXXXX.sh)"
trap 'rm -f "$installer"' EXIT
curl -fsSL --retry 3 --max-time 600 \
  "https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-aarch64.sh" \
  -o "$installer"
bash "$installer" -b -p /workspace/miniforge
source /workspace/miniforge/etc/profile.d/conda.sh
conda create -y -n slime-ascend python=3.12 pip
conda activate slime-ascend
python3 -u "$1" adapt-a2-install
bash scripts/quick_install.ttfhw-a2.sh
"""
CACHE = "/root/.cache/slime"
MODEL_DIR = f"{CACHE}/Qwen3-8B"
SAVE_DIR = "/tmp/slime-qwen3-8b-checkpoints"
DATA_DIR = f"{CACHE}/dapo-math-17k"
EVAL_DIR = f"{CACHE}/aime-2024"
ROLLOUTS = int(os.environ.get("MAX_ROLLOUTS", "2"))
ENV_TIMEOUT = 600
MODEL_TIMEOUT = 5400
CONVERT_TIMEOUT = 3600
TRAIN_TIMEOUT = 9000

ENV_CHECK = r"""
set -euxo pipefail
python --version
npu-smi info
python3 -c 'import numpy, pyarrow; print("NumPy", numpy.__version__, "PyArrow", pyarrow.__version__)'
test "$(git -C /workspace/slime-ascend rev-parse HEAD)" = "$SLIME_ASCEND_COMMIT"
python3 - <<'PY'
from importlib.metadata import version, PackageNotFoundError

for name in ("torch", "torch-npu", "torchvision", "slime", "sglang", "transformers", "ray", "numpy", "pyarrow"):
    try:
        print(f"{name}={version(name)}")
    except PackageNotFoundError:
        print(f"{name}=missing")
PY
test -f train.py
test -d /workspace/Megatron-LM
test -d /workspace/sglang
"""

DOWNLOAD = r"""
set -euo pipefail
export HF_ENDPOINT=https://hf-mirror.com
if ! command -v hf >/dev/null 2>&1; then
  hf() { huggingface-cli "$@"; }
fi
mkdir -p __CACHE__
hf download __MODEL_ID__ --local-dir __MODEL_DIR__
hf download --repo-type dataset zhuzilin/dapo-math-17k --local-dir __DATA_DIR__
hf download --repo-type dataset zhuzilin/aime-2024 --local-dir __EVAL_DIR__
test -s __DATA_DIR__/dapo-math-17k.jsonl
test -s __EVAL_DIR__/aime-2024.jsonl
"""

CONVERT = r"""
set -euo pipefail
cd __REPO__
source scripts/models/qwen3-8B.sh
export PYTHONPATH="/workspace/Megatron-LM:/workspace/Megatron-Bridge/src${PYTHONPATH:+:$PYTHONPATH}"
if [ -s __TORCH_DIST__/latest_checkpointed_iteration.txt ] && [ -d __TORCH_DIST__/release ]; then
  echo "reusing converted checkpoint at __TORCH_DIST__"
else
  torchrun --nproc-per-node __CARDS__ tools/convert_hf_to_torch_dist.py \
    "${MODEL_ARGS[@]}" \
    --hf-checkpoint __MODEL_DIR__ \
    --save __TORCH_DIST__
fi
test -s __TORCH_DIST__/latest_checkpointed_iteration.txt
test -d __TORCH_DIST__/release
"""

TRAIN = r"""
set -euo pipefail
cd __REPO__
source scripts/models/qwen3-8B.sh
export PYTHONPATH="/workspace/Megatron-LM:/workspace/Megatron-Bridge/src:/workspace/sglang/python${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_MAX_CONNECTIONS=1
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050
export HYDRA_FULL_ERROR=1
export ASCEND_COREDUMP_SIGNAL=none
export TMS_HOOK_MODE=preload
mkdir -p logs
# Upstream's Ascend colocate example starts Ray without configuring a token.
# Slime leaves ray[default] unpinned, and Ray 2.61 enables token auth by default.
# Share a per-run token between the Ray head and the job submission CLI.
set +x
RAY_AUTH_TOKEN="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
export RAY_AUTH_TOKEN
ray start --head --node-ip-address 127.0.0.1 --disable-usage-stats \
  --dashboard-host=0.0.0.0 --dashboard-port=8265 --ray-debugger-external
RUNTIME_ENV_JSON='{"env_vars": {"CUDA_DEVICE_MAX_CONNECTIONS": "1", "RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES": "1", "ASCEND_TOOLKIT_HOME": "/usr/local/Ascend/ascend-toolkit/latest/", "ASCEND_OPP_PATH": "/usr/local/Ascend/ascend-toolkit/latest/opp/", "ASCEND_AICPU_PATH": "/usr/local/Ascend/ascend-toolkit/latest/", "ASCEND_HOME_PATH": "/usr/local/Ascend/ascend-toolkit/latest/", "set_env_path": "/usr/local/Ascend/nnal/atb/set_env.sh", "HYDRA_FULL_ERROR": "1", "RAY_DEBUG_POST_MORTEM": "1"}}'
RUNTIME_ENV_JSON=$(python3 - "$RUNTIME_ENV_JSON" <<'PY'
import json
import os
import sys

runtime_env = json.loads(sys.argv[1])
runtime_env["env_vars"]["PYTHONPATH"] = os.environ["PYTHONPATH"]
print(json.dumps(runtime_env))
PY
)
ray job submit --address="http://127.0.0.1:8265" \
  --runtime-env-json="${RUNTIME_ENV_JSON}" \
  -- python3 train.py \
  --actor-num-nodes 1 \
  --actor-num-gpus-per-node __CARDS__ \
  --rollout-num-gpus __CARDS__ \
  --colocate \
  ${MODEL_ARGS[@]} \
  --hf-checkpoint __MODEL_DIR__ \
  --ref-load __TORCH_DIST__ \
  --load __SAVE_DIR__/ \
  --save __SAVE_DIR__/ \
  --save-interval 20 \
  --prompt-data __DATA_DIR__/dapo-math-17k.jsonl \
  --input-key prompt \
  --label-key label \
  --apply-chat-template \
  --rollout-shuffle \
  --rm-type math \
  --num-rollout __ROLLOUTS__ \
  --rollout-batch-size 8 \
  --n-samples-per-prompt 8 \
  --rollout-max-response-len 1024 \
  --rollout-temperature 0.8 \
  --global-batch-size 64 \
  --balance-data \
  --eval-interval 20 \
  --eval-prompt-data aime __EVAL_DIR__/aime-2024.jsonl \
  --n-samples-per-eval-prompt 4 \
  --eval-max-response-len 4096 \
  --eval-top-p 0.7 \
  --tensor-model-parallel-size __CARDS__ \
  --sequence-parallel \
  --pipeline-model-parallel-size 1 \
  --context-parallel-size 1 \
  --expert-model-parallel-size 1 \
  --expert-tensor-parallel-size 1 \
  --recompute-granularity full \
  --recompute-method uniform \
  --recompute-num-layers 1 \
  --use-dynamic-batch-size \
  --max-tokens-per-gpu 20480 \
  --no-gradient-accumulation-fusion \
  --advantage-estimator grpo \
  --use-kl-loss \
  --kl-loss-coef 0.00 \
  --kl-loss-type low_var_kl \
  --entropy-coef 0.00 \
  --eps-clip 0.2 \
  --eps-clip-high 0.28 \
  --optimizer adam \
  --lr 1e-6 \
  --lr-decay-style constant \
  --weight-decay 0.1 \
  --adam-beta1 0.9 \
  --adam-beta2 0.98 \
  --optimizer-cpu-offload \
  --overlap-cpu-optimizer-d2h-h2d \
  --use-precision-aware-optimizer \
  --rollout-num-gpus-per-engine __CARDS__ \
  --sglang-mem-fraction-static 0.8 \
  --sglang-server-concurrency 32 \
  --sglang-cuda-graph-bs 4 8 16 32 64 128 \
  --sglang-device npu \
  --sglang-disable-radix-cache \
  --sglang-chunked-prefill-size 32768 \
  --sglang-max-prefill-tokens 4000 \
  --sglang-max-total-tokens 327680 \
  --sglang-enable-dp-attention \
  --sglang-enable-dp-lm-head \
  --sglang-attention-backend ascend \
  --attention-dropout 0.0 \
  --hidden-dropout 0.0 \
  --accumulate-allreduce-grads-in-fp32 \
  --attention-softmax-in-fp32 \
  --attention-backend flash \
  --use-flash-attn
"""

CANN = CANN_ENV + r"""
if [ "$INSTALL_MODE" = pip ]; then
  source /workspace/miniforge/etc/profile.d/conda.sh
  conda activate slime-ascend
fi
cd __REPO__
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
    for index in range(visible):
        device = f"npu:{index}"
        if (torch.ones(1, device=device) + 1).item() != 2:
            raise SystemExit(f"NPU tensor check failed on {device}")


def render(template, cards):
    return (
        template.replace("__CACHE__", CACHE)
        .replace("__MODEL_ID__", MODEL_ID)
        .replace("__MODEL_DIR__", MODEL_DIR)
        .replace("__TORCH_DIST__", f"{CACHE}/Qwen3-8B_torch_dist_a2_{os.environ['SLIME_ASCEND_COMMIT']}_{cards}npu")
        .replace("__SAVE_DIR__", SAVE_DIR)
        .replace("__DATA_DIR__", DATA_DIR)
        .replace("__EVAL_DIR__", EVAL_DIR)
        .replace("__ROLLOUTS__", str(ROLLOUTS))
        .replace("__CARDS__", str(cards))
        .replace("__REPO__", REPO)
    )


def route_pytorch_dependencies(install):
    cpu_wheels = "https://download-r2.pytorch.org/whl/cpu/"
    torch = (
        cpu_wheels + "torch-2.10.0%2Bcpu-cp312-cp312-linux_aarch64.whl"
        "#sha256=8de5a36371b775e2d4881ed12cc7f2de400b1ad3d728aa74a281f649f87c9b8c"
    )
    torchvision = (
        cpu_wheels + "torchvision-0.25.0%2Bcpu-cp312-cp312-manylinux_2_28_aarch64.whl"
        "#sha256=727334e9a721cfc1ac296ce0bf9e69d9486821bfa5b1e75a8feb6f78041db481"
    )
    command = (
        r"pip install torch==2\.10\.0 torchvision==0\.25\.0[ \t]+"
        r"(?:\\\n[ \t]*)?--index-url https://download\.pytorch\.org/whl/cpu(?=\s|$)"
    )
    install, count = re.subn(command, f"pip install '{torch}' '{torchvision}'", install)
    if count != 1:
        raise SystemExit("Review the upstream Slime PyTorch install command and ARM64 CPU wheels.")
    return install


def adapt_rust_installer(install):
    setup = (
        'export RUSTUP_HOME="$rust_dir/rustup"\n'
        'export CARGO_HOME="$rust_dir/cargo"\n'
        'export PATH="$CARGO_HOME/bin:$PATH"\n'
    )
    start, found, rest = install.partition(setup)
    command = re.match(
        r"curl --proto '=https' --tlsv1\.2 -fsSL https://sh\.rustup\.rs \|\n"
        r"    sh -s -- -y --profile minimal --default-toolchain ([\w.-]+) --no-modify-path\n",
        rest,
    )
    if not found or not command:
        raise SystemExit("Review the upstream Slime rustup installation block.")
    cargo_setup = r"""export RUSTUP_HOME="$rust_dir/rustup"
rust_cache=/root/.cache/cargo
export CARGO_HOME="$rust_cache"
mkdir -p "$CARGO_HOME"
cat > "$CARGO_HOME/config.toml" <<'CARGO_CONFIG'
[source.crates-io]
replace-with = "rsproxy-sparse"

[source.rsproxy-sparse]
registry = "sparse+https://rsproxy.cn/index/"

[net]
git-fetch-with-cli = true
CARGO_CONFIG
export PATH="$CARGO_HOME/bin:$PATH"
"""
    retry = r"""rust_version=__RUST_VERSION__
for attempt in 1 2 3; do
    if [ "$attempt" -lt 3 ]; then
        rust_dist=https://rsproxy.cn
        bootstrap=https://rsproxy.cn/rustup-init.sh
    else
        rust_dist=https://mirrors.ustc.edu.cn/rust-static
        bootstrap=https://sh.rustup.rs
    fi
    export RUSTUP_HOME="$rust_dir/rustup-$attempt"
    export CARGO_HOME="$rust_cache"
    printf 'Installing Rust %s from %s (attempt %s/3)\n' "$rust_version" "$rust_dist" "$attempt"
    if RUSTUP_DIST_SERVER="$rust_dist" RUSTUP_UPDATE_ROOT="$rust_dist/rustup" \
        timeout --kill-after=15s 600s bash -o pipefail -c '
            curl --proto "=https" --tlsv1.2 -fsSL --max-time 60 "$1" |
                sh -s -- -y --profile minimal --default-toolchain "$2" --no-modify-path
        ' rustup "$bootstrap" "$rust_version"; then
        break
    else
        rc=$?
        if [ "$attempt" -eq 3 ]; then
            exit "$rc"
        fi
        sleep 5
    fi
done
export PATH="$CARGO_HOME/bin:$PATH"
"""
    install_slime = rest[command.end():].replace(
        'python -m pip install --editable "${REPO_ROOT}/slime"',
        'python -m pip install -v --editable "${REPO_ROOT}/slime"',
        1,
    )
    return start + cargo_setup + retry.replace("__RUST_VERSION__", command[1]) + install_slime


def adapt_a2_install():
    root = Path("/workspace/slime-ascend")
    dockerfile = (root / "docker/Dockerfile.a2.ubuntu22.04.cann910.latest").read_text(encoding="utf-8")
    install = (root / "scripts/quick_install.sh").read_text(encoding="utf-8")
    install = route_pytorch_dependencies(install)
    atb_source = "source /usr/local/Ascend/nnal/atb/set_env.sh"
    if install.count(atb_source) != 1:
        raise SystemExit("Review the upstream Slime ATB initialization.")
    # The CANN 9.1 ATB script can read an unset ZSH_VERSION under Bash.
    install = install.replace(atb_source, f"set +u\n{atb_source}\nset -u")
    # Match the A2 Dockerfile: build TE against the active torch/torch_npu
    # environment and remove the other OpenCV wheel before reinstalling Triton.
    install, te_count = re.subn(
        r"(cd TransformerEngineNPU/\ngit checkout [^\n]+\npip install -e \.)(?: --no-build-isolation)?(?=\n)",
        r"\1 --no-build-isolation",
        install,
        count=1,
    )
    if not te_count:
        raise SystemExit("Review the upstream TransformerEngineNPU installation block.")
    install = install.replace(
        "pip uninstall triton triton_ascend -y",
        "pip uninstall -y triton triton-ascend opencv-python",
        1,
    )
    bundle_pattern = (
        r'https://github\.com/sgl-project/sgl-kernel-npu/releases/download/'
        r'[^\s"]+/sgl-kernel-npu-[^\s"]+-{device}-aarch64\.zip'
    )
    a2_bundle = re.search(bundle_pattern.format(device="910b"), dockerfile)
    a3_bundle = re.search(bundle_pattern.format(device="a3"), install)
    a2_sum = re.search(r'([a-f0-9]{64})\s+sgl-kernel-npu-910b\.zip', dockerfile)
    a3_sum = re.search(r'([a-f0-9]{64})\s+sgl-kernel-npu-a3\.zip', install)
    if not all((a2_bundle, a3_bundle, a2_sum, a3_sum)):
        raise SystemExit("Upstream changed the NPU bundle layout. Review quick_install.sh and the A2 Dockerfile.")
    install = install.replace(a3_bundle[0], a2_bundle[0]).replace(a3_sum[0], a2_sum[0])
    install = install.replace("sgl-kernel-npu-a3.zip", "sgl-kernel-npu-910b.zip")
    upstream_installer = root / "scripts/install_slime.sh"
    adapted_installer = upstream_installer.with_name("install_slime.ttfhw.sh")
    adapted_installer.write_text(adapt_rust_installer(upstream_installer.read_text(encoding="utf-8")), encoding="utf-8")
    install = install.replace("/scripts/install_slime.sh", "/scripts/install_slime.ttfhw.sh")
    (root / "scripts/quick_install.ttfhw-a2.sh").write_text(install, encoding="utf-8")
    print(f"Using the A2 Dockerfile's kernel bundle {a2_bundle[0]} ({a2_sum[1]})")


def prepare(steps, meta, cann):
    if INSTALL_MODE == "pip":
        rc = run_step(
            steps, "运行官方本地安装脚本（A2）", ["bash", "-c", A2_INSTALL, "install", __file__],
            "install.log", 10800, "quick_install.sh 安装完成",
        )
        if rc:
            return rc
    rc = run_step(
        steps, "检查镜像环境", ["bash", "-c", cann, "cann", "bash", "-c", ENV_CHECK],
        "environment.log", ENV_TIMEOUT, "Python、torch、torch_npu 与 slime 已就绪",
    )
    if rc:
        return rc
    versions = {}
    for line in (LOG_DIR / "environment.log").read_text(encoding="utf-8", errors="replace").splitlines():
        match = re.match(r"^([\w.-]+)=(\S+)$", line.strip())
        if match:
            versions[match.group(1)] = match.group(2)
    meta["versions"] = versions

    rc = run_step(
        steps, "检查 NPU 和设备计算",
        ["bash", "-c", cann, "cann", "python3", "-u", __file__, "probe-npu"],
        "npu_check.log", 600, f"{meta['allocated_npu_count']} 张 NPU 均完成张量运算",
    )
    if rc:
        return rc
    meta["verified_npu_count"] = meta["allocated_npu_count"]

    rc = run_step(
        steps, "下载模型与数据集",
        ["bash", "-c", cann, "cann", "bash", "-c", render(DOWNLOAD, meta["allocated_npu_count"])],
        "download.log", MODEL_TIMEOUT, f"{MODEL_ID} 与 DAPO / AIME 数据集已下载",
    )
    if rc:
        return rc

    rc = run_step(
        steps, "转换 Megatron 权重",
        ["bash", "-c", cann, "cann", "bash", "-c", render(CONVERT, meta["allocated_npu_count"])],
        "convert.log", CONVERT_TIMEOUT, "Hugging Face 权重已转换为 torch_dist",
    )
    if rc:
        return rc
    return 0


def verify(steps, meta, cann):
    log_name = "train.log"
    rc = run_step(
        steps, "colocate GRPO 训练",
        ["bash", "-c", cann, "cann", "bash", "-c", render(TRAIN, meta["allocated_npu_count"])],
        log_name, TRAIN_TIMEOUT, f"完成 {ROLLOUTS} 个 rollout",
    )
    log_text = (LOG_DIR / log_name).read_text(encoding="utf-8", errors="replace")
    checkpoints = sorted(Path(SAVE_DIR).glob("iter_*")) if Path(SAVE_DIR).is_dir() else []
    meta["checkpoints"] = [path.name for path in checkpoints]
    lines = [line.strip() for line in log_text.splitlines() if "rollout" in line.lower() or "train/step" in line]
    preview = "\n".join(lines[-8:])
    if rc:
        return rc, preview
    trained_steps = {int(step) for step in re.findall(r"\bstep (\d+): \{[^\n]*['\"]train/step['\"]:", log_text)}
    if not set(range(ROLLOUTS)).issubset(trained_steps):
        steps[-1].update(status="FAIL", summary=f"缺少预期的 {ROLLOUTS} 个训练步，见 {log_name}")
        return 1, preview
    steps[-1]["summary"] = f"完成 {ROLLOUTS} 个 rollout"
    return 0, preview


def main():
    if sys.argv[1:] == ["adapt-a2-install"]:
        adapt_a2_install()
        return 0
    if sys.argv[1:] == ["probe-npu"]:
        probe_npu()
        return 0

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    steps = []
    devices = os.environ.get("ASCEND_VISIBLE_DEVICES", "")
    cards = int(os.environ["ALLOCATED_NPU_COUNT"])
    cann = CANN.replace("__REPO__", REPO)
    meta = {
        "model_id": MODEL_ID,
        "allocated_npu_count": cards,
        "verified_npu_count": 0,
        "visible_devices": devices,
        "num_rollouts": ROLLOUTS,
    }
    result = {
        "project": "slime",
        "doc_url": DOC_URL,
        "overall_status": "FAIL",
        "meta": meta,
        "steps": steps,
        "infer_preview": "",
    }
    try:
        rc = prepare(steps, meta, cann)
        preview = ""
        if rc == 0:
            rc, preview = verify(steps, meta, cann)
        result["infer_preview"] = preview
        if rc == 0:
            result["overall_status"] = "PASS"
        return rc
    finally:
        (LOG_DIR / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )


if __name__ == "__main__":
    raise SystemExit(main())
