#!/usr/bin/env python3
"""Prepare and verify the documented cache-dit single-NPU inference example."""

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


LOG_DIR = Path(os.environ.get("POD_LOG_DIR", "/tmp/doc-test-logs"))
MODEL_ID = os.environ.get("MODEL_ID", "black-forest-labs/FLUX.1-dev")
DOC_URL = os.environ.get(
    "DOC_URL", "https://github.com/vipshop/cache-dit/blob/main/docs/user_guide/ASCEND_NPU.md",
)
WORK_DIR = "/tmp/cache-dit-work"
MODEL_TIMEOUT = 14400
INFER_TIMEOUT = 3600

# The diffusers component tree of FLUX.1-dev. FluxPipeline.from_pretrained reads
# only these files; the repository root also carries flux1-dev.safetensors
# (22.2 GB) and ae.safetensors, which duplicate the transformer and VAE components.
MODEL_PATTERNS = (
    "model_index.json",
    "*/*.json",
    "*/model.safetensors",
    "*/model-*.safetensors",
    "*/diffusion_pytorch_model*.safetensors",
    "tokenizer/*",
    "tokenizer_2/*",
)
SHARD_INDEXES = (
    "transformer/diffusion_pytorch_model.safetensors.index.json",
    "text_encoder_2/model.safetensors.index.json",
)
MODEL_FILES = (
    "model_index.json",
    "text_encoder/model.safetensors",
    "vae/diffusion_pytorch_model.safetensors",
)

INSTALL = r"""
set -euo pipefail
export PIP_INDEX_URL=https://mirrors.huaweicloud.com/repository/pypi/simple
python3 --version
pip install -U cache-dit
pip install opencv-python-headless einops imageio-ffmpeg ftfy
pip install einops sentencepiece accelerate
python3 - <<'PY'
import importlib.metadata as metadata

print("CACHE_DIT_VERSION=" + metadata.version("cache-dit"))
for package in ("torch", "torch-npu", "torchvision", "diffusers", "transformers"):
    try:
        print(f"{package}={metadata.version(package)}")
    except metadata.PackageNotFoundError:
        print(f"{package}=missing")
PY
"""

CANN = r"""
set -e
export CANN_path="${CANN_path:-/usr/local/Ascend}"
for f in "$CANN_path/ascend-toolkit/set_env.sh" /usr/local/Ascend/nnal/atb/set_env.sh; do
  if [[ -f "$f" ]]; then
    source "$f"
  fi
done
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
mkdir -p __WORK_DIR__
cd __WORK_DIR__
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


def download_model():
    try:
        from modelscope import snapshot_download
    except ImportError as error:
        # The image's modelscope can be too new for its huggingface_hub.
        print(f"modelscope import failed ({error}); installing modelscope==1.37.0", flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "modelscope==1.37.0"], check=True,
        )
        from modelscope import snapshot_download

    for attempt in range(1, 4):
        try:
            model_path = Path(snapshot_download(MODEL_ID, allow_patterns=list(MODEL_PATTERNS)))
            break
        except Exception as error:
            if attempt == 3:
                raise
            print(
                f"ModelScope download failed ({type(error).__name__}: {error}). "
                f"Retrying attempt {attempt + 1}/3.",
                flush=True,
            )
            time.sleep(30)

    return model_path


def prepare_model():
    from cluster_cache import check_weights, lookup, readable

    def validate(folder):
        for name in MODEL_FILES + ("tokenizer/tokenizer_config.json", "tokenizer_2/tokenizer_config.json"):
            readable(folder / name)
        for name in SHARD_INDEXES:
            check_weights(folder, name)

    model_path = lookup(MODEL_ID, validate) or download_model()
    required = set(MODEL_FILES)
    for index_name in SHARD_INDEXES:
        index = json.loads((model_path / index_name).read_text(encoding="utf-8"))
        shards = set(index["weight_map"].values())
        if not shards:
            raise SystemExit(f"No weight shards listed in {index_name}")
        required |= {f"{index_name.split('/')[0]}/{shard}" for shard in shards}
    missing = [
        name for name in sorted(required)
        if not (model_path / name).is_file() or not (model_path / name).stat().st_size
    ]
    if missing:
        raise SystemExit(f"Incomplete model snapshot for {MODEL_ID}: {', '.join(missing)}")
    print(f"Verified {len(required)} model files for {MODEL_ID}")
    print(f"CACHE_DIT_MODEL_PATH={model_path}")


def prepare(steps, meta, cann):
    rc = run_step(
        steps, "按文档安装 cache-dit", ["bash", "-c", INSTALL], "install.log", 1800,
        "cache-dit 与文档依赖已安装",
    )
    if rc:
        return rc
    version = re.search(
        r"^CACHE_DIT_VERSION=(\S+)$", (LOG_DIR / "install.log").read_text(encoding="utf-8"), re.MULTILINE,
    )
    if version:
        meta["cache_dit_version"] = version.group(1)
        steps[-1]["summary"] += f" {version.group(1)}"

    rc = run_step(
        steps, "检查 NPU 和设备计算",
        ["bash", "-c", cann, "cann", sys.executable, "-u", __file__, "probe-npu"],
        "npu_check.log", 300, f"{meta['allocated_npu_count']} 张 NPU 均完成张量运算",
    )
    if rc:
        return rc
    meta["verified_npu_count"] = meta["allocated_npu_count"]

    model_log = LOG_DIR / "model_prepare.log"
    rc = run_step(
        steps, "准备 FLUX.1-dev 模型快照", [sys.executable, "-u", __file__, "prepare-model"],
        model_log.name, MODEL_TIMEOUT, f"{MODEL_ID} 的权重索引和分片已校验",
    )
    if rc:
        return rc
    snapshot = re.search(
        r"^CACHE_DIT_MODEL_PATH=(/[^\r\n]+)$", model_log.read_text(encoding="utf-8"), re.MULTILINE,
    )
    if not snapshot:
        steps[-1].update(status="FAIL", summary="未得到已校验的模型快照路径，见 model_prepare.log")
        return 1
    meta["model_snapshot"] = snapshot.group(1)
    return 0


def infer_preview(log_text):
    keys = (
        "- Device:", "- Optimization:", "- Load Time:", "- Warmup Time:",
        "- Inference Time:", "Image saved to",
    )
    lines = [line.strip() for line in log_text.splitlines() if any(key in line for key in keys)]
    return "\n".join(lines[-8:])


def verify(steps, meta, cann):
    command = [
        "bash", "-c", cann, "cann", "env", f"FLUX_DIR={meta['model_snapshot']}",
        "python3", "-m", "cache_dit.generate", "flux",
        "--cache-config", "type=DBCache",
        "--attn-config", "type=_native_npu",
        "--offload-config", "cpu_offload",
    ]
    print(f"Inference command: {command[6:]}", flush=True)
    log_name = "generate.log"
    rc = run_step(steps, "单卡 NPU 推理", command, log_name, INFER_TIMEOUT, "")
    log_text = (LOG_DIR / log_name).read_text(encoding="utf-8", errors="replace")
    preview = infer_preview(log_text)
    if rc:
        return rc, preview
    if "Image saved to" not in log_text:
        steps[-1].update(status="FAIL", summary=f"日志缺少 Image saved to，见 {log_name}")
        return 1, preview
    steps[-1]["summary"] = "DBCache 推理完成并输出图片"
    return 0, preview


def main():
    if sys.argv[1:] == ["probe-npu"]:
        probe_npu()
        return 0
    if sys.argv[1:] == ["prepare-model"]:
        prepare_model()
        return 0

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    steps = []
    devices = os.environ.get("ASCEND_VISIBLE_DEVICES", "")
    cann = CANN.replace("__WORK_DIR__", WORK_DIR)
    meta = {
        "model_id": MODEL_ID,
        "allocated_npu_count": int(os.environ["ALLOCATED_NPU_COUNT"]),
        "verified_npu_count": 0,
        "visible_devices": devices,
    }
    result = {
        "project": "cache-dit",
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
