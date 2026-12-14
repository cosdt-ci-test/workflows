#!/usr/bin/env python3
"""Verify Twinkle source installation and tensor addition on one Ascend NPU."""

import json
import os
import subprocess
import time
from pathlib import Path


WORK = Path("/tmp/twinkle-test")
LOG_DIR = Path(os.environ.get("POD_LOG_DIR", "/tmp/doc-test-logs"))

ENV = r"""
set -eo pipefail
if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
else
    source /usr/local/Ascend/cann/set_env.sh
fi
export PIP_INDEX_URL=https://mirrors.huaweicloud.com/repository/pypi/simple
export PIP_DEFAULT_TIMEOUT=90 PIP_RETRIES=5
export PIP_CONSTRAINT="$PWD/torch-versions.txt"
"""

# 仅验证昇腾指南的 pip 安装和单卡示例。Megatron 路线在本次 NPU 环境中初始化失败，
# Twinkle 的 patch_megatron_clip_chunk() 无条件导入了不可用的
# transformer_engine.pytorch.optimizers.fused_adam，训练未启动。
# https://github.com/opensourceways/TTFHW/actions/runs/49107702127
INSTALL = r"""
python3 --version
printf 'torch==2.7.1\ntorch_npu==2.7.1\n' > "$PIP_CONSTRAINT"
pip install torch==2.7.1 torch_npu==2.7.1
cd twinkle
pip install -e ".[transformers,ray]"
"""

CHECK = r"""
python3 - <<'PY'
import os
import torch
import torch_npu
import twinkle
import transformers
import ray

print("Twinkle:", twinkle.__file__)
print("PyTorch version:", torch.__version__)
print("torch_npu version:", torch_npu.__version__)
print("NPU available:", torch.npu.is_available())
print("NPU device count:", torch.npu.device_count())
if not torch.npu.is_available() or torch.npu.device_count() != int(os.environ["ALLOCATED_NPU_COUNT"]):
    raise RuntimeError("Visible NPUs do not match the Pod allocation")
print("Current NPU device:", torch.npu.current_device())
print("NPU device name:", torch.npu.get_device_name(0))
x = torch.randn(3, 3).npu()
y = torch.randn(3, 3).npu()
z = x + y
if z.device.type != "npu":
    raise RuntimeError(f"Unexpected output device: {z.device}")
torch.testing.assert_close(z.cpu(), x.cpu() + y.cpu())
print("NPU computation test passed:", z.shape, z.device)
PY
"""

def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    count = int(os.environ["ALLOCATED_NPU_COUNT"])
    result = {
        "project": "twinkle", "doc_url": os.environ["DOC_URL"],
        "overall_status": "FAIL", "steps": [], "meta": {}, "infer_preview": "",
    }
    stages = [
        ("源码安装 Twinkle", "install.log", INSTALL, 2400),
        ("NPU 张量加法与数值校验", "npu.log", CHECK, 300),
    ]
    try:
        if count != 1:
            raise RuntimeError(f"Expected one NPU, got {count}")
        result["twinkle_commit"] = (LOG_DIR / "sources.log").read_text().strip()
        for name, filename, script, timeout in stages:
            start = time.monotonic()
            path = LOG_DIR / filename
            with path.open("w", encoding="utf-8") as log, subprocess.Popen(
                ["timeout", "--kill-after=30s", str(timeout), "bash", "-c", ENV + script],
                cwd=WORK, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, encoding="utf-8", errors="replace",
            ) as proc:
                for line in proc.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                rc = proc.wait()
            summary = f"退出码 {rc}，见 {filename}" if rc else filename
            result["steps"].append({
                "name": name, "status": "FAIL" if rc else "PASS", "summary": summary,
                "duration_seconds": round(time.monotonic() - start),
            })
            if rc:
                return rc
        result["meta"]["verified_npu_count"] = count
        result["overall_status"] = "PASS"
        return 0
    finally:
        (LOG_DIR / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
