#!/usr/bin/env python3
"""Install the official TileLang-Ascend wheel and run the README GEMM example."""

import json
import os
import subprocess
import time
from pathlib import Path


LOG_DIR = Path(os.environ.get("POD_LOG_DIR", "/tmp/doc-test-logs"))
INPUT_DIR = Path("/tmp/doc-test-inputs")
EXAMPLE = "examples/gemm/example_gemm.py"
SUCCESS = "Kernel Output Match!"
RELEASE = "TileLang-ascend-v0.1.2.000-release"
WHEEL = "tilelang-0.1.4+ubuntu.24.3.cann910-cp312-cp312-linux_aarch64.whl"
WHEEL_SHA256 = "6545d48550959eef4208c934d09c5a529ce720ff8a8bcd3e0f9e5a7687138922"
RELEASES_URL = "https://github.com/tile-ai/tilelang-ascend/releases/download"
DOWNLOAD = r"""
set -euo pipefail
upstream="__RELEASES_URL__/__RELEASE__/__WHEEL_ESCAPED__"
partial="__WHEEL__.part"
touch "$partial"
for attempt in 1 2 3 4; do
  offset="$(wc -c < "$partial")"
  printf 'Wheel download attempt %s/4, starting at byte %s\n' "$attempt" "$offset"
  if curl --fail --location --show-error --silent --continue-at - \
    --connect-timeout 15 --max-time 600 --speed-limit 1024 --speed-time 120 \
    --write-out 'HTTP %{http_code}, received %{size_download} bytes in %{time_total}s, average %{speed_download} B/s\n' \
    --output "$partial" "$upstream" 2>&1 \
    | sed -E "s#x-access-token:[^@[:space:]]+@#x-access-token:***@#g"; then
    break
  else
    rc=$?
  fi
  if [ "$attempt" -eq 4 ]; then
    exit "$rc"
  fi
  sleep 5
done
printf '%s  %s\n' "__WHEEL_SHA256__" "$partial" | sha256sum -c -
mv "$partial" "__WHEEL__"
"""
CANN_ENV = """
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
export ASCEND_HOME_PATH=/usr/local/Ascend/ascend-toolkit/latest
export PIP_INDEX_URL=https://mirrors.huaweicloud.com/repository/pypi/simple
"""
PREREQUISITES = """
python --version
getconf GNU_LIBC_VERSION
npu-smi info
pip install torch==2.10.0 torch-npu==2.10.0.post6
python - <<'PY'
import torch
import torch_npu

print("torch", torch.__version__, "torch-npu", torch_npu.__version__)
visible = torch.npu.device_count()
if visible != 1:
    raise SystemExit(f"Expected one visible NPU, found {visible}")
print(torch.ones(1, device="npu:0"))
PY
"""


def run_step(steps, directory, name, log_name, timeout, script, summary, success_line=None):
    started = time.monotonic()
    print(f"::group::{name}", flush=True)
    matched = success_line is None
    try:
        with (LOG_DIR / log_name).open("w", encoding="utf-8") as log, subprocess.Popen(
            ["timeout", "--kill-after=30s", str(timeout), "bash", "-c", CANN_ENV + script],
            cwd=directory,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        ) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                if line.strip() == success_line:
                    matched = True
            rc = process.wait()
    finally:
        print("::endgroup::", flush=True)

    if rc:
        summary = f"退出码 {rc}，见 {log_name}"
    elif not matched:
        rc = 1
        summary = f"日志缺少 {success_line}，见 {log_name}"
    steps.append({
        "name": name, "status": "PASS" if rc == 0 else "FAIL",
        "duration_seconds": round(time.monotonic() - started), "summary": summary,
    })
    return rc


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    steps = []
    meta = {"example": EXAMPLE, "verified_npu_count": 0}
    result = {"overall_status": "FAIL", "meta": meta, "steps": steps}
    try:
        example = INPUT_DIR / EXAMPLE
        if not example.is_file():
            steps.append({"name": "检查上游验证文件", "status": "FAIL", "summary": "需要一个官方 wheel 和 GEMM 示例"})
            return 1
        meta["tilelang_wheel"] = WHEEL
        meta["tilelang_commit"] = (INPUT_DIR / "tilelang-commit.txt").read_text(encoding="utf-8").strip()
        download = (
            DOWNLOAD.replace("__RELEASES_URL__", RELEASES_URL)
            .replace("__RELEASE__", RELEASE)
            .replace("__WHEEL_ESCAPED__", WHEEL.replace("+", "%2B"))
            .replace("__WHEEL_SHA256__", WHEEL_SHA256)
            .replace("__WHEEL__", WHEEL)
        )
        rc = run_step(
            steps, INPUT_DIR, "下载官方 wheel", "wheel_download.log", 2400,
            download, f"{WHEEL} 已通过 SHA256 校验",
        )
        if rc:
            return rc
        rc = run_step(
            steps, INPUT_DIR, "准备 CANN 和 PyTorch 环境", "environment.log", 1200,
            PREREQUISITES, "单张 NPU 张量运算通过",
        )
        if rc:
            return rc
        meta["verified_npu_count"] = 1
        rc = run_step(
            steps, INPUT_DIR, "按文档安装官方 wheel", "install.log", 900,
            "pip install tilelang-*.whl", meta["tilelang_wheel"],
        )
        if rc:
            return rc
        rc = run_step(
            steps, example.parent, "运行官方 GEMM 示例", "gemm.log", 600,
            "python example_gemm.py", SUCCESS, success_line=SUCCESS,
        )
        if rc == 0:
            result["overall_status"] = "PASS"
        return rc
    finally:
        (LOG_DIR / "result.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )


if __name__ == "__main__":
    raise SystemExit(main())
