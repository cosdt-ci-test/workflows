#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""In-container verification runner for ms-swift NPU-support.html."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

DOC_URL = os.environ.get(
    "DOC_URL", "https://swift.readthedocs.io/zh-cn/latest/BestPractices/NPU-support.html",
)
LOG_DIR = Path(os.environ.get("POD_LOG_DIR", "/tmp/doc-test-logs"))
WORK_DIR = Path(os.environ.get("POD_WORK_DIR", "/tmp/ms-swift-work"))


def load_cann_env() -> dict[str, str]:
    """Source Ascend CANN/NNAL env scripts in a subshell and return updated env."""
    env = os.environ.copy()
    source_cmd = (
        "for f in /usr/local/Ascend/ascend-toolkit/set_env.sh "
        "/usr/local/Ascend/cann/set_env.sh "
        "/usr/local/Ascend/nnal/atb/set_env.sh; do "
        "[ -f \"$f\" ] && source \"$f\" >/dev/null 2>&1 || true; "
        "done; "
        "env -0"
    )
    proc = subprocess.run(["bash", "-c", source_cmd], env=env, capture_output=True)
    if proc.returncode == 0 and proc.stdout:
        parsed: dict[str, str] = {}
        for item in proc.stdout.split(b"\x00"):
            if b"=" not in item:
                continue
            k, v = item.split(b"=", 1)
            parsed[k.decode("utf-8", "replace")] = v.decode("utf-8", "replace")
        env.update(parsed)

    # Ensure driver libs (e.g. libc_sec.so for npu-smi) are on LD_LIBRARY_PATH if present.
    driver_lib_dirs = [
        "/usr/local/Ascend/driver/lib64/common",
        "/usr/local/Ascend/driver/lib64/driver",
        "/usr/local/Ascend/driver/lib64",
    ]
    existing_ld = [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p]
    for d in driver_lib_dirs:
        if os.path.isdir(d) and d not in existing_ld:
            existing_ld.append(d)
    if existing_ld:
        env["LD_LIBRARY_PATH"] = ":".join(existing_ld)
    return env


def run_logged_shell(
    step_name: str,
    script: str,
    env: dict[str, str],
    timeout_sec: int = 3600,
) -> tuple[int, int, str]:
    """Run a bash script, stream output live, save to step log, and return (rc, dur, tail)."""
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / f"{step_name}.log"
    t0 = time.monotonic()
    chunks: list[str] = []

    print(f"\n========== [{step_name}] START ==========", flush=True)
    proc = subprocess.Popen(
        ["bash", "-c", script],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
    )
    assert proc.stdout is not None
    with log_file.open("w", encoding="utf-8") as lf:
        try:
            while True:
                line = proc.stdout.readline()
                if not line and proc.poll() is not None:
                    break
                if line:
                    sys.stdout.write(line)
                    sys.stdout.flush()
                    lf.write(line)
                    chunks.append(line)
                if time.monotonic() - t0 > timeout_sec:
                    proc.kill()
                    msg = f"\n[TIMEOUT] Step {step_name} exceeded {timeout_sec}s\n"
                    sys.stdout.write(msg)
                    lf.write(msg)
                    chunks.append(msg)
                    break
        finally:
            proc.stdout.close()
    rc = proc.wait()
    dur = int(round(time.monotonic() - t0))
    print(f"========== [{step_name}] END (rc={rc}, duration={dur}s) ==========", flush=True)
    tail = "".join(chunks[-40:])
    return rc, dur, tail


def get_pkg_versions(env: dict[str, str]) -> dict[str, str]:
    """Query Python, torch, torch_npu, and ms-swift versions using CANN env."""
    code = (
        "import json, sys, importlib.metadata as md\n"
        "out = {'python_version': sys.version.split()[0]}\n"
        "for key, pkg in [('torch_version','torch'),('torch_npu_version','torch-npu'),('swift_version','ms-swift')]:\n"
        "    try:\n"
        "        out[key] = md.version(pkg)\n"
        "    except Exception:\n"
        "        out[key] = 'missing'\n"
        "print(json.dumps(out))\n"
    )
    proc = subprocess.run(["python3", "-c", code], env=env, capture_output=True, text=True)
    if proc.returncode == 0:
        try:
            return json.loads(proc.stdout.strip().splitlines()[-1])
        except Exception:
            pass
    return {}


def dataset_slice(dataset_id: str, count: int) -> str:
    """Replace or append #<count> sample slice suffix on a ModelScope dataset ID."""
    base = dataset_id.split("#", 1)[0].strip()
    return f"{base}#{count}"


def main() -> int:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    install_mode = os.environ.get("INSTALL_MODE", "docker").strip().lower()
    requested_npu = int(os.environ.get("REQUESTED_NPU_COUNT", "8"))
    allocated_npu = int(os.environ.get("ALLOCATED_NPU_COUNT", str(requested_npu)))
    model_id = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-7B-Instruct").strip()
    dataset_id = os.environ.get("DATASET_ID", "AI-ModelScope/alpaca-gpt4-data-zh#1000").strip()
    max_steps = int(os.environ.get("MAX_STEPS", "10"))
    env = load_cann_env()
    steps_report: list[dict] = []
    meta: dict = {
        "effective_nproc": allocated_npu,
        "model_id": model_id,
        "dataset_id": dataset_id,
        "max_steps": max_steps,
    }
    infer_preview = ""
    overall_ok = True

    def write_result(status: str) -> None:
        meta.update(get_pkg_versions(env))
        payload = {
            "project": "ms-swift",
            "doc_url": DOC_URL,
            "overall_status": status,
            "meta": meta,
            "steps": steps_report,
            "infer_preview": infer_preview,
        }
        (LOG_DIR / "result.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        # 1. Environment inspection (+ optional pip installation)
        step1_script = """
set -euo pipefail
uname -a
cat /etc/os-release || true
df -h / /tmp || true
ls -la /dev/davinci* /dev/devmm_svm /dev/hisi_hdc 2>&1 || true
echo "ASCEND_VISIBLE_DEVICES=${ASCEND_VISIBLE_DEVICES:-<unset>}"
npu-smi info || true
"""
        if install_mode == "pip":
            step1_script += """
python3 -m pip --version
python3 -m pip config set global.index-url https://mirrors.huaweicloud.com/repository/pypi/simple
python3 -m pip config set global.trusted-host mirrors.huaweicloud.com
python3 -m pip config set global.timeout 120
python3 -m pip install ms-swift -U
if ! python3 -c "import torch, torch_npu" >/dev/null 2>&1; then
  python3 -m pip install torch==2.10.0 torchvision==0.25.0 torchaudio==2.10.0
  python3 -m pip install torch_npu==2.10.0.post4 decorator --extra-index-url https://mirrors.huaweicloud.com/ascend/repos/pypi
fi
df -h / /tmp || true
"""
        step1_script += """
python3 -c "import torch, torch_npu, swift; print('torch:', torch.__version__, 'torch_npu:', torch_npu.__version__, 'swift:', getattr(swift, '__version__', 'installed'))"
swift sft --help >/dev/null
echo "ENV_AND_INSTALL_OK"
"""
        step1_timeout = 3600 if install_mode == "pip" else 1800
        rc1, dur1, _ = run_logged_shell("step1_env_and_install", step1_script, env, timeout_sec=step1_timeout)
        if rc1 != 0:
            overall_ok = False
            steps_report.append({
                "name": "1. 环境与安装检查",
                "status": "FAIL",
                "duration_seconds": dur1,
                "summary": f"rc={rc1}，请查看 step1_env_and_install.log",
            })
            for skip_name in ["2. NPU 可用性检查", "3. LoRA SFT 微调", "4. 离线推理验证"]:
                steps_report.append({"name": skip_name, "status": "SKIP", "duration_seconds": 0, "summary": "前置步骤失败"})
            return 1
        steps_report.append({
            "name": "1. 环境与安装检查",
            "status": "PASS",
            "duration_seconds": dur1,
            "summary": f"mode={install_mode}，swift 与 torch_npu 就绪",
        })

        # 2. NPU availability check (verbatim doc snippet)
        effective_nproc = allocated_npu
        first_dev = "0"
        step2_env = env.copy()

        step2_script = f"""
set -euo pipefail
python3 - <<'PY'
from transformers.utils import is_torch_npu_available
import torch
import torch_npu  # noqa: F401

avail = is_torch_npu_available()
cnt = torch.npu.device_count()
print("is_torch_npu_available:", avail)
print("device_count:", cnt)
assert avail is True, "is_torch_npu_available() returned False"
assert cnt == {allocated_npu}, f"expected {allocated_npu} NPU device, got {{cnt}}"
t = torch.randn(10, device="npu:0")
print("npu:0 tensor:", t)
PY
"""
        rc2, dur2, _ = run_logged_shell("step2_npu_check", step2_script, step2_env, timeout_sec=300)
        if rc2 != 0:
            overall_ok = False
            steps_report.append({
                "name": "2. NPU 可用性检查",
                "status": "FAIL",
                "duration_seconds": dur2,
                "summary": f"rc={rc2} (expected={allocated_npu})",
            })
            for skip_name in ["3. LoRA SFT 微调", "4. 离线推理验证"]:
                steps_report.append({"name": skip_name, "status": "SKIP", "duration_seconds": 0, "summary": "前置步骤失败"})
            return 1
        steps_report.append({
            "name": "2. NPU 可用性检查",
            "status": "PASS",
            "duration_seconds": dur2,
            "summary": f"is_torch_npu_available=True, expected={allocated_npu}, NPROC={effective_nproc}",
        })

        from cluster_cache import lookup, readable

        cached_model = lookup(model_id)
        if cached_model:
            model_id = str(WORK_DIR / Path(model_id).name)
            Path(model_id).symlink_to(cached_model, target_is_directory=True)
        repo, separator, count = dataset_id.partition("#")
        if repo == "AI-ModelScope/alpaca-gpt4-data-zh":
            dataset = lookup(repo, lambda path: readable(path / "train.csv"), dataset=True)
            if dataset:
                local = WORK_DIR / "train.csv"
                local.symlink_to(dataset / "train.csv")
                dataset_id = f"{local}{separator}{count}"

        # 3. LoRA SFT (matching doc flags, bounded via max_steps & dataset slice)
        sft_out = WORK_DIR / "output"
        step3_env = env.copy()
        if effective_nproc > 1:
            step3_env["NPROC_PER_NODE"] = str(effective_nproc)
        else:
            step3_env.pop("NPROC_PER_NODE", None)

        step3_script = f"""
set -euo pipefail
rm -rf "{sft_out}"
mkdir -p "{sft_out}"
swift sft \\
    --model "{model_id}" \\
    --dataset "{dataset_id}" \\
    --split_dataset_ratio 0.01 \\
    --torch_dtype bfloat16 \\
    --tuner_type lora \\
    --target_modules all-linear \\
    --lora_rank 8 \\
    --lora_alpha 32 \\
    --per_device_train_batch_size 1 \\
    --per_device_eval_batch_size 1 \\
    --gradient_accumulation_steps 2 \\
    --learning_rate 1e-4 \\
    --max_length 1024 \\
    --max_steps {max_steps} \\
    --save_steps {max_steps} \\
    --eval_steps {max_steps} \\
    --save_total_limit 1 \\
    --logging_steps 1 \\
    --output_dir "{sft_out}"

CKPT_DIR=$(ls -dt "{sft_out}"/*/checkpoint-* 2>/dev/null | head -n 1 || true)
echo "CKPT_DIR=${{CKPT_DIR}}"
test -n "$CKPT_DIR"
test -f "$CKPT_DIR/adapter_config.json"
echo "$CKPT_DIR" > "{WORK_DIR}/latest_ckpt.txt"
"""
        rc3, dur3, _ = run_logged_shell("step3_lora_sft", step3_script, step3_env, timeout_sec=5400)
        ckpt_file = WORK_DIR / "latest_ckpt.txt"
        ckpt_dir = ckpt_file.read_text(encoding="utf-8").strip() if ckpt_file.exists() else ""
        if rc3 != 0 or not ckpt_dir:
            overall_ok = False
            steps_report.append({
                "name": "3. LoRA SFT 微调",
                "status": "FAIL",
                "duration_seconds": dur3,
                "summary": f"rc={rc3}，model={model_id}，NPROC={effective_nproc}",
            })
            steps_report.append({"name": "4. 离线推理验证", "status": "SKIP", "duration_seconds": 0, "summary": "前置 SFT 失败"})
            return 1
        steps_report.append({
            "name": "3. LoRA SFT 微调",
            "status": "PASS",
            "duration_seconds": dur3,
            "summary": f"NPROC={effective_nproc}, max_steps={max_steps}, ckpt={Path(ckpt_dir).name}",
        })

        # 4. Offline LoRA inference verification
        infer_result = WORK_DIR / "infer_results.jsonl"
        val_ds = dataset_slice(dataset_id, 2)
        step4_env = env.copy()
        step4_env["ASCEND_RT_VISIBLE_DEVICES"] = first_dev
        step4_env.pop("NPROC_PER_NODE", None)

        step4_script = f"""
set -euo pipefail
rm -f "{infer_result}"
ASCEND_RT_VISIBLE_DEVICES="{first_dev}" \\
swift infer \\
    --adapters "{ckpt_dir}" \\
    --load_data_args true \\
    --val_dataset "{val_ds}" \\
    --result_path "{infer_result}" \\
    --stream false \\
    --temperature 0 \\
    --max_new_tokens 128

test -s "{infer_result}"
cp "{infer_result}" "{LOG_DIR}/infer_results.jsonl"
python3 - <<'PY'
import json
from pathlib import Path
rows = [json.loads(line) for line in Path("{infer_result}").read_text(encoding="utf-8").splitlines() if line.strip()]
print("infer row count:", len(rows))
assert len(rows) >= 1, "No inference rows produced"
resp = str(rows[0].get("response", "")).strip()
print("sample response:", resp[:300])
assert resp, "Empty response field in infer_results.jsonl"
PY
"""
        rc4, dur4, _ = run_logged_shell("step4_lora_infer", step4_script, step4_env, timeout_sec=1800)
        if infer_result.exists():
            try:
                first_row = json.loads(infer_result.read_text(encoding="utf-8").splitlines()[0])
                infer_preview = str(first_row.get("response", ""))[:600]
            except Exception:
                infer_preview = infer_result.read_text(encoding="utf-8", errors="replace")[:600]

        if rc4 != 0:
            overall_ok = False
            steps_report.append({
                "name": "4. 离线推理验证",
                "status": "FAIL",
                "duration_seconds": dur4,
                "summary": f"rc={rc4}，请查看 step4_lora_infer.log",
            })
            return 1
        steps_report.append({
            "name": "4. 离线推理验证",
            "status": "PASS",
            "duration_seconds": dur4,
            "summary": f"swift infer 加载 {Path(ckpt_dir).name} 生成非空输出",
        })
        return 0
    finally:
        write_result("PASS" if overall_ok else "FAIL")


if __name__ == "__main__":
    raise SystemExit(main())
