#!/usr/bin/env python3
"""Run the documented Qwen3-8B single-card xLLM example."""

import json
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path


LOG_DIR = Path(os.environ.get("POD_LOG_DIR", "/tmp/doc-test-logs"))
MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen3-8B")
API_MODEL = "Qwen3-8B"
BASE_URL = "http://127.0.0.1:8010"


def run_step(result, name, log_name, command, timeout):
    started = time.monotonic()
    with (LOG_DIR / log_name).open("w", encoding="utf-8") as log:
        with subprocess.Popen(
            ["timeout", "--kill-after=30s", str(timeout), *command],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
            encoding="utf-8", errors="replace",
        ) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
            rc = process.wait()
    result["steps"].append({
        "name": name, "status": "PASS" if rc == 0 else "FAIL",
        "duration_seconds": round(time.monotonic() - started),
        "summary": f"见 {log_name}" if rc == 0 else f"退出码 {rc}，见 {log_name}",
    })
    return rc


def prepare_model():
    from cluster_cache import lookup

    cached = lookup(MODEL_ID)
    if cached:
        (LOG_DIR / "model_path.txt").write_text(str(cached) + "\n", encoding="utf-8")
        return
    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        with tempfile.TemporaryDirectory(prefix="xllm-hub-") as packages:
            subprocess.run([
                sys.executable, "-m", "pip", "install", "--target", packages,
                "--index-url", "https://mirrors.huaweicloud.com/repository/pypi/simple",
                "huggingface_hub",
            ], check=True)
            sys.path.insert(0, packages)
            from huggingface_hub import snapshot_download

            download_model(snapshot_download)
    else:
        download_model(snapshot_download)


def download_model(snapshot_download):
    snapshot = snapshot_download(
        MODEL_ID, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.jinja"],
    )
    (LOG_DIR / "model_path.txt").write_text(snapshot + "\n", encoding="utf-8")
    print(f"Model snapshot: {snapshot}")


def check_inference(model_path):
    command = [
        "xllm", "serve", f"--model={model_path}", f"--model_id={API_MODEL}",
        "--port=8010", "--nnodes=1", "--master_node_addr=127.0.0.1:9748",
        "--block_size=128", "--communication_backend=hccl", "--max_memory_utilization=0.86",
        "--enable_prefix_cache=false", "--enable_chunked_prefill=true",
        "--enable_schedule_overlap=true", "--enable_shm=true", "--enable_graph=true",
    ]
    print(f"Starting xLLM: {command}", flush=True)
    with (LOG_DIR / "server.log").open("wb") as server_log:
        server = subprocess.Popen(command, cwd=LOG_DIR, stdout=server_log, stderr=subprocess.STDOUT,
                                  start_new_session=True)
        try:
            for _ in range(120):
                if server.poll() is not None:
                    raise SystemExit(f"xLLM exited with code {server.returncode}. See server.log and log/.")
                health = subprocess.run([
                    "curl", "-fsS", "--max-time", "3", f"{BASE_URL}/health",
                ], capture_output=True, text=True)
                if health.returncode == 0:
                    break
                time.sleep(5)
            else:
                raise SystemExit("xLLM health endpoint did not become ready. See server.log and log/.")

            models = subprocess.check_output([
                "curl", "-fsS", "--max-time", "15", f"{BASE_URL}/v1/models",
            ], text=True)
            (LOG_DIR / "models.json").write_text(models, encoding="utf-8")
            if API_MODEL not in {model["id"] for model in json.loads(models)["data"]}:
                raise SystemExit(f"Model endpoint did not list {API_MODEL}.")
            response = subprocess.check_output([
                "curl", "-fsS", "--max-time", "180", f"{BASE_URL}/v1/chat/completions",
                "-H", "Content-Type: application/json", "-d", json.dumps({
                    "model": API_MODEL, "messages": [{"role": "user", "content": "Hello!"}],
                    "max_tokens": 64, "stream": False,
                }),
            ], text=True)
            (LOG_DIR / "chat_completion.json").write_text(response, encoding="utf-8")
            payload = json.loads(response)
            message = payload["choices"][0]["message"]
            generated = message.get("content") or message.get("reasoning_content") or ""
            if not generated.strip():
                raise SystemExit("The chat completion contained no generated text.")
            print(generated, flush=True)
        finally:
            try:
                os.killpg(server.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait()


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["prepare-model"]:
        prepare_model()
        return 0
    if sys.argv[1:2] == ["infer"]:
        check_inference(sys.argv[2])
        return 0

    devices = os.environ.get("ASCEND_VISIBLE_DEVICES", "")
    result = {
        "project": "xllm", "doc_url": os.environ.get("DOC_URL", ""),
        "overall_status": "FAIL", "steps": [], "infer_preview": "",
        "meta": {"model_id": MODEL_ID, "visible_devices": devices},
    }
    script = [sys.executable, "-u", __file__]
    try:
        rc = run_step(result, "检查 NPU 与 Release 镜像", "environment.log",
                      ["bash", "-ec", "npu-smi info && xllm serve --help"], 120)
        if rc:
            return rc
        rc = run_step(result, "准备 Qwen3-8B 权重", "model_prepare.log", [*script, "prepare-model"], 7200)
        if rc:
            return rc
        model_path = (LOG_DIR / "model_path.txt").read_text(encoding="utf-8").strip()
        rc = run_step(result, "单卡启动服务并验证推理", "inference.log", [*script, "infer", model_path], 1200)
        if rc:
            return rc
        result["infer_preview"] = (LOG_DIR / "inference.log").read_text(encoding="utf-8")[-1000:]
        result["overall_status"] = "PASS"
        return 0
    finally:
        (LOG_DIR / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
