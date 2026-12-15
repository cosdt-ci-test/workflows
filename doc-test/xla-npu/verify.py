#!/usr/bin/env python3
"""Build the XLA-NPU PJRT plugin and verify JAX operators on one Ascend NPU."""

import json
import os
import subprocess
import time
from pathlib import Path


WORK = Path("/tmp/xla-npu-test/xla-npu")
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
"""

BUILD = r"""
apt-get -o Acquire::Retries=3 update
apt-get -o Acquire::Retries=3 install -y --no-install-recommends wget curl git tar xz-utils build-essential cmake
python3 --version
# Keep Bazel's build tree on the Pod disk and share only dependency downloads.
printf '\nstartup --output_user_root=/tmp/xla-bazel\ncommon --repository_cache=/root/.cache/bazel/repository\n' >> "$HOME/.bazelrc"
# Bazel 7 matches URLs without the scheme. Keep upstream archive checksums.
# Its embedded JVM ships an old CA set, so cluster TLS interception fails PKIX.
truststore=/tmp/bazel-cacerts.p12
rm -f "$truststore"
if [ -f /etc/ssl/certs/ca-certificates.crt ] && command -v openssl >/dev/null 2>&1; then
  openssl pkcs12 -export -nokeys -in /etc/ssl/certs/ca-certificates.crt \
    -out "$truststore" -passout pass:changeit >/dev/null 2>&1 || rm -f "$truststore"
fi
if [ -s "$truststore" ]; then
  printf 'startup --host_jvm_args=-Djavax.net.ssl.trustStore=%s\n' "$truststore" >> "$HOME/.bazelrc"
  printf 'startup --host_jvm_args=-Djavax.net.ssl.trustStorePassword=changeit\n' >> "$HOME/.bazelrc"
  printf 'startup --host_jvm_args=-Djavax.net.ssl.trustStoreType=PKCS12\n' >> "$HOME/.bazelrc"
  echo "Bazel JVM truststore: $truststore"
fi
cat > /tmp/xla-downloader.cfg <<'EOF'
rewrite (github\.com/.*) https://gh-proxy.test.osinfra.cn/https://$1
EOF
echo 'common --experimental_downloader_config=/tmp/xla-downloader.cfg' >> "$HOME/.bazelrc"
cd build
chmod +x build.sh
export PARALLEL_JOBS=16
./build.sh install
ls -lh xla_npu_env code/xla/bazel-bin/xla/xla_npu/pjrt/c/pjrt_c_api_npu_plugin.so
"""

JAX = r"""
source build/xla_npu_env
npu-smi info
export PJRT_NAMES_AND_LIBRARY_PATHS="npu:$PWD/build/code/xla/bazel-bin/xla/xla_npu/pjrt/c/pjrt_c_api_npu_plugin.so"
export JAX_PLATFORMS=npu
python3 - <<'PY'
import jax
import jax.numpy as jnp
import jax.lib.xla_client
import numpy as np

print("JAX version:", jax.__version__)
print("JAX Default Backend:", jax.default_backend())
print("Available Devices:", jax.devices())
if jax.default_backend() != "npu" or len(jax.devices()) != 1:
    raise RuntimeError("Expected the NPU PJRT backend")
x = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
y = jax.jit(lambda x: jnp.tanh(x))(x)
print("Result:", y.block_until_ready())
print("Result devices:", y.devices())
if len(y.devices()) != 1 or y.device.platform != "npu":
    raise RuntimeError("Expected the JIT result on one NPU")
np.testing.assert_allclose(np.asarray(y), np.tanh(x), rtol=1e-4, atol=1e-4)
PY
"""

OPS = r"""
source build/xla_npu_env
cd examples/ops
python main.py
"""


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    count = int(os.environ["ALLOCATED_NPU_COUNT"])
    result = {
        "project": "xla-npu", "doc_url": os.environ["DOC_URL"],
        "overall_status": "FAIL", "steps": [], "meta": {}, "infer_preview": "",
    }
    stages = [
        ("构建 XLA-NPU PJRT 插件", "build.log", BUILD, 14400),
        ("JAX NPU 后端与 JIT tanh 数值校验", "jax.log", JAX, 600),
        ("官方算子样例 CPU/NPU 对比", "ops.log", OPS, 1200),
    ]
    try:
        if count != 1:
            raise RuntimeError(f"Expected one NPU, got {count}")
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
            if not rc and filename == "ops.log":
                # The upstream runner prints its verdict without setting an exit code.
                output = path.read_text(encoding="utf-8")
                if "TEST PASSED" not in output or "TEST FAILED" in output:
                    rc, summary = 1, "未通过官方 CPU/NPU 结果对比，见 ops.log"
                result["infer_preview"] = output[-500:]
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
