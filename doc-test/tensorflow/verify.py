#!/usr/bin/env python3
"""Install TF Adapter 2.x and verify GELU on one Ascend NPU."""

import json
import os
import subprocess
import time
from pathlib import Path


LOG_DIR = Path(os.environ.get("POD_LOG_DIR", "/tmp/doc-test-logs"))
WORK = Path("/tmp/tensorflow-test")

INSTALL = r"""
set -eo pipefail
export UV_PYTHON_INSTALL_DIR="$DOC_TEST_TMP/python"
export PIP_INDEX_URL=https://mirrors.huaweicloud.com/repository/pypi/simple
export PIP_DEFAULT_TIMEOUT=90 PIP_RETRIES=5
apt-get -o Acquire::Retries=3 update
apt-get -o Acquire::Retries=3 install -y --no-install-recommends \
    libgomp1 build-essential pkg-config libhdf5-dev
python3 -m pip install uv
uv venv --python 3.9 --seed --default-index "$PIP_INDEX_URL" "$PWD/env"
export PATH="$PWD/env/bin:$PATH"
python3 --version
python3 -m pip cache dir
packages=https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/MindX/OpenSource/python/packages
python3 -m pip install 'Cython<3' 'setuptools==69.5.1' 'wheel==0.43.0' pkgconfig \
    'protobuf==3.19.6' 'numpy==1.19.5'
# Build h5py against Ubuntu's serial HDF5 and the same NumPy used by TensorFlow.
HDF5_DIR=/usr/lib/aarch64-linux-gnu/hdf5/serial \
    python3 -m pip install --no-build-isolation h5py==3.1.0
python3 -m pip install "$packages/tensorflow-2.6.5-cp39-cp39-manylinux2014_aarch64.whl#sha256=57a74254bee674b109cba949002920d7896480e83707e8ce4cb9d5a38a365c18"
# CANN 9.1.0 instg_0054: the isolated CPython 3.9 environment needs its own
# GE/TBE dependencies. TensorFlow already supplies requests and absl-py.
python3 -m pip install attrs==23.2.0 decorator==5.1.1 sympy==1.10.1 cffi==1.15.1 \
    PyYAML==6.0.1 pathlib2==2.3.7.post1 psutil==6.1.1 scipy==1.7.3
python3 -c 'import tensorflow as tf; print(tf.reduce_sum(tf.random.normal([1000, 1000])))'
release=https://gitcode.com/cann/tensorflow/releases/download/tfa_v0.0.49_9.1.0
pip3 install "$release/npu_device-2.6.5-py3-none-manylinux2014_aarch64.whl" -t "$TFPLUGIN_INSTALL_PATH"
"""

VERIFY = r"""
set -e
if [ -f /usr/local/Ascend/cann/set_env.sh ]; then
    source /usr/local/Ascend/cann/set_env.sh
else
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi
export PYTHONPATH="$TFPLUGIN_INSTALL_PATH:${PYTHONPATH:-}"
export JOB_ID=10087 ASCEND_DEVICE_ID=0
npu-smi info
cat > gelu.py <<'PY'
import json
import os
import sys
from importlib.util import find_spec
from pathlib import Path

# Record both launch paths before the adapter imports any dependencies.
direct = sys.argv[1:] == ["--env-only"]
mode = "direct" if direct else "msprof"
snapshot = {
    "sys.version": sys.version,
    "sys.executable": sys.executable,
    "realpath": os.path.realpath(sys.executable),
    "sys.prefix": sys.prefix,
    "sys.base_prefix": sys.base_prefix,
    "sys.path": sys.path,
    "PYTHONHOME": os.getenv("PYTHONHOME"),
    "PYTHONPATH": os.getenv("PYTHONPATH"),
    "VIRTUAL_ENV": os.getenv("VIRTUAL_ENV"),
}
for name in ("absl", "tensorflow", "npu_device"):
    spec = find_spec(name)
    snapshot[name + ".origin"] = spec.origin if spec else None

print(f"[python/{mode}] {json.dumps(snapshot)}", flush=True)
log_dir = Path(os.getenv("POD_LOG_DIR", "/tmp/doc-test-logs"))
try:
    (log_dir / f"python-{mode}.json").write_text(json.dumps(snapshot, indent=2), encoding="utf-8")
    if not direct:
        baseline = json.loads((log_dir / "python-direct.json").read_text(encoding="utf-8"))
        changed = [key for key in snapshot if snapshot[key] != baseline.get(key)]
        print("[python/diff] changed fields:", changed, flush=True)
except (OSError, ValueError) as exc:
    print(f"[python/{mode}] Cannot save or compare diagnostics: {exc}", flush=True)

if direct:
    import absl.logging
    print("[python/direct] absl.logging:", absl.logging.__file__, flush=True)
    sys.exit(0)

import npu_device as npu
npu.open().as_default()
import tensorflow as tf
import numpy as np

print("TensorFlow", tf.__version__, "Adapter", npu.__file__)
if tf.__version__ != "2.6.5":
    raise RuntimeError("Expected TensorFlow 2.6.5")

@tf.function
def gelu(x):
    return npu.ops.gelu(x)

output = gelu(tf.constant([-1., 0., 1.], dtype=tf.float32))
print("GELU device", output.device, "output", output.numpy())
np.testing.assert_allclose(output.numpy(), [-0.158655, 0., 0.841345], atol=0.005)
print("GELU numerical check passed")
Path(os.environ["GELU_CHECK"]).touch()
PY

# Keep msprof on the image Python and run TensorFlow in its Python 3.9 env.
profile=$(mktemp -d "$PWD/profile.XXXXXX")
export GELU_CHECK="$profile/numerical.pass"
"$PWD/env/bin/python3" "$PWD/gelu.py" --env-only || echo "Direct Python probe failed ($?), continuing with msprof"
msprof --output="$profile" --task-time=l1 --application="$PWD/env/bin/python3 $PWD/gelu.py"
test -f "$GELU_CHECK" || { echo "GELU numerical check did not complete"; exit 1; }
python3 - "$profile" <<'PY'
import csv
import os
import shutil
import sys
from pathlib import Path

# A returned host tensor does not identify the accelerator that ran the op.
evidence = None
for report in Path(sys.argv[1]).rglob("op_summary_*.csv"):
    shutil.copy2(report, os.environ["POD_LOG_DIR"])
    with report.open(encoding="utf-8-sig", newline="") as stream:
        for record in csv.DictReader(stream):
            row = {key.strip().lower(): value.strip() for key, value in record.items()}
            op = row["op type"].lower()
            task = row["task type"].lower().replace("_", "").replace(" ", "")
            if op not in {"gelu", "geluv2", "fastgelu"} or task not in {"aicore", "aivectorcore", "aivector", "aiv"}:
                continue
            duration = row["task duration(us)"]
            if duration not in {"", "N/A"} and float(duration) > 0:
                evidence = f"{op} on {task}, duration={duration} us, report={report.name}"
if not evidence:
    raise RuntimeError("No timed GELU AI Core or AI Vector Core task found in msprof reports")
print("NPU execution confirmed:", evidence)
PY
"""


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    device = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    result = {
        "project": "tensorflow", "doc_url": os.environ.get("DOC_URL", ""),
        "overall_status": "FAIL", "steps": [], "infer_preview": "",
        "meta": {"visible_devices": device, "tf_adapter_release": "tfa_v0.0.49_9.1.0"},
    }
    try:
        if not device.isdigit() or os.environ.get("ALLOCATED_NPU_COUNT") != "1":
            raise SystemExit(f"Expected one assigned NPU, got {device!r}")
        env = dict(os.environ, TFPLUGIN_INSTALL_PATH=str(WORK / "tfplugin"),
                   POD_LOG_DIR=str(LOG_DIR))
        for name, filename, script, timeout in (
            ("安装 TensorFlow 2.6.5 和 TF Adapter", "install.log", INSTALL, 3600),
            ("单卡 NPU GELU 数值验证", "gelu.log", VERIFY, 600),
        ):
            started = time.monotonic()
            with (LOG_DIR / filename).open("w", encoding="utf-8") as log:
                with subprocess.Popen(
                    ["timeout", "--kill-after=30s", str(timeout), "bash", "-c", script],
                    cwd=WORK, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, encoding="utf-8", errors="replace",
                ) as process:
                    for line in process.stdout:
                        print(line, end="", flush=True)
                        log.write(line)
                    rc = process.wait()
            result["steps"].append({
                "name": name, "status": "PASS" if rc == 0 else "FAIL",
                "duration_seconds": round(time.monotonic() - started),
                "summary": filename if rc == 0 else f"退出码 {rc}，见 {filename}",
            })
            if rc:
                return rc
        result["meta"]["verified_npu_count"] = 1
        result["infer_preview"] = (LOG_DIR / "gelu.log").read_text(encoding="utf-8")[-500:]
        result["overall_status"] = "PASS"
        return 0
    finally:
        (LOG_DIR / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
