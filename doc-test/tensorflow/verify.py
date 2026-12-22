#!/usr/bin/env python3
"""Check the ARM64 TensorFlow 2.6.5 installation, TF Adapter and GELU example."""

import json
import os
import subprocess
import time
from pathlib import Path


LOG_DIR = Path(os.environ.get("POD_LOG_DIR", "/tmp/doc-test-logs"))
WORK = Path(os.environ.get("DOC_TEST_TMP", "/tmp")) / "tensorflow-test"

TRACE_FAILURE = r"""
trap 'printf "Failed command: %s\n" "$BASH_COMMAND" >&2' ERR
"""

PREPARE = r"""
apt-get -o Acquire::Retries=3 update
apt-get -o Acquire::Retries=3 install -y --no-install-recommends \
    build-essential ca-certificates ca-certificates-java curl git pkg-config zip unzip zlib1g-dev \
    libgmp-dev libmpfr-dev libmpc-dev xz-utils flex libarchive-tools
export UV_PYTHON_INSTALL_DIR="$PWD/python"
python3 -m pip install uv
uv venv --python 3.9 --seed --default-index "$PIP_INDEX_URL" "$PWD/env"
"$PWD/env/bin/python3" --version
"""

# tensorflow-2-6-5_install.md, ARM64 prerequisites.
HDF5 = r"""
curl -fL --retry 3 -o hdf5-1.10.5.tar.gz \
    https://support.hdfgroup.org/ftp/HDF5/releases/hdf5-1.10/hdf5-1.10.5/src/hdf5-1.10.5.tar.gz
echo "6d4ce8bf902a97b050f6f491f4268634e252a63dadd6656a1a9be5b7b7726fa8  hdf5-1.10.5.tar.gz" | sha256sum -c -
tar -zxf hdf5-1.10.5.tar.gz
cd hdf5-1.10.5
./configure --prefix=/usr/local/hdf5
make -j16
make install
"""

ENV = r"""
export PATH="$PWD/env/bin:$PATH"
export CPATH=/usr/local/hdf5/include/:/usr/local/hdf5/lib/
export LD_LIBRARY_PATH=/usr/local/hdf5/lib/:$LD_LIBRARY_PATH
"""

H5PY = r"""
pip3 install "Cython<3"
pip3 install wheel
export HDF5_DIR=/usr/local/hdf5
# Use the guide's Cython limit and the NumPy range declared by TensorFlow 2.6.5.
constraints="$PWD/h5py-constraints.txt"
printf '%s\n' 'Cython<3' 'numpy~=1.19.2' > "$constraints"
if ! pip3 install h5py==3.1.0 -c "$constraints" --build-constraint "$constraints"; then
    echo "pip3 install h5py==3.1.0 failed. Trying the documented source build."
    curl -fL --retry 3 -o h5py-3.1.0.zip "$GITHUB_MIRROR/h5py/h5py/archive/refs/tags/3.1.0.zip"
    unzip h5py-3.1.0.zip
    cd h5py-3.1.0
    python3 setup.py build
    python3 setup.py install
fi
"""

# Test the GCC 10.2.1 snapshot behind the wheel's Red Hat 10.2.1-11 compiler.
# Keep the original build flags. This snapshot needs flex to generate gengtype-lex.c.
GCC = r"""
curl -fL --retry 3 -o gcc.src.rpm \
    https://repo.huaweicloud.com/centos-vault/7.9.2009/sclo/Source/rh/devtoolset-10-gcc-10.2.1-11.2.el7.src.rpm
bsdtar -xf gcc.src.rpm gcc-10.2.1-20210130.tar.xz
echo "e7226446919337644b6e29db215872a959b05fde73ffc18935e73fd162716cc0c43d8b40a0fa3b9a072ba421d4725f90bd793f51670490603f7c217fb1c92cd4  gcc-10.2.1-20210130.tar.xz" | sha512sum -c -
tar --no-same-owner -xf gcc-10.2.1-20210130.tar.xz
mkdir gcc-build
cd gcc-build
../gcc-10.2.1-20210130/configure --prefix=/usr/local/gcc-10.2.1 --enable-languages=c,c++ \
    --with-system-zlib --disable-multilib --disable-bootstrap --disable-libsanitizer
make -s -j16
make -s install
/usr/local/gcc-10.2.1/bin/g++ --version
"""

# TensorFlow v2.6.5 specifies Bazel 3.7.2 in .bazelversion.
TOOLS = r"""
mkdir -p tools
cd tools
curl -fL --retry 3 -o bazel https://releases.bazel.build/3.7.2/release/bazel-3.7.2-linux-arm64
echo "6ebd9eccbcb8f63c92a324c0c86cec11963aa9dcb914dd4718f592fdfeda9823  bazel" | sha256sum -c -
chmod +x bazel
./bazel --version
# Bazel 3.7.2 checks these --distdir archives against the hashes pinned by TensorFlow and gRPC.
curl -fL --retry 3 -O "$GITHUB_MIRROR/tensorflow/runtime/archive/b570a1921c9e55ac53c8972bd2bfd37cd0eb510d.tar.gz"
curl -fL --retry 3 -O "$GITHUB_MIRROR/bazelbuild/rules_go/releases/download/0.18.5/rules_go-0.18.5.tar.gz"
"""

SOURCE = r"""
git clone --depth 1 --branch v2.6.5 "$GITHUB_MIRROR/tensorflow/tensorflow.git" tf-src
cd tf-src
git rev-parse HEAD | tee "$POD_LOG_DIR/sources.log"
"""

# Only the nsync edits explicitly required by tensorflow-2-6-5_install.md, steps 1-5.
NSYNC = r"""
archive="$PWD/nsync-1.22.0.tar.gz"
original=caf32e6b3d478b78cff6c2ba009c3400f8251f646804bcb65465666a9cea93c4
upstream=https://github.com/google/nsync/archive/1.22.0.tar.gz
curl -fL --retry 3 -o "$archive" https://storage.googleapis.com/mirror.tensorflow.org/github.com/google/nsync/archive/1.22.0.tar.gz
echo "$original  $archive" | sha256sum -c -
tar -xzf "$archive"
header=nsync-1.22.0/platform/c++11/atomic.h
sed -i '
    /^NSYNC_CPP_START_$/a #define ATM_CB_() __sync_synchronize()
    /^static INLINE int atm_cas_.*_u32_ /,/^}/ {
        s/return (std::/int result = (std::/
        /^}/i\    ATM_CB_();\n    return result;
    }
' "$header"
test "$(grep -c 'ATM_CB_();' "$header")" = 4
tar -czf "$archive" nsync-1.22.0
digest=$(sha256sum "$archive" | cut -d' ' -f1)
cd tf-src
sed -i -e "s|$original|$digest|" \
    -e "s|\"$upstream\"|\"file://$archive\",\n            \"$upstream\"|" tensorflow/workspace2.bzl
grep -F "$digest" tensorflow/workspace2.bzl
grep -F "file://$archive" tensorflow/workspace2.bzl
"""

BUILD = r"""
export HOME="$PWD"
export PATH="/usr/local/gcc-10.2.1/bin:$PWD/tools:$PATH"
export LD_LIBRARY_PATH="/usr/local/gcc-10.2.1/lib64:$LD_LIBRARY_PATH"
export CC=/usr/local/gcc-10.2.1/bin/gcc CXX=/usr/local/gcc-10.2.1/bin/g++
export PYTHON_BIN_PATH="$PWD/env/bin/python3"
export PYTHON_LIB_PATH="$(python3 -c 'import sysconfig; print(sysconfig.get_path("purelib"))')"
# Bazel imports keras_preprocessing when generating the Keras Python API.
"$PYTHON_BIN_PATH" -m pip install keras-preprocessing==1.1.2
export TF_NEED_CUDA=0 TF_NEED_ROCM=0
dist="$PWD/dist"
cd tf-src
./configure </dev/null
# Use the container's CA certificates for downloads by Bazel's embedded JVM.
bazel --output_user_root="$HOME/bazel" \
    --host_jvm_args=-Djavax.net.ssl.trustStore=/etc/ssl/certs/java/cacerts \
    --host_jvm_args=-Djavax.net.ssl.trustStorePassword=changeit \
    build --config=opt --jobs=16 --distdir="$HOME/tools" --verbose_failures \
    --action_env=LD_LIBRARY_PATH --cxxopt=-D_GLIBCXX_USE_CXX11_ABI=0 \
    //tensorflow/tools/pip_package:build_pip_package
bazel-bin/tensorflow/tools/pip_package/build_pip_package "$dist"
"""

INSTALL = r"""
cd dist
pip3 install tensorflow-2.6.5-*.whl
python3 -c "import tensorflow as tf; print(tf.reduce_sum(tf.random.normal([1000, 1000])))"
"""

ADAPTER = r"""
wheel=npu_device-2.6.5-py3-none-manylinux2014_aarch64.whl
curl -fL --retry 3 -o "$wheel" "https://gitcode.com/cann/tensorflow/releases/download/$TF_ADAPTER_RELEASE/$wheel"
pip3 install "$wheel" -t "$TFPLUGIN_INSTALL_PATH"
"""

# Use the documented single-device environment and supply the GELU example's float input.
VERIFY = r"""
source /usr/local/Ascend/cann/set_env.sh
""" + ENV + r"""
export PYTHONPATH="$TFPLUGIN_INSTALL_PATH:$PYTHONPATH"
export JOB_ID=10087 ASCEND_DEVICE_ID=0
cat > gelu.py <<'PY'
import npu_device as npu
import tensorflow as tf

x = tf.constant([-1., 0., 1.], dtype=tf.float32)
output = npu.ops.gelu(x)
print("GELU output", output)
if output.dtype != x.dtype:
    raise TypeError(f"Expected {x.dtype}, got {output.dtype}")
PY
python3 gelu.py
"""

RELEASE = "tfa_v0.0.49_9.1.0"
STEPS = (
    ("准备 Python 3.9 环境", "prepare.log", PREPARE, 600),
    ("编译安装 HDF5 1.10.5", "hdf5.log", HDF5, 900),
    ("安装 h5py 3.1.0", "h5py.log", ENV + H5PY, 900),
    ("编译安装 GNU GCC 10.2.1", "gcc.log", GCC, 3600),
    ("准备 Bazel 3.7.2 和构建依赖", "tools.log", TOOLS, 600),
    ("获取 TensorFlow v2.6.5 源码", "source.log", SOURCE, 900),
    ("按安装文档处理 nsync 1.22.0", "nsync.log", NSYNC, 300),
    ("编译 TensorFlow ARM64 wheel", "build.log", ENV + BUILD, 14400),
    ("安装 TensorFlow 并验证张量计算", "install.log", ENV + INSTALL, 900),
    ("安装 TF Adapter", "adapter.log", ENV + ADAPTER, 600),
    ("直接运行 GELU 示例", "gelu.log", VERIFY, 300),
)


def main():
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    WORK.mkdir(parents=True, exist_ok=True)
    device = os.environ.get("ASCEND_RT_VISIBLE_DEVICES", "")
    result = {
        "project": "tensorflow", "doc_url": os.environ.get("DOC_URL", ""),
        "overall_status": "FAIL", "steps": [], "infer_preview": "",
        "meta": {
            "visible_devices": device, "tf_adapter_release": RELEASE,
            "scope": "ARM64 源码安装、TF Adapter 和 GELU 示例，不覆盖单卡训练或算子执行设备确认",
        },
    }
    try:
        if not device.isdigit() or os.environ.get("ALLOCATED_NPU_COUNT") != "1":
            raise SystemExit(f"Expected one assigned NPU, got {device!r}")
        env = dict(os.environ, GITHUB_MIRROR="https://gh-proxy.test.osinfra.cn/https://github.com",
                   TFPLUGIN_INSTALL_PATH=str(WORK / "tfplugin"),
                   POD_LOG_DIR=str(LOG_DIR), TF_ADAPTER_RELEASE=RELEASE)
        for name, filename, script, timeout in STEPS:
            print(f"Running {name} ({filename})", flush=True)
            started = time.monotonic()
            with (LOG_DIR / filename).open("w", encoding="utf-8") as log:
                with subprocess.Popen(
                    ["timeout", "--kill-after=30s", str(timeout), "bash", "-eo", "pipefail",
                     "-c", TRACE_FAILURE + script],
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
        result["infer_preview"] = (LOG_DIR / "gelu.log").read_text(encoding="utf-8")[-500:]
        result["overall_status"] = "PASS"
        return 0
    finally:
        (LOG_DIR / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
