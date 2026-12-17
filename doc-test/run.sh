#!/usr/bin/env bash
set -eo pipefail
mkdir -p "$POD_LOG_DIR"
# Expose cluster_cache without making project directories like tensorflow importable.
export PYTHONPATH="$GITHUB_WORKSPACE/doc-test/common${PYTHONPATH:+:$PYTHONPATH}"
DOC_TEST_TMP=$(mktemp -d /tmp/doc-test.XXXXXXXX)
export DOC_TEST_TMP
trap 'rm -rf -- "$DOC_TEST_TMP"' EXIT
export XDG_CACHE_HOME="$DOC_TEST_TMP"
export HF_HOME="$DOC_TEST_TMP/huggingface"
export HF_HUB_CACHE="$HF_HOME/hub" HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HF_DATASETS_CACHE="$HF_HOME/datasets" HF_METRICS_CACHE="$HF_HOME/metrics"
export TRANSFORMERS_CACHE="$HF_HOME/hub" MODELSCOPE_CACHE="$DOC_TEST_TMP/modelscope"
export TORCH_HOME="$DOC_TEST_TMP/torch" UV_CACHE_DIR="$DOC_TEST_TMP/uv"
if [[ "$PROJECT" == ktransformers || "$PROJECT" == slime ]]; then
  export SGLANG_CACHE_DIR="$DOC_TEST_TMP/sglang"
  export TRITON_CACHE_DIR="$DOC_TEST_TMP/triton"
fi
# Keep the runner's local pip cache, but never redirect pip to the public NFS.
if [[ "${PIP_CACHE_DIR:-}" != /tmp/* ]]; then
  export PIP_CACHE_DIR="$DOC_TEST_TMP/pip"
fi
export PATH="/usr/local/sbin:$PATH"
export NO_PROXY="localhost,127.0.0.1,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"
npu-smi info | tee "$POD_LOG_DIR/npu-smi.log"
# Restrict smaller examples to logical devices within the ARC allocation.
echo "Runner devices: $REQUESTED_NPU_COUNT, example devices: $ALLOCATED_NPU_COUNT"
if (( ALLOCATED_NPU_COUNT < REQUESTED_NPU_COUNT )); then
  ASCEND_RT_VISIBLE_DEVICES="$(seq -s, 0 "$((ALLOCATED_NPU_COUNT - 1))")"
  export ASCEND_RT_VISIBLE_DEVICES
  echo "ASCEND_RT_VISIBLE_DEVICES=$ASCEND_RT_VISIBLE_DEVICES"
fi
if [[ "$PROJECT" == slime ]]; then
  echo "Slime container memory limit (bytes):"
  cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes || true
fi

checkout_source() {
  local dest="$1" ref="$2" url="$3"
  mkdir -p "$(dirname "$dest")"
  git clone --depth 1 --branch "$ref" "$url" "$dest"
  git -C "$dest" rev-parse HEAD | tee "$POD_LOG_DIR/sources.log"
}

case "$PROJECT" in
  twinkle)
    checkout_source /tmp/twinkle-test/twinkle main https://github.com/modelscope/twinkle.git
    ;;
  tilelang-ascend)
    checkout_source /tmp/tilelang-source TileLang-ascend-v0.1.2.000-release https://github.com/tile-ai/tilelang-ascend.git
    mkdir -p /tmp/doc-test-inputs/examples/gemm
    cp /tmp/tilelang-source/examples/gemm/example_gemm.py /tmp/doc-test-inputs/examples/gemm/
    cp "$POD_LOG_DIR/sources.log" /tmp/doc-test-inputs/tilelang-commit.txt
    ;;
  xla-npu)
    checkout_source /tmp/xla-npu-test/xla-npu master https://gitcode.com/cann/xla-npu.git
    ;;
  areal)
    checkout_source /workspace/AReaL ascend-v1.0.5 https://github.com/areal-project/AReaL.git
    export AREAL_SOURCE_COMMIT="$(cat "$POD_LOG_DIR/sources.log")"
    ;;
  slime)
    if [[ "$INSTALL_MODE" == pip ]]; then
      git ls-remote https://gitcode.com/Ascend/slime-ascend.git refs/heads/main | cut -f1 > "$POD_LOG_DIR/sources.log"
    else
      git -C /workspace/slime-ascend rev-parse HEAD > "$POD_LOG_DIR/sources.log"
    fi
    export SLIME_ASCEND_COMMIT="$(cat "$POD_LOG_DIR/sources.log")"
    [[ "$SLIME_ASCEND_COMMIT" =~ ^[0-9a-f]{40}$ ]]
    ;;
esac

python3 -u "$GITHUB_WORKSPACE/doc-test/$PROJECT/verify.py" 2>&1 | tee "$POD_LOG_DIR/verify.log"
python3 - <<'PY'
import json, os
from pathlib import Path

result = json.loads((Path(os.environ["POD_LOG_DIR"]) / "result.json").read_text())
if result["overall_status"] != "PASS":
    raise SystemExit("Verification did not pass")
PY
