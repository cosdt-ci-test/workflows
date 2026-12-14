#!/usr/bin/env bash
set -eo pipefail
mkdir -p "$POD_LOG_DIR"
df -h /root/.cache
python3 -m pip cache dir || true
export PATH="/usr/local/sbin:$PATH"
export NO_PROXY="localhost,127.0.0.1,${NO_PROXY:-}"
export no_proxy="$NO_PROXY"
npu-smi info | tee "$POD_LOG_DIR/npu-smi.log"
# A3 boards can expose multiple dies. Pin single-device examples by logical ID.
echo "Runner devices: $REQUESTED_NPU_COUNT, example devices: $ALLOCATED_NPU_COUNT"
if (( ALLOCATED_NPU_COUNT == 1 && REQUESTED_NPU_COUNT > 1 )); then
  export ASCEND_RT_VISIBLE_DEVICES=0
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
