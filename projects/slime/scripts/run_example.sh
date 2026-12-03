#!/usr/bin/env bash
set -euo pipefail

run_qwen25_05b_fully_async() {
  local example_path=$1

  cd "$SLIME_ROOT"
  cmp "$TARGET_ROOT/$example_path" "$example_path"

  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
  export SLIME_ACCELERATOR=npu

  export NUM_GPUS=4 ACTOR_GPUS=1 ROLLOUT_GPUS=3
  export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
  export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0

  local log_path="$CI_OUTPUT_DIR/upstream-example.log"
  # Run the upstream entry point with its own Bash options and Ray submission.
  bash "$example_path" 2>&1 | tee "$log_path"

  ray status | tee "$CI_OUTPUT_DIR/ray-status.log"
  grep -Eq '/4(\.0+)? NPU([[:space:]]|$)' "$CI_OUTPUT_DIR/ray-status.log" || {
    echo "Ray did not report four NPU resources" >&2
    exit 1
  }

  python - "$log_path" <<'PY'
import math
import re
import sys
from pathlib import Path

log = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
if not re.search(r"fully-async rollout \d+: done in .*?\bkept=[1-9]\d*\b", log):
    raise SystemExit("No completed fully-async rollout with retained samples")
grad_norms = re.findall(r"['\"]train/grad_norm['\"]\s*:\s*([\d.eE+-]+)(?=[,}\s])", log)
if not any(math.isfinite(value) and value > 0 for value in map(float, grad_norms)):
    raise SystemExit("No training step with a finite positive gradient norm")
print("Verified an upstream fully-async rollout and a training step")
PY
}

case "${PROFILE:-}" in
  qwen25_05b_fully_async) run_qwen25_05b_fully_async "$@" ;;
  *) echo "Unknown Slime example profile: ${PROFILE:-}" >&2; exit 1 ;;
esac
