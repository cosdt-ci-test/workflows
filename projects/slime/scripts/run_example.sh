#!/usr/bin/env bash
set -euo pipefail

run_qwen35_9b_fully_async() {
  local example_path=$1

  cd "$SLIME_ROOT"
  cmp "$TARGET_ROOT/$example_path" "$example_path"

  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
  export SLIME_ACCELERATOR=npu

  export NUM_GPUS=4 ACTOR_GPUS=2 ROLLOUT_GPUS=2
  export RAY_OVERRIDE_RESOURCES='{"GPU":0,"NPU":4}'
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
grad_norms = [
    float(value)
    for value in re.findall(r"\bstep \d+:[^\n]*?['\"]train/grad_norm['\"]\s*:\s*([^,}\s]+)", log)
]
if not grad_norms:
    raise SystemExit("No training step with a logged gradient norm")
if not all(math.isfinite(value) for value in grad_norms):
    raise SystemExit("A training step reported a non-finite gradient norm")
zero_grad_steps = sum(value == 0.0 for value in grad_norms)
print(f"Verified a completed fully-async rollout and {len(grad_norms)} training steps "
      f"({zero_grad_steps} with zero gradient norm)")
PY
}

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
  export RAY_OVERRIDE_RESOURCES='{"GPU":0,"NPU":4}'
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
grad_norms = [
    float(value)
    for value in re.findall(r"\bstep \d+:[^\n]*?['\"]train/grad_norm['\"]\s*:\s*([^,}\s]+)", log)
]
if not grad_norms:
    raise SystemExit("No training step with a logged gradient norm")
if not all(math.isfinite(value) for value in grad_norms):
    raise SystemExit("A training step reported a non-finite gradient norm")
zero_grad_steps = sum(value == 0.0 for value in grad_norms)
print(f"Verified a completed fully-async rollout and {len(grad_norms)} training steps "
      f"({zero_grad_steps} with zero gradient norm)")
PY
}

case "${PROFILE:-}" in
  qwen25_05b_fully_async) run_qwen25_05b_fully_async "$@" ;;
  qwen35_9b_fully_async) run_qwen35_9b_fully_async "$@" ;;
  *) echo "Unknown Slime example profile: ${PROFILE:-}" >&2; exit 1 ;;
esac
