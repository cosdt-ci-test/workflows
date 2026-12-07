#!/usr/bin/env bash
set -euo pipefail

run_qwen25_05b_fully_async() (
  local example_path=$1
  export RAY_AUTH_MODE=token
  command ray get-auth-token --generate >/dev/null

  cd "${SLIME_ROOT}"
  cmp "${TARGET_ROOT}/${example_path}" "${example_path}"

  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
  export SLIME_ACCELERATOR=npu

  export NUM_GPUS=4 ACTOR_GPUS=1 ROLLOUT_GPUS=3
  export RAY_OVERRIDE_RESOURCES='{"GPU":0,"NPU":4}'
  export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
  export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0

  local log_path="${CI_OUTPUT_DIR}/upstream-example.log"
  local status=0
  timeout --verbose --kill-after=30s 30m bash "$example_path" 2>&1 | tee "$log_path" || status=$?
  if (( status == 124 )); then
    echo 'Slime example exceeded its 30 minute execution budget' >&2
  fi
  (( status == 0 )) || return "$status"

  ray status | tee "${CI_OUTPUT_DIR}/ray-status.log"
  grep -Eq '/4(\.0+)? NPU([[:space:]]|$)' "${CI_OUTPUT_DIR}/ray-status.log" || {
    echo "Ray did not report four NPU resources" >&2
    exit 1
  }

  python - "${log_path}" <<'PY'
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
)

run_qwen35_9b_fully_async() (
  local example_path=$1
  export RAY_AUTH_MODE=token
  command ray get-auth-token --generate >/dev/null

  cd "${SLIME_ROOT}"
  cmp "${TARGET_ROOT}/${example_path}" "${example_path}"

  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
  export SLIME_ACCELERATOR=npu
  # A2/A3 GDN kernels require a BF16 recurrent state.
  export SGLANG_MAMBA_SSM_DTYPE=bfloat16

  export NUM_GPUS=4 ACTOR_GPUS=2 ROLLOUT_GPUS=2
  export RAY_OVERRIDE_RESOURCES='{"GPU":0,"NPU":4}'
  export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
  export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0

  local log_path="${CI_OUTPUT_DIR}/upstream-example.log"
  local status=0
  timeout --verbose --kill-after=30s 30m bash "$example_path" 2>&1 | tee "$log_path" || status=$?
  if (( status == 124 )); then
    echo 'Slime example exceeded its 30 minute execution budget' >&2
  fi
  (( status == 0 )) || return "$status"

  ray status | tee "${CI_OUTPUT_DIR}/ray-status.log"
  grep -Eq '/4(\.0+)? NPU([[:space:]]|$)' "${CI_OUTPUT_DIR}/ray-status.log" || {
    echo "Ray did not report four NPU resources" >&2
    exit 1
  }

  python - "${log_path}" <<'PY'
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
)

run_qwen3_4b_fp8() (
  local example_path=$1
  export RAY_AUTH_MODE=token
  command ray get-auth-token --generate >/dev/null
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  cat > "$config" <<YAML
num_rollout: 1
num_steps_per_rollout: 1
rollout_batch_size: 1
n_samples_per_prompt: 8
global_batch_size: 8
over_sampling_batch_size: 8
rollout_max_response_len: 256
eval_interval: null
save: null
save_interval: null
use_wandb: false
wandb_mode: offline
save_debug_rollout_data: null
dynamic_sampling_filter_path: null
hf_checkpoint: "${MODEL_DIR}"
ref_load: "${MODEL_TORCH_DIST:-${MODEL_DIR}}"
load: "${MODEL_TORCH_DIST:-${MODEL_DIR}}"
prompt_data: "${DATA_PATH}"
actor_num_nodes: 1
actor_num_gpus_per_node: 4
rollout_num_gpus: 4
tensor_model_parallel_size: 2
rollout_num_gpus_per_engine: 2
YAML
  cd "${SLIME_ROOT}"
  cmp "${TARGET_ROOT}/${example_path}" "${example_path}"

  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
  export SLIME_ACCELERATOR=npu
  export WANDB_KEY=offline
  export WANDB_API_KEY=offline
  export WANDB_MODE=offline
  export RAY_OVERRIDE_RESOURCES="{\"GPU\":0,\"NPU\":4}"
  export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
  export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
  export SLIME_CI_RAY_GPUS="4"
  export SLIME_CI_CUSTOM_CONFIG="${config}"
  export SLIME_CI_HF_CHECKPOINT="${SLIME_CI_HF_CHECKPOINT:-${MODEL_DIR}}"
  export SLIME_CI_REF_LOAD="${SLIME_CI_REF_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_LOAD="${SLIME_CI_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_PROMPT_DATA="${SLIME_CI_PROMPT_DATA:-${DATA_PATH}}"
  export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"

  local log_path="${CI_OUTPUT_DIR}/upstream-example.log"
  ray() {
    if [[ "${1:-}" == "start" && -n "${SLIME_CI_RAY_GPUS:-}" ]]; then
      local args=()
      local saw_gpus=false
      shift
      while (( $# )); do
        case "$1" in
          --num-gpus)
            args+=("$1" "${SLIME_CI_RAY_GPUS}")
            saw_gpus=true
            shift 2
            ;;
          --num-gpus=*)
            args+=("--num-gpus=${SLIME_CI_RAY_GPUS}")
            saw_gpus=true
            shift
            ;;
          *)
            args+=("$1")
            shift
            ;;
        esac
      done
      if [[ "${saw_gpus}" == false ]]; then
        args+=("--num-gpus" "${SLIME_CI_RAY_GPUS}")
      fi
      command ray start "${args[@]}"
      return
    fi

    if [[ "${1:-}" == "job" && "${2:-}" == "submit" && -n "${SLIME_CI_CUSTOM_CONFIG:-}" ]]; then
      local args=("$@")
      local index
      for index in "${!args[@]}"; do
        if [[ "${args[$index]}" == --address=* ]]; then
          args[$index]="--address=http://127.0.0.1:8265"
        elif [[ "${args[$index]}" == "--hf-checkpoint" && -n "${SLIME_CI_HF_CHECKPOINT:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_HF_CHECKPOINT}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--ref-load" && -n "${SLIME_CI_REF_LOAD:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_REF_LOAD}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--load" && -n "${SLIME_CI_LOAD:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_LOAD}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--prompt-data" && -n "${SLIME_CI_PROMPT_DATA:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_PROMPT_DATA}"
          ((index += 1))
        fi
      done
      args+=("--custom-config-path" "$SLIME_CI_CUSTOM_CONFIG")
      command ray "${args[@]}"
      return
    fi

    command ray "$@"
  }

  source() {
    local target="$1"
    if [[ ! -f "$target" ]]; then
      case "$target" in
        */scripts/scripts/models/*|*/scripts/low_precision/../scripts/models/*)
          target="$SLIME_ROOT/scripts/models/${target##*/}"
          ;;
      esac
    fi
    shift
    builtin source "${target}" "$@"
  }
  export -f ray source
  if ! grep -Eq '^[[:space:]]*ray start' "${example_path}"; then
    ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "4" \
      --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265
  fi
  local status=0
  timeout --verbose --kill-after=30s 30m bash "$example_path" 2>&1 | tee "$log_path" || status=$?
  if (( status == 124 )); then
    echo 'Slime example exceeded its 30 minute execution budget' >&2
  fi
  (( status == 0 )) || return "$status"
  python - "${log_path}" <<'PY'
import re
import sys
from pathlib import Path

log = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
if not re.search(r"\bstep\s+\d+:[^\n]*['\"]train/(?:loss|grad_norm)['\"]\s*:\s*[-+]?\d", log):
    raise SystemExit("No completed training step with a numeric loss or gradient norm")
print("Verified a completed training step with a numeric metric")
PY
)

run_eval_multi_task() (
  local example_path=$1
  export RAY_AUTH_MODE=token
  command ray get-auth-token --generate >/dev/null
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  cat > "$config" <<YAML
num_rollout: 1
num_steps_per_rollout: 1
rollout_batch_size: 1
n_samples_per_prompt: 8
global_batch_size: 8
over_sampling_batch_size: 8
rollout_max_response_len: 256
eval_interval: 1
save: null
save_interval: null
use_wandb: false
wandb_mode: offline
save_debug_rollout_data: null
dynamic_sampling_filter_path: null
hf_checkpoint: "${MODEL_DIR}"
ref_load: "${MODEL_TORCH_DIST:-${MODEL_DIR}}"
load: "${MODEL_TORCH_DIST:-${MODEL_DIR}}"
prompt_data: "${DATA_PATH}"
start_rollout_id: 0
skip_eval_before_train: true
YAML
  cd "${SLIME_ROOT}"
  cmp "${TARGET_ROOT}/${example_path}" "${example_path}"

  local eval_config="${CI_OUTPUT_DIR}/${PROFILE}-datasets.yaml"
  python - "${example_path%/*}/multi_task.yaml" "$eval_config" <<'PY'
import sys
from pathlib import Path

import yaml

source_path, output_path = map(Path, sys.argv[1:])
config = yaml.safe_load(source_path.read_text(encoding="utf-8"))
config["eval"]["defaults"]["max_response_len"] = 512
for dataset in config["eval"]["datasets"]:
    dataset["n_samples_per_eval_prompt"] = 1
output_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
PY

  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
  export SLIME_ACCELERATOR=npu
  export WANDB_KEY=offline
  export WANDB_API_KEY=offline
  export WANDB_MODE=offline
  export SLIME_CI_RAY_GPUS="${SLIME_CI_EVAL_NPUS:?Multi-task evaluation setup did not report the NPU count}"
  export RAY_OVERRIDE_RESOURCES="{\"GPU\":0,\"NPU\":${SLIME_CI_RAY_GPUS}}"
  export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
  export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
  export SLIME_CI_EVAL_CONFIG="$eval_config"
  export SLIME_CI_CUSTOM_CONFIG="${config}"
  export SLIME_CI_HF_CHECKPOINT="${SLIME_CI_HF_CHECKPOINT:-${MODEL_DIR}}"
  export SLIME_CI_REF_LOAD="${SLIME_CI_REF_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_LOAD="${SLIME_CI_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_PROMPT_DATA="${SLIME_CI_PROMPT_DATA:-${DATA_PATH}}"
  export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"

  local log_path="${CI_OUTPUT_DIR}/upstream-example.log"
  ray() {
    if [[ "${1:-}" == "start" && -n "${SLIME_CI_RAY_GPUS:-}" ]]; then
      local args=()
      local saw_gpus=false
      shift
      while (( $# )); do
        case "$1" in
          --num-gpus)
            args+=("$1" "${SLIME_CI_RAY_GPUS}")
            saw_gpus=true
            shift 2
            ;;
          --num-gpus=*)
            args+=("--num-gpus=${SLIME_CI_RAY_GPUS}")
            saw_gpus=true
            shift
            ;;
          *)
            args+=("$1")
            shift
            ;;
        esac
      done
      if [[ "${saw_gpus}" == false ]]; then
        args+=("--num-gpus" "${SLIME_CI_RAY_GPUS}")
      fi
      command ray start "${args[@]}"
      return
    fi

    if [[ "${1:-}" == "job" && "${2:-}" == "submit" && -n "${SLIME_CI_CUSTOM_CONFIG:-}" ]]; then
      local args=("$@")
      local index
      for index in "${!args[@]}"; do
        if [[ "${args[$index]}" == --address=* ]]; then
          args[$index]="--address=http://127.0.0.1:8265"
        elif [[ "${args[$index]}" == "--eval-config" ]]; then
          args[$((index + 1))]="$SLIME_CI_EVAL_CONFIG"
        elif [[ "${args[$index]}" == "--actor-num-gpus-per-node" ]]; then
          args[$((index + 1))]=4
        elif [[ "${args[$index]}" == "--colocate" && "$SLIME_CI_RAY_GPUS" == 8 ]]; then
          unset 'args[index]'
        elif [[ "${args[$index]}" == "--sglang-mem-fraction-static" ]]; then
          args[$((index + 1))]=0.30
        elif [[ "${args[$index]}" == "--hf-checkpoint" && -n "${SLIME_CI_HF_CHECKPOINT:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_HF_CHECKPOINT}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--ref-load" && -n "${SLIME_CI_REF_LOAD:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_REF_LOAD}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--load" && -n "${SLIME_CI_LOAD:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_LOAD}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--prompt-data" && -n "${SLIME_CI_PROMPT_DATA:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_PROMPT_DATA}"
          ((index += 1))
        fi
      done
      args+=(--num-gpus-per-node "$SLIME_CI_RAY_GPUS" --rollout-num-gpus 4 --no-offload-train --no-offload-rollout)
      args+=("--custom-config-path" "$SLIME_CI_CUSTOM_CONFIG")
      command ray "${args[@]}"
      return
    fi

    command ray "$@"
  }
  export -f ray
  if ! grep -Eq '^[[:space:]]*ray start' "${example_path}"; then
    ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "$SLIME_CI_RAY_GPUS" \
      --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265
  fi
  local status=0
  timeout --verbose --kill-after=30s 30m bash "$example_path" 2>&1 | tee "$log_path" || status=$?
  if (( status == 124 )); then
    echo 'Slime example exceeded its 30 minute execution budget' >&2
  fi
  (( status == 0 )) || return "$status"
  python - "${log_path}" <<'PY'
import re
import sys
from pathlib import Path

log = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
if not re.search(r"\bstep\s+\d+:[^\n]*['\"]train/(?:loss|grad_norm)['\"]\s*:\s*[-+]?\d", log):
    raise SystemExit("No completed training step with a numeric loss or gradient norm")
# In Slime the rollout actor emits one metrics dictionary after all evaluations finish.
scores = r"['\"]eval/(aime|gpqa|ifbench)['\"]\s*:\s*[-+]?\d"
expected = {"aime", "gpqa", "ifbench"}
if not any(set(re.findall(scores, line)) == expected for line in log.splitlines() if re.search(r"\beval \d+: \{", line)):
    raise SystemExit("No evaluation result contains scores for AIME, GPQA and IFBench")
print("Verified a completed training step and evaluation scores for AIME, GPQA and IFBench")
PY
)

run_geo3k_vlm() (
  local example_path=$1
  export RAY_AUTH_MODE=token
  command ray get-auth-token --generate >/dev/null
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  cat > "$config" <<YAML
num_rollout: 1
num_steps_per_rollout: 1
rollout_batch_size: 1
n_samples_per_prompt: 8
global_batch_size: 8
over_sampling_batch_size: 8
rollout_max_response_len: 256
eval_interval: null
save: null
save_interval: null
use_wandb: false
wandb_mode: offline
save_debug_rollout_data: null
dynamic_sampling_filter_path: null
hf_checkpoint: "${MODEL_DIR}"
ref_load: "${MODEL_TORCH_DIST:-${MODEL_DIR}}"
load: "${MODEL_TORCH_DIST:-${MODEL_DIR}}"
prompt_data: "${DATA_PATH}"
actor_num_nodes: 1
actor_num_gpus_per_node: 8
rollout_num_gpus: 8
rollout_num_gpus_per_engine: 8
sglang_ep_size: 8
YAML
  export SLIME_SCRIPT_NUM_GPUS=8
  cd "${SLIME_ROOT}"
  cmp "${TARGET_ROOT}/${example_path}" "${example_path}"

  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
  export SLIME_ACCELERATOR=npu
  # A2/A3 GDN kernels require a BF16 recurrent state.
  export SGLANG_MAMBA_SSM_DTYPE=bfloat16
  export WANDB_KEY=offline
  export WANDB_API_KEY=offline
  export WANDB_MODE=offline
  export RAY_OVERRIDE_RESOURCES="{\"GPU\":0,\"NPU\":8}"
  export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
  export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
  export SLIME_CI_RAY_GPUS="8"
  export SLIME_CI_CUSTOM_CONFIG="${config}"
  export SLIME_CI_HF_CHECKPOINT="${SLIME_CI_HF_CHECKPOINT:-${MODEL_DIR}}"
  export SLIME_CI_REF_LOAD="${SLIME_CI_REF_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_LOAD="${SLIME_CI_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_PROMPT_DATA="${SLIME_CI_PROMPT_DATA:-${DATA_PATH}}"
  export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"

  local log_path="${CI_OUTPUT_DIR}/upstream-example.log"
  ray() {
    if [[ "${1:-}" == "start" && -n "${SLIME_CI_RAY_GPUS:-}" ]]; then
      local args=()
      local saw_gpus=false
      shift
      while (( $# )); do
        case "$1" in
          --num-gpus)
            args+=("$1" "${SLIME_CI_RAY_GPUS}")
            saw_gpus=true
            shift 2
            ;;
          --num-gpus=*)
            args+=("--num-gpus=${SLIME_CI_RAY_GPUS}")
            saw_gpus=true
            shift
            ;;
          *)
            args+=("$1")
            shift
            ;;
        esac
      done
      if [[ "${saw_gpus}" == false ]]; then
        args+=("--num-gpus" "${SLIME_CI_RAY_GPUS}")
      fi
      command ray start "${args[@]}"
      return
    fi

    if [[ "${1:-}" == "job" && "${2:-}" == "submit" && -n "${SLIME_CI_CUSTOM_CONFIG:-}" ]]; then
      local args=("$@")
      local index
      for index in "${!args[@]}"; do
        if [[ "${args[$index]}" == --address=* ]]; then
          args[$index]="--address=http://127.0.0.1:8265"
        elif [[ "${args[$index]}" == "--hf-checkpoint" && -n "${SLIME_CI_HF_CHECKPOINT:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_HF_CHECKPOINT}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--ref-load" && -n "${SLIME_CI_REF_LOAD:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_REF_LOAD}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--load" && -n "${SLIME_CI_LOAD:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_LOAD}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--prompt-data" && -n "${SLIME_CI_PROMPT_DATA:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_PROMPT_DATA}"
          ((index += 1))
        fi
      done
      args+=("--custom-config-path" "$SLIME_CI_CUSTOM_CONFIG")
      command ray "${args[@]}"
      return
    fi

    command ray "$@"
  }
  export -f ray
  if ! grep -Eq '^[[:space:]]*ray start' "${example_path}"; then
    ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "8" \
      --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265
  fi
  local status=0
  timeout --verbose --kill-after=30s 30m bash "$example_path" 2>&1 | tee "$log_path" || status=$?
  if (( status == 124 )); then
    echo 'Slime example exceeded its 30 minute execution budget' >&2
  fi
  (( status == 0 )) || return "$status"
  python - "${log_path}" <<'PY'
import re
import sys
from pathlib import Path

log = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
if not re.search(r"\bstep\s+\d+:[^\n]*['\"]train/(?:loss|grad_norm)['\"]\s*:\s*[-+]?\d", log):
    raise SystemExit("No completed training step with a numeric loss or gradient norm")
print("Verified a completed training step with a numeric metric")
PY
)

run_geo3k_vlm_multi_turn() (
  local example_path=$1
  export RAY_AUTH_MODE=token
  command ray get-auth-token --generate >/dev/null
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  cat "${TARGET_ROOT}/examples/geo3k_vlm_multi_turn/geo3k_vlm_multi_turn_config.yaml" > "${config}"
  cat >> "${config}" <<YAML
max_turns: 2
num_rollout: 1
num_steps_per_rollout: 1
rollout_batch_size: 1
n_samples_per_prompt: 8
global_batch_size: 8
over_sampling_batch_size: 8
rollout_max_response_len: 256
eval_interval: null
save: null
save_interval: null
use_wandb: false
wandb_mode: offline
hf_checkpoint: "${MODEL_DIR}"
load: "${MODEL_DIR}"
prompt_data: "${DATA_PATH}"
YAML
  cd "${SLIME_ROOT}"
  cmp "${TARGET_ROOT}/${example_path}" "${example_path}"

  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
  export SLIME_ACCELERATOR=npu
  # A2/A3 GDN kernels require a BF16 recurrent state.
  export SGLANG_MAMBA_SSM_DTYPE=bfloat16
  export SLIME_SCRIPT_NUM_GPUS="4"
  export WANDB_KEY=offline
  export WANDB_API_KEY=offline
  export WANDB_MODE=offline
  export RAY_OVERRIDE_RESOURCES="{\"GPU\":0,\"NPU\":4}"
  export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
  export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
  export SLIME_CI_RAY_GPUS="4"
  export SLIME_CI_CUSTOM_CONFIG="${config}"
  export SLIME_CI_HF_CHECKPOINT="${SLIME_CI_HF_CHECKPOINT:-${MODEL_DIR}}"
  export SLIME_CI_REF_LOAD="${SLIME_CI_REF_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_LOAD="${SLIME_CI_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_PROMPT_DATA="${SLIME_CI_PROMPT_DATA:-${DATA_PATH}}"
  export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"

  local log_path="${CI_OUTPUT_DIR}/upstream-example.log"
  ray() {
    if [[ "${1:-}" == "start" && -n "${SLIME_CI_RAY_GPUS:-}" ]]; then
      local args=()
      local saw_gpus=false
      shift
      while (( $# )); do
        case "$1" in
          --num-gpus)
            args+=("$1" "${SLIME_CI_RAY_GPUS}")
            saw_gpus=true
            shift 2
            ;;
          --num-gpus=*)
            args+=("--num-gpus=${SLIME_CI_RAY_GPUS}")
            saw_gpus=true
            shift
            ;;
          *)
            args+=("$1")
            shift
            ;;
        esac
      done
      if [[ "${saw_gpus}" == false ]]; then
        args+=("--num-gpus" "${SLIME_CI_RAY_GPUS}")
      fi
      command ray start "${args[@]}"
      return
    fi

    if [[ "${1:-}" == "job" && "${2:-}" == "submit" && -n "${SLIME_CI_CUSTOM_CONFIG:-}" ]]; then
      local args=("$@")
      local index
      for index in "${!args[@]}"; do
        if [[ "${args[$index]}" == --address=* ]]; then
          args[$index]="--address=http://127.0.0.1:8265"
        elif [[ "${args[$index]}" == "--hf-checkpoint" && -n "${SLIME_CI_HF_CHECKPOINT:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_HF_CHECKPOINT}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--ref-load" && -n "${SLIME_CI_REF_LOAD:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_REF_LOAD}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--load" && -n "${SLIME_CI_LOAD:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_LOAD}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--prompt-data" && -n "${SLIME_CI_PROMPT_DATA:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_PROMPT_DATA}"
          ((index += 1))
        fi
      done
      args+=("--custom-config-path" "$SLIME_CI_CUSTOM_CONFIG")
      command ray "${args[@]}"
      return
    fi

    command ray "$@"
  }

  hf() {
    if [[ "$*" == 'download Qwen/Qwen3.5-35B-A3B --local-dir /root/models/Qwen3.5-35B-A3B' ]]; then
      test -s /root/models/Qwen3.5-35B-A3B/config.json || return 1
      printf 'Using Qwen3.5-35B-A3B checkpoint prepared during setup\n'
    else
      command hf "$@"
    fi
  }
  export -f ray hf
  local status=0
  timeout --verbose --kill-after=30s 30m python3 "$example_path" 2>&1 | tee "$log_path" || status=$?
  if (( status == 124 )); then
    echo 'Slime example exceeded its 30 minute execution budget' >&2
  fi
  (( status == 0 )) || return "$status"
  python - "${log_path}" <<'PY'
import re
import sys
from pathlib import Path

log = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
if not re.search(r"\bstep\s+\d+:[^\n]*['\"]train/(?:loss|grad_norm)['\"]\s*:\s*[-+]?\d", log):
    raise SystemExit("No completed training step with a numeric loss or gradient norm")
print("Verified a completed training step with a numeric metric")
PY
)

run_qwen3_30b_a3b_multi_agent() (
  local example_path=$1
  export RAY_AUTH_MODE=token
  command ray get-auth-token --generate >/dev/null
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  cat > "$config" <<YAML
num_rollout: 1
num_steps_per_rollout: 1
rollout_batch_size: 1
n_samples_per_prompt: 8
global_batch_size: 8
over_sampling_batch_size: 8
rollout_max_response_len: 256
eval_interval: null
save: null
save_interval: null
use_wandb: false
wandb_mode: offline
save_debug_rollout_data: null
dynamic_sampling_filter_path: null
hf_checkpoint: "${MODEL_DIR}"
ref_load: "${MODEL_TORCH_DIST:-${MODEL_DIR}}"
load: "${MODEL_TORCH_DIST:-${MODEL_DIR}}"
prompt_data: "${DATA_PATH}"
actor_num_nodes: 1
actor_num_gpus_per_node: 8
rollout_num_gpus: 8
rollout_num_gpus_per_engine: 8
YAML
  cd "${SLIME_ROOT}"
  cmp "${TARGET_ROOT}/${example_path}" "${example_path}"

  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
  export SLIME_ACCELERATOR=npu
  export WANDB_KEY=offline
  export WANDB_API_KEY=offline
  export WANDB_MODE=offline
  export RAY_OVERRIDE_RESOURCES="{\"GPU\":0,\"NPU\":8}"
  export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
  export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
  export SLIME_CI_RAY_GPUS="8"
  export SLIME_CI_CUSTOM_CONFIG="${config}"
  export SLIME_CI_HF_CHECKPOINT="${SLIME_CI_HF_CHECKPOINT:-${MODEL_DIR}}"
  export SLIME_CI_REF_LOAD="${SLIME_CI_REF_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_LOAD="${SLIME_CI_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_PROMPT_DATA="${SLIME_CI_PROMPT_DATA:-${DATA_PATH}}"
  export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"

  local log_path="${CI_OUTPUT_DIR}/upstream-example.log"
  ray() {
    if [[ "${1:-}" == "start" && -n "${SLIME_CI_RAY_GPUS:-}" ]]; then
      local args=()
      local saw_gpus=false
      shift
      while (( $# )); do
        case "$1" in
          --num-gpus)
            args+=("$1" "${SLIME_CI_RAY_GPUS}")
            saw_gpus=true
            shift 2
            ;;
          --num-gpus=*)
            args+=("--num-gpus=${SLIME_CI_RAY_GPUS}")
            saw_gpus=true
            shift
            ;;
          *)
            args+=("$1")
            shift
            ;;
        esac
      done
      if [[ "${saw_gpus}" == false ]]; then
        args+=("--num-gpus" "${SLIME_CI_RAY_GPUS}")
      fi
      command ray start "${args[@]}"
      return
    fi

    if [[ "${1:-}" == "job" && "${2:-}" == "submit" && -n "${SLIME_CI_CUSTOM_CONFIG:-}" ]]; then
      local args=("$@")
      local index
      for index in "${!args[@]}"; do
        if [[ "${args[$index]}" == --address=* ]]; then
          args[$index]="--address=http://127.0.0.1:8265"
        elif [[ "${args[$index]}" == "--hf-checkpoint" && -n "${SLIME_CI_HF_CHECKPOINT:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_HF_CHECKPOINT}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--ref-load" && -n "${SLIME_CI_REF_LOAD:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_REF_LOAD}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--load" && -n "${SLIME_CI_LOAD:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_LOAD}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--prompt-data" && -n "${SLIME_CI_PROMPT_DATA:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_PROMPT_DATA}"
          ((index += 1))
        fi
      done
      args+=("--custom-config-path" "$SLIME_CI_CUSTOM_CONFIG")
      command ray "${args[@]}"
      return
    fi

    command ray "$@"
  }
  export -f ray
  if ! grep -Eq '^[[:space:]]*ray start' "${example_path}"; then
    ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "8" \
      --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265
  fi
  local status=0
  timeout --verbose --kill-after=30s 30m bash "$example_path" 2>&1 | tee "$log_path" || status=$?
  if (( status == 124 )); then
    echo 'Slime example exceeded its 30 minute execution budget' >&2
  fi
  (( status == 0 )) || return "$status"
  python - "${log_path}" <<'PY'
import re
import sys
from pathlib import Path

log = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
if not re.search(r"\bstep\s+\d+:[^\n]*['\"]train/(?:loss|grad_norm)['\"]\s*:\s*[-+]?\d", log):
    raise SystemExit("No completed training step with a numeric loss or gradient norm")
print("Verified a completed training step with a numeric metric")
PY
)

run_qwen3_8b_opd_megatron() (
  local example_path=$1
  export RAY_AUTH_MODE=token
  command ray get-auth-token --generate >/dev/null
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  cat > "$config" <<YAML
num_rollout: 1
num_steps_per_rollout: 1
rollout_batch_size: 1
n_samples_per_prompt: 8
global_batch_size: 8
over_sampling_batch_size: 8
rollout_max_response_len: 256
eval_interval: null
save: null
save_interval: null
use_wandb: false
wandb_mode: offline
save_debug_rollout_data: null
dynamic_sampling_filter_path: null
hf_checkpoint: "${MODEL_DIR}"
ref_load: "${MODEL_TORCH_DIST:-${MODEL_DIR}}"
load: "${MODEL_TORCH_DIST:-${MODEL_DIR}}"
prompt_data: "${DATA_PATH}"
actor_num_nodes: 1
actor_num_gpus_per_node: 2
rollout_num_gpus: 2
opd_teacher_load: "${MODEL_TORCH_DIST}"
YAML
  cd "${SLIME_ROOT}"
  cmp "${TARGET_ROOT}/${example_path}" "${example_path}"

  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
  export SLIME_ACCELERATOR=npu
  export WANDB_KEY=offline
  export WANDB_API_KEY=offline
  export WANDB_MODE=offline
  export RAY_OVERRIDE_RESOURCES="{\"GPU\":0,\"NPU\":4}"
  export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
  export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
  export SLIME_CI_RAY_GPUS="4"
  export SLIME_CI_CUSTOM_CONFIG="${config}"
  export SLIME_CI_HF_CHECKPOINT="${SLIME_CI_HF_CHECKPOINT:-${MODEL_DIR}}"
  export SLIME_CI_REF_LOAD="${SLIME_CI_REF_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_LOAD="${SLIME_CI_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_PROMPT_DATA="${SLIME_CI_PROMPT_DATA:-${DATA_PATH}}"
  export SLIME_CI_TEACHER_LOAD="${SLIME_CI_TEACHER_LOAD:-${TEACHER_TORCH_DIST:-}}"
  export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"

  local log_path="${CI_OUTPUT_DIR}/upstream-example.log"
  ray() {
    if [[ "${1:-}" == "start" && -n "${SLIME_CI_RAY_GPUS:-}" ]]; then
      local args=()
      local saw_gpus=false
      shift
      while (( $# )); do
        case "$1" in
          --num-gpus)
            args+=("$1" "${SLIME_CI_RAY_GPUS}")
            saw_gpus=true
            shift 2
            ;;
          --num-gpus=*)
            args+=("--num-gpus=${SLIME_CI_RAY_GPUS}")
            saw_gpus=true
            shift
            ;;
          *)
            args+=("$1")
            shift
            ;;
        esac
      done
      if [[ "${saw_gpus}" == false ]]; then
        args+=("--num-gpus" "${SLIME_CI_RAY_GPUS}")
      fi
      command ray start "${args[@]}"
      return
    fi

    if [[ "${1:-}" == "job" && "${2:-}" == "submit" && -n "${SLIME_CI_CUSTOM_CONFIG:-}" ]]; then
      local args=("$@")
      local index
      for index in "${!args[@]}"; do
        if [[ "${args[$index]}" == --address=* ]]; then
          args[$index]="--address=http://127.0.0.1:8265"
        elif [[ "${args[$index]}" == "--hf-checkpoint" && -n "${SLIME_CI_HF_CHECKPOINT:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_HF_CHECKPOINT}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--ref-load" && -n "${SLIME_CI_REF_LOAD:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_REF_LOAD}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--load" && -n "${SLIME_CI_LOAD:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_LOAD}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--prompt-data" && -n "${SLIME_CI_PROMPT_DATA:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_PROMPT_DATA}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--opd-teacher-load" && -n "${SLIME_CI_TEACHER_LOAD:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_TEACHER_LOAD}"
          ((index += 1))
        fi
      done
      args+=("--custom-config-path" "$SLIME_CI_CUSTOM_CONFIG")
      command ray "${args[@]}"
      return
    fi

    command ray "$@"
  }
  export -f ray
  if ! grep -Eq '^[[:space:]]*ray start' "${example_path}"; then
    ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "4" \
      --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265
  fi
  local status=0
  timeout --verbose --kill-after=30s 30m bash "$example_path" 2>&1 | tee "$log_path" || status=$?
  if (( status == 124 )); then
    echo 'Slime example exceeded its 30 minute execution budget' >&2
  fi
  (( status == 0 )) || return "$status"
  python - "${log_path}" <<'PY'
import re
import sys
from pathlib import Path

log = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
if not re.search(r"\bstep\s+\d+:[^\n]*['\"]train/(?:loss|grad_norm)['\"]\s*:\s*[-+]?\d", log):
    raise SystemExit("No completed training step with a numeric loss or gradient norm")
print("Verified a completed training step with a numeric metric")
PY
)

run_qwen3_8b_opd_sglang() (
  local example_path=$1
  export RAY_AUTH_MODE=token
  command ray get-auth-token --generate >/dev/null
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  cat > "$config" <<YAML
num_rollout: 1
num_steps_per_rollout: 1
rollout_batch_size: 1
n_samples_per_prompt: 8
global_batch_size: 8
over_sampling_batch_size: 8
rollout_max_response_len: 256
eval_interval: null
save: null
save_interval: null
use_wandb: false
wandb_mode: offline
save_debug_rollout_data: null
dynamic_sampling_filter_path: null
hf_checkpoint: "${STUDENT_MODEL_DIR}"
ref_load: "${STUDENT_TORCH_DIST}"
load: "${STUDENT_TORCH_DIST}"
prompt_data: "${DATA_PATH}"
actor_num_nodes: 1
actor_num_gpus_per_node: 2
rollout_num_gpus: 2
YAML
  export SLIME_CI_HF_CHECKPOINT="${STUDENT_MODEL_DIR}"
  export SLIME_CI_REF_LOAD="${STUDENT_TORCH_DIST}"
  export SLIME_CI_LOAD="${STUDENT_TORCH_DIST}"
  export SLIME_CI_TEACHER_NPUS=4,5,6,7
  export SLIME_CI_TEACHER_TP=4
  export SLIME_CI_RAY_NPUS=0,1,2,3
  cd "${SLIME_ROOT}"
  cmp "${TARGET_ROOT}/${example_path}" "${example_path}"

  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
  export SLIME_ACCELERATOR=npu
  export WANDB_KEY=offline
  export WANDB_API_KEY=offline
  export WANDB_MODE=offline
  export RAY_OVERRIDE_RESOURCES="{\"GPU\":0,\"NPU\":4}"
  export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
  export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
  export SLIME_CI_RAY_GPUS="4"
  export SLIME_CI_CUSTOM_CONFIG="${config}"
  export SLIME_CI_HF_CHECKPOINT="${SLIME_CI_HF_CHECKPOINT:-${MODEL_DIR}}"
  export SLIME_CI_REF_LOAD="${SLIME_CI_REF_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_LOAD="${SLIME_CI_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_PROMPT_DATA="${SLIME_CI_PROMPT_DATA:-${DATA_PATH}}"
  export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"

  local log_path="${CI_OUTPUT_DIR}/upstream-example.log"
  ray() {
    if [[ "${1:-}" == "start" && -n "${SLIME_CI_RAY_GPUS:-}" ]]; then
      local args=()
      local saw_gpus=false
      shift
      while (( $# )); do
        case "$1" in
          --num-gpus)
            args+=("$1" "${SLIME_CI_RAY_GPUS}")
            saw_gpus=true
            shift 2
            ;;
          --num-gpus=*)
            args+=("--num-gpus=${SLIME_CI_RAY_GPUS}")
            saw_gpus=true
            shift
            ;;
          *)
            args+=("$1")
            shift
            ;;
        esac
      done
      if [[ "${saw_gpus}" == false ]]; then
        args+=("--num-gpus" "${SLIME_CI_RAY_GPUS}")
      fi
      ASCEND_RT_VISIBLE_DEVICES="$SLIME_CI_RAY_NPUS" command ray start "${args[@]}"
      return
    fi

    if [[ "${1:-}" == "job" && "${2:-}" == "submit" && -n "${SLIME_CI_CUSTOM_CONFIG:-}" ]]; then
      local args=("$@")
      local index
      for index in "${!args[@]}"; do
        if [[ "${args[$index]}" == --address=* ]]; then
          args[$index]="--address=http://127.0.0.1:8265"
        elif [[ "${args[$index]}" == "--hf-checkpoint" && -n "${SLIME_CI_HF_CHECKPOINT:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_HF_CHECKPOINT}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--ref-load" && -n "${SLIME_CI_REF_LOAD:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_REF_LOAD}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--load" && -n "${SLIME_CI_LOAD:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_LOAD}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--prompt-data" && -n "${SLIME_CI_PROMPT_DATA:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_PROMPT_DATA}"
          ((index += 1))
        fi
      done
      args+=("--custom-config-path" "$SLIME_CI_CUSTOM_CONFIG")
      command ray "${args[@]}"
      return
    fi

    command ray "$@"
  }

  python3() {
    if [[ "${PROFILE:-}" == qwen3_8b_opd_sglang && "${1:-}" == -m && "${2:-}" == sglang.launch_server ]]; then
      local args=("$1" "$2")
      local teacher_tp=${SLIME_CI_TEACHER_TP:-2}
      shift 2
      while (( $# )); do
        case "$1" in
          --model-path)
            args+=("$1" "${TEACHER_MODEL_DIR}")
            shift 2
            ;;
          --tp)
            args+=("$1" "${teacher_tp}")
            shift 2
            ;;
          *)
            args+=("$1")
            shift
            ;;
        esac
      done
      ASCEND_RT_VISIBLE_DEVICES="$SLIME_CI_TEACHER_NPUS" command python3 "${args[@]}"
      return
    fi
    command python3 "$@"
  }
  export -f ray python3
  if ! grep -Eq '^[[:space:]]*ray start' "${example_path}"; then
    ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "4" \
      --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265
  fi
  local status=0
  timeout --verbose --kill-after=30s 30m bash "$example_path" 2>&1 | tee "$log_path" || status=$?
  if (( status == 124 )); then
    echo 'Slime example exceeded its 30 minute execution budget' >&2
  fi
  (( status == 0 )) || return "$status"
  python - "${log_path}" <<'PY'
import re
import sys
from pathlib import Path

log = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
if not re.search(r"\bstep\s+\d+:[^\n]*['\"]train/(?:loss|grad_norm)['\"]\s*:\s*[-+]?\d", log):
    raise SystemExit("No completed training step with a numeric loss or gradient norm")
print("Verified a completed training step with a numeric metric")
PY
)

run_retool_qwen3_4b_rl() (
  local example_path=$1
  export RAY_AUTH_MODE=token
  command ray get-auth-token --generate >/dev/null
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  cat > "$config" <<YAML
num_rollout: 1
num_steps_per_rollout: 1
rollout_batch_size: 1
n_samples_per_prompt: 8
global_batch_size: 8
over_sampling_batch_size: 8
rollout_max_response_len: 256
eval_interval: null
save: null
save_interval: null
use_wandb: false
wandb_mode: offline
save_debug_rollout_data: null
dynamic_sampling_filter_path: null
hf_checkpoint: "${MODEL_DIR}"
ref_load: "${MODEL_TORCH_DIST:-${MODEL_DIR}}"
load: "${MODEL_TORCH_DIST:-${MODEL_DIR}}"
prompt_data: "${DATA_PATH}"
YAML
  cd "${SLIME_ROOT}"
  cmp "${TARGET_ROOT}/${example_path}" "${example_path}"

  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
  export SLIME_ACCELERATOR=npu
  export WANDB_KEY=offline
  export WANDB_API_KEY=offline
  export WANDB_MODE=offline
  export SLIME_CI_RAY_GPUS="${SLIME_CI_RETOOL_RL_NPUS:?ReTool RL setup did not report the NPU count}"
  export RAY_OVERRIDE_RESOURCES="{\"GPU\":0,\"NPU\":${SLIME_CI_RAY_GPUS}}"
  export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
  export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
  export SLIME_CI_CUSTOM_CONFIG="${config}"
  export SLIME_CI_HF_CHECKPOINT="${SLIME_CI_HF_CHECKPOINT:-${MODEL_DIR}}"
  export SLIME_CI_REF_LOAD="${SLIME_CI_REF_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_LOAD="${SLIME_CI_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_PROMPT_DATA="${SLIME_CI_PROMPT_DATA:-${DATA_PATH}}"
  export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"

  local log_path="${CI_OUTPUT_DIR}/upstream-example.log"
  ray() {
    if [[ "${1:-}" == "start" && -n "${SLIME_CI_RAY_GPUS:-}" ]]; then
      local args=()
      local saw_gpus=false
      shift
      while (( $# )); do
        case "$1" in
          --num-gpus)
            args+=("$1" "${SLIME_CI_RAY_GPUS}")
            saw_gpus=true
            shift 2
            ;;
          --num-gpus=*)
            args+=("--num-gpus=${SLIME_CI_RAY_GPUS}")
            saw_gpus=true
            shift
            ;;
          *)
            args+=("$1")
            shift
            ;;
        esac
      done
      if [[ "${saw_gpus}" == false ]]; then
        args+=("--num-gpus" "${SLIME_CI_RAY_GPUS}")
      fi
      command ray start "${args[@]}"
      return
    fi

    if [[ "${1:-}" == "job" && "${2:-}" == "submit" && -n "${SLIME_CI_CUSTOM_CONFIG:-}" ]]; then
      local args=("$@")
      local index
      for index in "${!args[@]}"; do
        if [[ "${args[$index]}" == --address=* ]]; then
          args[$index]="--address=http://127.0.0.1:8265"
        elif [[ "${args[$index]}" == "--colocate" && "$SLIME_CI_RAY_GPUS" == 8 ]]; then
          unset 'args[index]'
        elif [[ "${args[$index]}" == "--sglang-mem-fraction-static" ]]; then
          args[$((index + 1))]=0.30
          ((index += 1))
        elif [[ "${args[$index]}" == "--hf-checkpoint" && -n "${SLIME_CI_HF_CHECKPOINT:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_HF_CHECKPOINT}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--ref-load" && -n "${SLIME_CI_REF_LOAD:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_REF_LOAD}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--load" && -n "${SLIME_CI_LOAD:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_LOAD}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--prompt-data" && -n "${SLIME_CI_PROMPT_DATA:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_PROMPT_DATA}"
          ((index += 1))
        fi
      done
      # Keep the upstream four training ranks and split rollout onto separate cards on A2.
      args+=(--num-gpus-per-node "$SLIME_CI_RAY_GPUS" --no-offload-train)
      if [[ "$SLIME_CI_RAY_GPUS" == 8 ]]; then
        args+=(--rollout-num-gpus 4 --no-offload-rollout)
      fi
      args+=("--custom-config-path" "$SLIME_CI_CUSTOM_CONFIG")
      command ray "${args[@]}"
      return
    fi

    command ray "$@"
  }
  export -f ray
  if ! grep -Eq '^[[:space:]]*ray start' "${example_path}"; then
    ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "$SLIME_CI_RAY_GPUS" \
      --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265
  fi
  local status=0
  timeout --verbose --kill-after=30s 30m bash "$example_path" 2>&1 | tee "$log_path" || status=$?
  if (( status == 124 )); then
    echo 'Slime example exceeded its 30 minute execution budget' >&2
  fi
  (( status == 0 )) || return "$status"
  python - "${log_path}" <<'PY'
import re
import sys
from pathlib import Path

log = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
if not re.search(r"\bstep\s+\d+:[^\n]*['\"]train/(?:loss|grad_norm)['\"]\s*:\s*[-+]?\d", log):
    raise SystemExit("No completed training step with a numeric loss or gradient norm")
print("Verified a completed training step with a numeric metric")
PY
)

run_retool_qwen3_4b_sft() (
  local example_path=$1
  export RAY_AUTH_MODE=token
  command ray get-auth-token --generate >/dev/null
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  cat > "${config}" <<YAML
num_epoch: 1
rollout_batch_size: 8
global_batch_size: 8
actor_num_nodes: 1
actor_num_gpus_per_node: 4
tensor_model_parallel_size: ${RETOOL_SFT_TP:-1}
eval_interval: null
save: null
save_interval: null
use_wandb: false
wandb_mode: offline
hf_checkpoint: "${MODEL_DIR}"
ref_load: "${MODEL_TORCH_DIST}"
load: "${MODEL_TORCH_DIST}"
prompt_data: "${DATA_PATH}"
YAML
  cd "${SLIME_ROOT}"
  cmp "${TARGET_ROOT}/${example_path}" "${example_path}"

  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
  export SLIME_ACCELERATOR=npu
  export WANDB_KEY=offline
  export WANDB_API_KEY=offline
  export WANDB_MODE=offline
  export RAY_OVERRIDE_RESOURCES="{\"GPU\":0,\"NPU\":4}"
  export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
  export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
  export SLIME_CI_RAY_GPUS="4"
  export SLIME_CI_CUSTOM_CONFIG="${config}"
  export SLIME_CI_HF_CHECKPOINT="${SLIME_CI_HF_CHECKPOINT:-${MODEL_DIR}}"
  export SLIME_CI_REF_LOAD="${SLIME_CI_REF_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_LOAD="${SLIME_CI_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_PROMPT_DATA="${SLIME_CI_PROMPT_DATA:-${DATA_PATH}}"
  export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"

  local log_path="${CI_OUTPUT_DIR}/upstream-example.log"
  ray() {
    if [[ "${1:-}" == "start" && -n "${SLIME_CI_RAY_GPUS:-}" ]]; then
      local args=()
      local saw_gpus=false
      shift
      while (( $# )); do
        case "$1" in
          --num-gpus)
            args+=("$1" "${SLIME_CI_RAY_GPUS}")
            saw_gpus=true
            shift 2
            ;;
          --num-gpus=*)
            args+=("--num-gpus=${SLIME_CI_RAY_GPUS}")
            saw_gpus=true
            shift
            ;;
          *)
            args+=("$1")
            shift
            ;;
        esac
      done
      if [[ "${saw_gpus}" == false ]]; then
        args+=("--num-gpus" "${SLIME_CI_RAY_GPUS}")
      fi
      command ray start "${args[@]}"
      return
    fi

    if [[ "${1:-}" == "job" && "${2:-}" == "submit" && -n "${SLIME_CI_CUSTOM_CONFIG:-}" ]]; then
      local args=("$@")
      local index
      for index in "${!args[@]}"; do
        if [[ "${args[$index]}" == --address=* ]]; then
          args[$index]="--address=http://127.0.0.1:8265"
        elif [[ "${args[$index]}" == "--hf-checkpoint" && -n "${SLIME_CI_HF_CHECKPOINT:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_HF_CHECKPOINT}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--ref-load" && -n "${SLIME_CI_REF_LOAD:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_REF_LOAD}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--load" && -n "${SLIME_CI_LOAD:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_LOAD}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--prompt-data" && -n "${SLIME_CI_PROMPT_DATA:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_PROMPT_DATA}"
          ((index += 1))
        fi
      done
      args+=("--custom-config-path" "$SLIME_CI_CUSTOM_CONFIG")
      command ray "${args[@]}"
      return
    fi

    command ray "$@"
  }
  export -f ray
  if ! grep -Eq '^[[:space:]]*ray start' "${example_path}"; then
    ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "4" \
      --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265
  fi
  local status=0
  timeout --verbose --kill-after=30s 30m bash "$example_path" 2>&1 | tee "$log_path" || status=$?
  if (( status == 124 )); then
    echo 'Slime example exceeded its 30 minute execution budget' >&2
  fi
  (( status == 0 )) || return "$status"
  python - "${log_path}" <<'PY'
import re
import sys
from pathlib import Path

log = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
if not re.search(r"\bstep\s+\d+:[^\n]*['\"]train/(?:loss|grad_norm)['\"]\s*:\s*[-+]?\d", log):
    raise SystemExit("No completed training step with a numeric loss or gradient norm")
print("Verified a completed training step with a numeric metric")
PY
)

run_search_r1_qwen25_3b() (
  local example_path=$1
  export RAY_AUTH_MODE=token
  command ray get-auth-token --generate >/dev/null
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  cat > "$config" <<YAML
num_rollout: 1
num_steps_per_rollout: 1
rollout_batch_size: 1
n_samples_per_prompt: 8
global_batch_size: 8
over_sampling_batch_size: 8
rollout_max_response_len: 256
eval_interval: null
save: null
save_interval: null
use_wandb: false
wandb_mode: offline
save_debug_rollout_data: null
dynamic_sampling_filter_path: null
hf_checkpoint: "${MODEL_DIR}"
ref_load: "${MODEL_TORCH_DIST:-${MODEL_DIR}}"
load: "${MODEL_TORCH_DIST:-${MODEL_DIR}}"
prompt_data: "${DATA_PATH}"
YAML
  # Start the stub at submission, after the upstream launcher stops old Python processes.
  cd "${SLIME_ROOT}"
  cmp "${TARGET_ROOT}/${example_path}" "${example_path}"

  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
  export SLIME_ACCELERATOR=npu
  export WANDB_KEY=offline
  export WANDB_API_KEY=offline
  export WANDB_MODE=offline
  export SLIME_CI_RAY_GPUS="${SLIME_CI_SEARCH_R1_NPUS:?Search-R1 setup did not report the NPU count}"
  export RAY_OVERRIDE_RESOURCES="{\"GPU\":0,\"NPU\":${SLIME_CI_RAY_GPUS}}"
  export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
  export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
  export SLIME_CI_CUSTOM_CONFIG="${config}"
  export SLIME_CI_HF_CHECKPOINT="${SLIME_CI_HF_CHECKPOINT:-${MODEL_DIR}}"
  export SLIME_CI_REF_LOAD="${SLIME_CI_REF_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_LOAD="${SLIME_CI_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_PROMPT_DATA="${SLIME_CI_PROMPT_DATA:-${DATA_PATH}}"
  export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"

  local log_path="${CI_OUTPUT_DIR}/upstream-example.log"
  ray() {
    if [[ "${1:-}" == "start" && -n "${SLIME_CI_RAY_GPUS:-}" ]]; then
      local args=()
      local saw_gpus=false
      shift
      while (( $# )); do
        case "$1" in
          --num-gpus)
            args+=("$1" "${SLIME_CI_RAY_GPUS}")
            saw_gpus=true
            shift 2
            ;;
          --num-gpus=*)
            args+=("--num-gpus=${SLIME_CI_RAY_GPUS}")
            saw_gpus=true
            shift
            ;;
          *)
            args+=("$1")
            shift
            ;;
        esac
      done
      if [[ "${saw_gpus}" == false ]]; then
        args+=("--num-gpus" "${SLIME_CI_RAY_GPUS}")
      fi
      command ray start "${args[@]}"
      return
    fi

    if [[ "${1:-}" == "job" && "${2:-}" == "submit" && -n "${SLIME_CI_CUSTOM_CONFIG:-}" ]]; then
      local args=("$@")
      local index
      for index in "${!args[@]}"; do
        if [[ "${args[$index]}" == --address=* ]]; then
          args[$index]="--address=http://127.0.0.1:8265"
        elif [[ "${args[$index]}" == "--actor-num-gpus-per-node" ]]; then
          args[$((index + 1))]=4
        elif [[ "${args[$index]}" == "--colocate" && "$SLIME_CI_RAY_GPUS" == 8 ]]; then
          unset 'args[index]'
        elif [[ "${args[$index]}" == "--sglang-mem-fraction-static" ]]; then
          args[$((index + 1))]=0.30
        elif [[ "${args[$index]}" == "--hf-checkpoint" && -n "${SLIME_CI_HF_CHECKPOINT:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_HF_CHECKPOINT}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--ref-load" && -n "${SLIME_CI_REF_LOAD:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_REF_LOAD}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--load" && -n "${SLIME_CI_LOAD:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_LOAD}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--prompt-data" && -n "${SLIME_CI_PROMPT_DATA:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_PROMPT_DATA}"
          ((index += 1))
        fi
      done
      args+=(--num-gpus-per-node "$SLIME_CI_RAY_GPUS" --no-offload-train --no-offload-rollout)
      args+=("--custom-config-path" "$SLIME_CI_CUSTOM_CONFIG")
      submit_search_r1 "${args[@]}"
      return
    fi

    command ray "$@"
  }

  submit_search_r1() (
    local server_path="${CI_OUTPUT_DIR}/search-smoke-server.py"
    cat > "${server_path}" <<'PY'
from http.server import BaseHTTPRequestHandler, HTTPServer
import json


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/healthz":
            self.send_error(404)
            return
        self.send_response(200)
        self.end_headers()

    def do_POST(self):
        if self.path != "/retrieve":
            self.send_error(404)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            queries = json.loads(self.rfile.read(length))["queries"]
            if not isinstance(queries, list) or not queries or not all(
                isinstance(query, str) and query.strip() for query in queries
            ):
                raise ValueError("expected non-empty queries")
        except (ValueError, TypeError, KeyError):
            self.send_error(400)
            return
        passage = {"contents": "\"Selvara\"\nThe capital of Selvara is Lunaris."}
        body = json.dumps({"result": [[passage] for _ in queries]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
        print("Search-R1 served a rollout retrieval request", flush=True)

    def log_message(self, format, *args):
        pass


HTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
PY
    python3 "${server_path}" &
    local server_pid=$!
    trap 'kill "$server_pid" 2>/dev/null || true' EXIT
    timeout 10s bash -c 'until curl -fsS http://127.0.0.1:8000/healthz >/dev/null 2>&1; do sleep 1; done' || return
    kill -0 "$server_pid" || return
    command ray "$@"
  )
  export -f ray submit_search_r1
  if ! grep -Eq '^[[:space:]]*ray start' "${example_path}"; then
    ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "$SLIME_CI_RAY_GPUS" \
      --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265
  fi
  local status=0
  timeout --verbose --kill-after=30s 30m bash "$example_path" 2>&1 | tee "$log_path" || status=$?
  if (( status == 124 )); then
    echo 'Slime example exceeded its 30 minute execution budget' >&2
  fi
  (( status == 0 )) || return "$status"
  python - "${log_path}" <<'PY'
import re
import sys
from pathlib import Path

log = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
if not re.search(r"\bstep\s+\d+:[^\n]*['\"]train/(?:loss|grad_norm)['\"]\s*:\s*[-+]?\d", log):
    raise SystemExit("No completed training step with a numeric loss or gradient norm")
if not re.search(r"^Search-R1 served a rollout retrieval request\r?$", log, re.MULTILINE):
    raise SystemExit("The Search-R1 rollout did not call the local retrieval fixture")
print("Verified a completed training step and a Search-R1 retrieval request")
PY
)

run_strands_qwen3_8b() (
  local example_path=$1
  export RAY_AUTH_MODE=token
  command ray get-auth-token --generate >/dev/null
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  cat > "$config" <<YAML
num_rollout: 1
num_steps_per_rollout: 1
rollout_batch_size: 1
n_samples_per_prompt: 8
global_batch_size: 8
over_sampling_batch_size: 8
rollout_max_response_len: 512
eval_interval: null
save: null
save_interval: null
use_wandb: false
wandb_mode: offline
save_debug_rollout_data: null
dynamic_sampling_filter_path: null
hf_checkpoint: "${MODEL_DIR}"
ref_load: "${MODEL_TORCH_DIST:-${MODEL_DIR}}"
load: "${MODEL_TORCH_DIST:-${MODEL_DIR}}"
prompt_data: "${DATA_PATH}"
actor_num_nodes: 1
actor_num_gpus_per_node: 4
rollout_num_gpus: 4
rollout_num_gpus_per_engine: 2
YAML
  cd "${SLIME_ROOT}"
  cmp "${TARGET_ROOT}/${example_path}" "${example_path}"

  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
  export SLIME_ACCELERATOR=npu
  export WANDB_KEY=offline
  export WANDB_API_KEY=offline
  export WANDB_MODE=offline
  export RAY_OVERRIDE_RESOURCES="{\"GPU\":0,\"NPU\":4}"
  export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
  export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
  export SLIME_CI_RAY_GPUS="4"
  export SLIME_CI_CUSTOM_CONFIG="${config}"
  export SLIME_CI_HF_CHECKPOINT="${SLIME_CI_HF_CHECKPOINT:-${MODEL_DIR}}"
  export SLIME_CI_REF_LOAD="${SLIME_CI_REF_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_LOAD="${SLIME_CI_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_PROMPT_DATA="${SLIME_CI_PROMPT_DATA:-${DATA_PATH}}"
  export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"

  local log_path="${CI_OUTPUT_DIR}/upstream-example.log"
  ray() {
    if [[ "${1:-}" == "start" && -n "${SLIME_CI_RAY_GPUS:-}" ]]; then
      local args=()
      local saw_gpus=false
      shift
      while (( $# )); do
        case "$1" in
          --num-gpus)
            args+=("$1" "${SLIME_CI_RAY_GPUS}")
            saw_gpus=true
            shift 2
            ;;
          --num-gpus=*)
            args+=("--num-gpus=${SLIME_CI_RAY_GPUS}")
            saw_gpus=true
            shift
            ;;
          *)
            args+=("$1")
            shift
            ;;
        esac
      done
      if [[ "${saw_gpus}" == false ]]; then
        args+=("--num-gpus" "${SLIME_CI_RAY_GPUS}")
      fi
      command ray start "${args[@]}"
      return
    fi

    if [[ "${1:-}" == "job" && "${2:-}" == "submit" && -n "${SLIME_CI_CUSTOM_CONFIG:-}" ]]; then
      local args=("$@")
      local index
      for index in "${!args[@]}"; do
        if [[ "${args[$index]}" == --address=* ]]; then
          args[$index]="--address=http://127.0.0.1:8265"
        elif [[ "${args[$index]}" == "--hf-checkpoint" && -n "${SLIME_CI_HF_CHECKPOINT:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_HF_CHECKPOINT}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--ref-load" && -n "${SLIME_CI_REF_LOAD:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_REF_LOAD}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--load" && -n "${SLIME_CI_LOAD:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_LOAD}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--prompt-data" && -n "${SLIME_CI_PROMPT_DATA:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_PROMPT_DATA}"
          ((index += 1))
        fi
      done
      args+=("--no-offload-rollout")
      args+=("--custom-config-path" "$SLIME_CI_CUSTOM_CONFIG")
      command ray "${args[@]}"
      return
    fi

    command ray "$@"
  }
  export -f ray
  if ! grep -Eq '^[[:space:]]*ray start' "${example_path}"; then
    ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "4" \
      --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265
  fi
  local status=0
  timeout --verbose --kill-after=30s 30m bash "$example_path" 2>&1 | tee "$log_path" || status=$?
  if (( status == 124 )); then
    echo 'Slime example exceeded its 30 minute execution budget' >&2
  fi
  (( status == 0 )) || return "$status"
  python - "${log_path}" <<'PY'
import re
import sys
from pathlib import Path

log = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
if not re.search(r"\bstep\s+\d+:[^\n]*['\"]train/(?:loss|grad_norm)['\"]\s*:\s*[-+]?\d", log):
    raise SystemExit("No completed training step with a numeric loss or gradient norm")
print("Verified a completed training step with a numeric metric")
PY
)

run_qwen3_4b_mis() (
  local example_path=$1
  export RAY_AUTH_MODE=token
  command ray get-auth-token --generate >/dev/null
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  local upstream_config="${TARGET_ROOT}/${example_path%/*}/mis.yaml"
  cat > "$config" <<YAML
num_rollout: 1
num_steps_per_rollout: 1
rollout_batch_size: 1
n_samples_per_prompt: 8
global_batch_size: 8
over_sampling_batch_size: 8
rollout_max_response_len: 256
eval_interval: null
save: null
save_interval: null
use_wandb: false
wandb_mode: offline
save_debug_rollout_data: null
dynamic_sampling_filter_path: null
hf_checkpoint: "${MODEL_DIR}"
ref_load: "${MODEL_TORCH_DIST:-${MODEL_DIR}}"
load: "${MODEL_TORCH_DIST:-${MODEL_DIR}}"
prompt_data: "${DATA_PATH}"
YAML
  python - "$upstream_config" "$config" <<'PY'
import sys
from pathlib import Path

import yaml

upstream_path, config_path = map(Path, sys.argv[1:])
config = yaml.safe_load(upstream_path.read_text())
config.update(yaml.safe_load(config_path.read_text()))
config_path.write_text(yaml.safe_dump(config, sort_keys=False))
PY
  cd "${SLIME_ROOT}"
  cmp "${TARGET_ROOT}/${example_path}" "${example_path}"

  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
  export SLIME_ACCELERATOR=npu
  export WANDB_KEY=offline
  export WANDB_API_KEY=offline
  export WANDB_MODE=offline
  export SLIME_CI_RAY_GPUS="${SLIME_CI_MIS_NPUS:?MIS setup did not report the NPU count}"
  export RAY_OVERRIDE_RESOURCES="{\"GPU\":0,\"NPU\":${SLIME_CI_RAY_GPUS}}"
  export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
  export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
  export SLIME_CI_CUSTOM_CONFIG="${config}"
  export SLIME_CI_HF_CHECKPOINT="${SLIME_CI_HF_CHECKPOINT:-${MODEL_DIR}}"
  export SLIME_CI_REF_LOAD="${SLIME_CI_REF_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_LOAD="${SLIME_CI_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_PROMPT_DATA="${SLIME_CI_PROMPT_DATA:-${DATA_PATH}}"
  export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"

  local log_path="${CI_OUTPUT_DIR}/upstream-example.log"
  ray() {
    if [[ "${1:-}" == "start" && -n "${SLIME_CI_RAY_GPUS:-}" ]]; then
      local args=()
      local saw_gpus=false
      shift
      while (( $# )); do
        case "$1" in
          --num-gpus)
            args+=("$1" "${SLIME_CI_RAY_GPUS}")
            saw_gpus=true
            shift 2
            ;;
          --num-gpus=*)
            args+=("--num-gpus=${SLIME_CI_RAY_GPUS}")
            saw_gpus=true
            shift
            ;;
          *)
            args+=("$1")
            shift
            ;;
        esac
      done
      if [[ "${saw_gpus}" == false ]]; then
        args+=("--num-gpus" "${SLIME_CI_RAY_GPUS}")
      fi
      command ray start "${args[@]}"
      return
    fi

    if [[ "${1:-}" == "job" && "${2:-}" == "submit" && -n "${SLIME_CI_CUSTOM_CONFIG:-}" ]]; then
      local args=("$@")
      local index
      for index in "${!args[@]}"; do
        if [[ "${args[$index]}" == --address=* ]]; then
          args[$index]="--address=http://127.0.0.1:8265"
        elif [[ "${args[$index]}" == "--actor-num-gpus-per-node" ]]; then
          args[$((index + 1))]=4
          ((index += 1))
        elif [[ "${args[$index]}" == "--colocate" && "$SLIME_CI_RAY_GPUS" == 8 ]]; then
          unset 'args[index]'
        elif [[ "${args[$index]}" == "--custom-config-path" ]]; then
          args[$((index + 1))]="$SLIME_CI_CUSTOM_CONFIG"
          ((index += 1))
        elif [[ "${args[$index]}" == "--sglang-mem-fraction-static" ]]; then
          args[$((index + 1))]=0.30
          ((index += 1))
        elif [[ "${args[$index]}" == "--hf-checkpoint" && -n "${SLIME_CI_HF_CHECKPOINT:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_HF_CHECKPOINT}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--ref-load" && -n "${SLIME_CI_REF_LOAD:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_REF_LOAD}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--load" && -n "${SLIME_CI_LOAD:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_LOAD}"
          ((index += 1))
        elif [[ "${args[$index]}" == "--prompt-data" && -n "${SLIME_CI_PROMPT_DATA:-}" ]]; then
          args[$((index + 1))]="${SLIME_CI_PROMPT_DATA}"
          ((index += 1))
        fi
      done
      # Pass topology on the CLI before Megatron derives its parallel sizes.
      args+=(--num-gpus-per-node "$SLIME_CI_RAY_GPUS" --no-offload-train)
      if [[ "$SLIME_CI_RAY_GPUS" == 8 ]]; then
        args+=(--rollout-num-gpus 4 --no-offload-rollout)
      fi
      command ray "${args[@]}"
      return
    fi

    command ray "$@"
  }
  export -f ray
  if ! grep -Eq '^[[:space:]]*ray start' "${example_path}"; then
    ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "$SLIME_CI_RAY_GPUS" \
      --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265
  fi
  local status=0
  timeout --verbose --kill-after=30s 30m bash "$example_path" 2>&1 | tee "$log_path" || status=$?
  if (( status == 124 )); then
    echo 'Slime example exceeded its 30 minute execution budget' >&2
  fi
  (( status == 0 )) || return "$status"
  python - "${log_path}" <<'PY'
import re
import sys
from pathlib import Path

log = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
if not re.search(r"\bstep\s+\d+:[^\n]*['\"]train/(?:loss|grad_norm)['\"]\s*:\s*[-+]?\d", log):
    raise SystemExit("No completed training step with a numeric loss or gradient norm")
print("Verified a completed training step with a numeric metric")
PY
)

case "${PROFILE:-}" in
  qwen25_05b_fully_async) run_qwen25_05b_fully_async "$@" ;;
  qwen35_9b_fully_async) run_qwen35_9b_fully_async "$@" ;;
  qwen3_4b_fp8) run_qwen3_4b_fp8 "$@" ;;
  eval_multi_task) run_eval_multi_task "$@" ;;
  geo3k_vlm) run_geo3k_vlm "$@" ;;
  geo3k_vlm_multi_turn) run_geo3k_vlm_multi_turn "$@" ;;
  qwen3_30b_a3b_multi_agent) run_qwen3_30b_a3b_multi_agent "$@" ;;
  qwen3_8b_opd_megatron) run_qwen3_8b_opd_megatron "$@" ;;
  qwen3_8b_opd_sglang) run_qwen3_8b_opd_sglang "$@" ;;
  retool_qwen3_4b_rl) run_retool_qwen3_4b_rl "$@" ;;
  retool_qwen3_4b_sft) run_retool_qwen3_4b_sft "$@" ;;
  search_r1_qwen25_3b) run_search_r1_qwen25_3b "$@" ;;
  strands_qwen3_8b) run_strands_qwen3_8b "$@" ;;
  qwen3_4b_mis) run_qwen3_4b_mis "$@" ;;
  *) echo "Unknown Slime example profile: ${PROFILE:-}" >&2; exit 1 ;;
esac
