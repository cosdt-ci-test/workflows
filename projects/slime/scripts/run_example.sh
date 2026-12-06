#!/usr/bin/env bash
set -euo pipefail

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
      if [[ "${args[$index]}" == "/personal/slime/slime/train.py" ]]; then
        args[$index]="$SLIME_ROOT/train.py"
      elif [[ "${args[$index]}" == --address=* ]]; then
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
    if [[ "${SLIME_CI_DISABLE_ROLLOUT_OFFLOAD:-}" == 1 ]]; then
      args+=("--no-offload-rollout")
    fi
    args+=("--custom-config-path" "$SLIME_CI_CUSTOM_CONFIG")
    if [[ "${PROFILE:-}" == search_r1_qwen25_3b ]]; then
      submit_search_r1 "${args[@]}"
    else
      command ray "${args[@]}"
    fi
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
    ASCEND_RT_VISIBLE_DEVICES="${SLIME_CI_TEACHER_NPUS:-6,7}" command python3 "${args[@]}"
    return
  fi
  command python3 "$@"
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

hf() {
  if [[ "$*" == 'download Qwen/Qwen3.5-35B-A3B --local-dir /root/models/Qwen3.5-35B-A3B' ]]; then
    test -s /root/models/Qwen3.5-35B-A3B/config.json || return 1
    printf 'Using Qwen3.5-35B-A3B checkpoint prepared during setup\n'
  else
    command hf "$@"
  fi
}

run_with_deadline() {
  local log_path=$1
  shift
  local status=0
  timeout --verbose --kill-after=30s 30m "$@" 2>&1 | tee "$log_path" || status=$?
  if (( status == 124 || status == 137 )); then
    printf 'Slime example exceeded its 30 minute execution budget (exit %d)\n' "$status" >&2
  fi
  return "$status"
}

write_rl_smoke_config() {
  local config_path=$1
  cat > "${config_path}" <<YAML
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
}

verify_slime_run() {
  local log_path=$1
  python - "${log_path}" <<'PY'
import re
import sys
from pathlib import Path

log = Path(sys.argv[1]).read_text(encoding="utf-8", errors="replace")
if not re.search(r"\bstep\s+\d+:[^\n]*['\"]train/(?:loss|grad_norm)['\"]\s*:\s*[-+]?\d", log):
    raise SystemExit("No completed training step with a numeric loss or gradient norm")
print("Verified a completed training step with a numeric metric")
PY
}

run_slime_shell() {
  local example_path=$1
  local npu_count=$2
  local config_path=$3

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
  export RAY_OVERRIDE_RESOURCES="{\"GPU\":0,\"NPU\":${npu_count}}"
  export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
  export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
  export SLIME_CI_RAY_GPUS="${npu_count}"
  export SLIME_CI_CUSTOM_CONFIG="${config_path}"
  export SLIME_CI_HF_CHECKPOINT="${SLIME_CI_HF_CHECKPOINT:-${MODEL_DIR}}"
  export SLIME_CI_REF_LOAD="${SLIME_CI_REF_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_LOAD="${SLIME_CI_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_PROMPT_DATA="${SLIME_CI_PROMPT_DATA:-${DATA_PATH}}"
  export SLIME_CI_TEACHER_LOAD="${SLIME_CI_TEACHER_LOAD:-${TEACHER_TORCH_DIST:-}}"
  export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"

  local log_path="${CI_OUTPUT_DIR}/upstream-example.log"
  export -f ray python3 source
  if ! grep -Eq '^[[:space:]]*ray start' "${example_path}"; then
    ray start --head --node-ip-address "${MASTER_ADDR}" --num-gpus "${npu_count}" \
      --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265
  fi
  run_with_deadline "$log_path" bash "$example_path"
  verify_slime_run "${log_path}"
}

run_slime_python() {
  local example_path=$1
  local npu_count=$2
  local config_path=$3

  cd "${SLIME_ROOT}"
  cmp "${TARGET_ROOT}/${example_path}" "${example_path}"

  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
  export SLIME_ACCELERATOR=npu
  export SLIME_SCRIPT_NUM_GPUS="${npu_count}"
  export WANDB_KEY=offline
  export WANDB_API_KEY=offline
  export WANDB_MODE=offline
  export RAY_OVERRIDE_RESOURCES="{\"GPU\":0,\"NPU\":${npu_count}}"
  export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
  export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0
  export SLIME_CI_RAY_GPUS="${npu_count}"
  export SLIME_CI_CUSTOM_CONFIG="${config_path}"
  export SLIME_CI_HF_CHECKPOINT="${SLIME_CI_HF_CHECKPOINT:-${MODEL_DIR}}"
  export SLIME_CI_REF_LOAD="${SLIME_CI_REF_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_LOAD="${SLIME_CI_LOAD:-${MODEL_TORCH_DIST:-${MODEL_DIR}}}"
  export SLIME_CI_PROMPT_DATA="${SLIME_CI_PROMPT_DATA:-${DATA_PATH}}"
  export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"

  local log_path="${CI_OUTPUT_DIR}/upstream-example.log"
  export -f ray hf
  run_with_deadline "$log_path" python3 "$example_path"
  verify_slime_run "${log_path}"
}

run_qwen35_9b_fully_async() {
  local example_path=$1

  cd "${SLIME_ROOT}"
  cmp "${TARGET_ROOT}/${example_path}" "${example_path}"

  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
  export SLIME_ACCELERATOR=npu

  export NUM_GPUS=4 ACTOR_GPUS=2 ROLLOUT_GPUS=2
  export RAY_OVERRIDE_RESOURCES='{"GPU":0,"NPU":4}'
  export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
  export RAY_ACCEL_ENV_VAR_OVERRIDE_ON_ZERO=0

  local log_path="${CI_OUTPUT_DIR}/upstream-example.log"
  run_with_deadline "$log_path" bash "$example_path"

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
}

run_qwen25_05b_fully_async() {
  local example_path=$1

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
  run_with_deadline "$log_path" bash "$example_path"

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
}

run_kimi_k2_thinking_int4() {
  local example_path=$1
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  write_rl_smoke_config "${config}"
  cat >> "${config}" <<YAML
actor_num_nodes: 1
actor_num_gpus_per_node: 8
rollout_num_gpus: 8
tensor_model_parallel_size: 1
pipeline_model_parallel_size: 1
context_parallel_size: 1
expert_model_parallel_size: 8
expert_tensor_parallel_size: 1
rollout_num_gpus_per_engine: 8
sglang_ep_size: 8
attention_backend: flash
YAML
  run_slime_shell "${example_path}" 8 "${config}"
}

run_moonlight_16b_a3b_int4() {
  local example_path=$1
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  write_rl_smoke_config "${config}"
  cat >> "${config}" <<YAML
actor_num_nodes: 1
actor_num_gpus_per_node: 4
rollout_num_gpus: 4
rollout_num_gpus_per_engine: 4
YAML
  run_slime_shell "${example_path}" 4 "${config}"
}

run_qwen3_235b_a22b_int4() {
  local example_path=$1
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  write_rl_smoke_config "${config}"
  cat >> "${config}" <<YAML
actor_num_nodes: 1
actor_num_gpus_per_node: 8
rollout_num_gpus: 8
tensor_model_parallel_size: 4
pipeline_model_parallel_size: 1
context_parallel_size: 1
expert_model_parallel_size: 8
rollout_num_gpus_per_engine: 8
sglang_ep_size: 8
YAML
  run_slime_shell "${example_path}" 8 "${config}"
}

run_qwen3_30b_a3b_int4() {
  local example_path=$1
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  write_rl_smoke_config "${config}"
  cat >> "${config}" <<YAML
actor_num_nodes: 1
actor_num_gpus_per_node: 8
rollout_num_gpus: 8
rollout_num_gpus_per_engine: 1
YAML
  run_slime_shell "${example_path}" 8 "${config}"
}

run_qwen3_30b_a3b_fp8() {
  local example_path=$1
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  write_rl_smoke_config "${config}"
  cat >> "${config}" <<YAML
actor_num_nodes: 1
actor_num_gpus_per_node: 8
rollout_num_gpus: 8
rollout_num_gpus_per_engine: 8
sglang_expert_parallel_size: 8
YAML
  run_slime_shell "${example_path}" 8 "${config}"
}

run_qwen3_4b_fp8() {
  local example_path=$1
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  write_rl_smoke_config "${config}"
  cat >> "${config}" <<YAML
actor_num_nodes: 1
actor_num_gpus_per_node: 4
rollout_num_gpus: 4
tensor_model_parallel_size: 2
rollout_num_gpus_per_engine: 2
YAML
  run_slime_shell "${example_path}" 4 "${config}"
}

run_qwen25_05b_reproducibility() {
  local example_path=$1
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  write_rl_smoke_config "${config}"
  cat >> "${config}" <<YAML
actor_num_nodes: 1
actor_num_gpus_per_node: 4
rollout_num_gpus: 4
eval_prompt_data: ["gsm8k", "${EVAL_DATA_PATH}"]
YAML
  run_slime_shell "${example_path}" 4 "${config}"
}

run_coding_agent_rl() {
  local example_path=$1
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  write_rl_smoke_config "${config}"
  cat >> "${config}" <<YAML
actor_num_nodes: 1
actor_num_gpus_per_node: 8
rollout_num_gpus: 8
tensor_model_parallel_size: 2
context_parallel_size: 4
expert_model_parallel_size: 8
rollout_num_gpus_per_engine: 8
sglang_dp_size: 1
sglang_ep_size: 8
moe_enable_deepep: false
moe_token_dispatcher_type: alltoall
rollout_max_context_len: 8192
YAML
  export ACTOR_NUM_NODES=1
  export ACTOR_NUM_GPUS_PER_NODE=8
  export TP_SIZE=2 PP_SIZE=1 CP_SIZE=4 EP_SIZE=8 ETP_SIZE=1
  export ROLLOUT_TP_SIZE=8 ROLLOUT_DP_SIZE=1 ROLLOUT_EP_SIZE=8
  export MAX_CONTEXT_LEN=8192 MAX_GEN_LEN=1024
  export SWE_AGENT_TIME_BUDGET_SEC=300 SWE_EVAL_TIMEOUT_SEC=300 SWE_BOOT_CONCURRENCY=1
  run_slime_shell "${example_path}" 8 "${config}"
}

run_delta_weight_sync() {
  local example_path=$1
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  write_rl_smoke_config "${config}"
  cat >> "${config}" <<YAML
num_rollout: 2
actor_num_nodes: 1
actor_num_gpus_per_node: 4
rollout_num_gpus: 4
tensor_model_parallel_size: 2
pipeline_model_parallel_size: 1
context_parallel_size: 1
expert_model_parallel_size: 4
rollout_num_gpus_per_engine: 4
sglang_dp_size: 4
update_weight_disk_dir: "${GITHUB_WORKSPACE}/slime-assets/delta/shared"
update_weight_local_checkpoint_dir: "${GITHUB_WORKSPACE}/slime-assets/delta/local"
YAML
  mkdir -p "${GITHUB_WORKSPACE}/slime-assets/delta/shared" "${GITHUB_WORKSPACE}/slime-assets/delta/local"
  run_slime_shell "${example_path}" 8 "${config}"
}

run_eval_multi_task() {
  local example_path=$1
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  write_rl_smoke_config "${config}"
  cat >> "${config}" <<YAML
actor_num_nodes: 1
actor_num_gpus_per_node: 4
rollout_num_gpus: 4
eval_interval: 1
skip_eval_before_train: true
YAML
  export SLIME_CI_DISABLE_ROLLOUT_OFFLOAD=1
  run_slime_shell "${example_path}" 4 "${config}"
}

run_geo3k_vlm() {
  local example_path=$1
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  write_rl_smoke_config "${config}"
  cat >> "${config}" <<YAML
actor_num_nodes: 1
actor_num_gpus_per_node: 8
rollout_num_gpus: 8
rollout_num_gpus_per_engine: 8
sglang_ep_size: 8
YAML
  export SLIME_SCRIPT_NUM_GPUS=8
  run_slime_shell "${example_path}" 8 "${config}"
}

run_geo3k_vlm_multi_turn() {
  local example_path=$1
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
  run_slime_python "${example_path}" 4 "${config}"
}

run_qwen3_30b_a3b_multi_agent() {
  local example_path=$1
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  write_rl_smoke_config "${config}"
  cat >> "${config}" <<YAML
actor_num_nodes: 1
actor_num_gpus_per_node: 8
rollout_num_gpus: 8
rollout_num_gpus_per_engine: 8
YAML
  run_slime_shell "${example_path}" 8 "${config}"
}

run_qwen3_8b_opd_megatron() {
  local example_path=$1
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  write_rl_smoke_config "${config}"
  cat >> "${config}" <<YAML
actor_num_nodes: 1
actor_num_gpus_per_node: 2
rollout_num_gpus: 2
opd_teacher_load: "${MODEL_TORCH_DIST}"
YAML
  run_slime_shell "${example_path}" 4 "${config}"
}

run_qwen3_8b_opd_sglang() {
  local example_path=$1
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  write_rl_smoke_config "${config}"
  cat >> "${config}" <<YAML
actor_num_nodes: 1
actor_num_gpus_per_node: 2
rollout_num_gpus: 4
hf_checkpoint: "${STUDENT_MODEL_DIR}"
ref_load: "${STUDENT_TORCH_DIST}"
load: "${STUDENT_TORCH_DIST}"
YAML
  export SLIME_CI_HF_CHECKPOINT="${STUDENT_MODEL_DIR}"
  export SLIME_CI_REF_LOAD="${STUDENT_TORCH_DIST}"
  export SLIME_CI_LOAD="${STUDENT_TORCH_DIST}"
  export SLIME_CI_TEACHER_NPUS=6,7
  export SLIME_CI_TEACHER_TP=2
  run_slime_shell "${example_path}" 6 "${config}"
}

run_retool_qwen3_4b_rl() {
  local example_path=$1
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  write_rl_smoke_config "${config}"
  cat >> "${config}" <<YAML
actor_num_nodes: 1
actor_num_gpus_per_node: 4
rollout_num_gpus: 4
rollout_num_gpus_per_engine: 2
YAML
  export SLIME_CI_DISABLE_ROLLOUT_OFFLOAD=1
  run_slime_shell "${example_path}" 4 "${config}"
}

run_retool_qwen3_4b_sft() {
  local example_path=$1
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
  run_slime_shell "${example_path}" 4 "${config}"
}

submit_search_r1() (
  local server_path="${CI_OUTPUT_DIR}/search-smoke-server.py"
  cat > "${server_path}" <<'PY'
from http.server import BaseHTTPRequestHandler, HTTPServer
import json


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        self.rfile.read(length)
        payload = {"result": [[{"contents": "\"Smoke\"\nStub retrieval passage"}]]}
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format, *args):
        pass


HTTPServer(("127.0.0.1", 8000), Handler).serve_forever()
PY
  python3 "${server_path}" &
  local server_pid=$!
  trap 'kill "$server_pid" 2>/dev/null || true' EXIT
  timeout 10s bash -c 'until curl -fsS -X POST http://127.0.0.1:8000/retrieve -d "{}" >/dev/null 2>&1; do sleep 1; done' || return
  kill -0 "$server_pid" || return
  command ray "$@"
)

run_search_r1_qwen25_3b() {
  local example_path=$1
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  write_rl_smoke_config "${config}"
  cat >> "${config}" <<YAML
actor_num_nodes: 1
actor_num_gpus_per_node: 4
rollout_num_gpus: 4
rollout_num_gpus_per_engine: 2
rollout_max_response_len: 128
YAML
  # Start the stub at submission, after the upstream launcher stops old Python processes.
  export -f submit_search_r1
  run_slime_shell "${example_path}" 4 "${config}"
}

run_strands_qwen3_8b() {
  local example_path=$1
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  write_rl_smoke_config "${config}"
  cat >> "${config}" <<YAML
actor_num_nodes: 1
actor_num_gpus_per_node: 4
rollout_num_gpus: 4
rollout_num_gpus_per_engine: 2
rollout_max_response_len: 512
YAML
  export SLIME_CI_DISABLE_ROLLOUT_OFFLOAD=1
  run_slime_shell "${example_path}" 4 "${config}"
}

run_tau_bench_qwen3_4b() {
  local example_path=$1
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  write_rl_smoke_config "${config}"
  cat >> "${config}" <<YAML
actor_num_nodes: 1
actor_num_gpus_per_node: 2
rollout_num_gpus: 2
dynamic_sampling_filter_path: slime.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std_with_fallback
YAML
  run_slime_shell "${example_path}" 2 "${config}"
}

run_qwen3_4b_mis() {
  local example_path=$1
  local config="${CI_OUTPUT_DIR}/${PROFILE}-smoke.yaml"
  write_rl_smoke_config "${config}"
  cat >> "${config}" <<YAML
actor_num_nodes: 1
actor_num_gpus_per_node: 4
rollout_num_gpus: 4
YAML
  run_slime_shell "${example_path}" 4 "${config}"
}

case "${PROFILE:-}" in
  qwen25_05b_fully_async) run_qwen25_05b_fully_async "$@" ;;
  qwen35_9b_fully_async) run_qwen35_9b_fully_async "$@" ;;
  kimi_k2_thinking_int4) run_kimi_k2_thinking_int4 "$@" ;;
  moonlight_16b_a3b_int4) run_moonlight_16b_a3b_int4 "$@" ;;
  qwen3_235b_a22b_int4) run_qwen3_235b_a22b_int4 "$@" ;;
  qwen3_30b_a3b_int4) run_qwen3_30b_a3b_int4 "$@" ;;
  qwen3_30b_a3b_fp8) run_qwen3_30b_a3b_fp8 "$@" ;;
  qwen3_4b_fp8) run_qwen3_4b_fp8 "$@" ;;
  qwen25_05b_reproducibility) run_qwen25_05b_reproducibility "$@" ;;
  coding_agent_rl) run_coding_agent_rl "$@" ;;
  delta_weight_sync) run_delta_weight_sync "$@" ;;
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
  tau_bench_qwen3_4b) run_tau_bench_qwen3_4b "$@" ;;
  qwen3_4b_mis) run_qwen3_4b_mis "$@" ;;
  *) echo "Unknown Slime example profile: ${PROFILE:-}" >&2; exit 1 ;;
esac
