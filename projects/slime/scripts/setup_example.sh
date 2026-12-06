#!/usr/bin/env bash
set -euo pipefail

select_sgl_kernel_bundle() {
  local device_name
  device_name=$(python -c 'import torch_npu; print(torch_npu.npu.get_device_name(0))')
  case "${device_name,,}" in
    *910b*)
      kernel_platform=910b
      kernel_sha256=3a91e625fdbf5f419c811ebb720af2f298ac85743a8b7799d453fcb1b0f1daa4
      ;;
    *910_9362*|*910_9391*|*910c*)
      kernel_platform=a3
      kernel_sha256=1fec018f7842f505cdf13555a0bd948e4f5b6c8b0ef2c6a4dc800d1df8373e97
      ;;
    *)
      echo "Unsupported Ascend device for the Slime kernel bundle: $device_name" >&2
      return 1
      ;;
  esac
  printf 'Ascend device: %s, SGL kernel bundle: %s\n' "$device_name" "$kernel_platform"
}

install_ascend_runtime() {
  local ascend_commit=6ab892b2465ef2db676e683b425404e35097c292
  local ascend_root=$1
  local SLIME_ASCEND_DEPS_ROOT
  SLIME_ASCEND_DEPS_ROOT=$(dirname "$ascend_root")
  export SLIME_ASCEND_DEPS_ROOT

  apt-get update
  apt-get install -y --no-install-recommends build-essential cmake git libnuma-dev unzip wget
  mkdir -p "$SLIME_ASCEND_DEPS_ROOT"
  git init -q "$ascend_root"
  git -C "$ascend_root" remote add origin https://gitcode.com/Ascend/slime-ascend.git
  git -C "$ascend_root" fetch --depth 1 origin "$ascend_commit"
  git -C "$ascend_root" checkout --detach FETCH_HEAD
  git -C "$ascend_root" submodule update --init --recursive slime
  printf 'Slime Ascend commit: %s\n' "$(git -C "$ascend_root" rev-parse HEAD)"
  printf 'Slime Ascend baseline: %s\n' "$(git -C "$ascend_root/slime" rev-parse HEAD)"

  # Select the Dockerfile's kernel bundle after the installer has installed torch_npu.
  local ci_installer="$ascend_root/scripts/quick_install_ci.sh"
  sed -e '/^wget .*sgl-kernel-npu-.*-a3-aarch64[.]zip /i select_sgl_kernel_bundle' \
    -e 's/-a3-aarch64[.]zip/-${kernel_platform}-aarch64.zip/' \
    -e 's/sgl-kernel-npu-a3[.]zip/sgl-kernel-npu-${kernel_platform}.zip/g' \
    -e 's/1fec018f7842f505cdf13555a0bd948e4f5b6c8b0ef2c6a4dc800d1df8373e97/${kernel_sha256}/' \
    -e 's|https://obs-memfabric-hybrid[.]obs[.]cn-north-4[.]myhuaweicloud[.]com/[^[:space:]]*/memfabric_hybrid-1[.]2[.]1-[^[:space:]]*[.]whl|memfabric-hybrid==1.2.1|' \
    -e 's/^git checkout 2b8529f94c3fd10497bf772bdc5b448b7ed4659a$/git checkout cb43bfcd033686c9ad90765db337bf4866c7460d/' \
    -e 's/^pip uninstall triton triton_ascend -y$/pip uninstall -y triton triton-ascend opencv-python/' \
    -e '/^source \/usr\/local\/Ascend\/ascend-toolkit\/set_env[.]sh$/i set +u' \
    -e '/^source \/usr\/local\/Ascend\/nnal\/atb\/set_env[.]sh$/a set -u' \
    -e '/^cd slime\/$/a sed -i '\''/^sunabako>=0[.]1[.]2$/d'\'' requirements.txt' \
    -e '/^cd slime\/$/,$s/^pip install -e [.]$/pip install -e . pyarrow==25.0.1/' \
    "$ascend_root/scripts/quick_install.sh" > "$ci_installer"
  (
    export -f select_sgl_kernel_bundle
    GIT_COMMITTER_NAME='Slime examples CI' GIT_COMMITTER_EMAIL='slime-ci@users.noreply.github.com' \
      bash "$ci_installer"
  )
}

download_from_hf() {
  local attempt
  for attempt in 1 2; do
    if timeout --kill-after=15s 12m "$@"; then
      return 0
    fi
    if (( attempt < 2 )); then
      printf 'Hugging Face download failed (attempt %d/2); retrying\n' "$attempt" >&2
      sleep 15
    fi
  done
  return 1
}

download_slime_model() {
  local repo=$1
  local destination=$2
  printf 'Downloading %s from ModelScope\n' "$repo"
  if timeout --kill-after=15s 30m python - "$repo" "$destination" <<'PY'
import sys
from modelscope import snapshot_download

snapshot_download(model_id=sys.argv[1], local_dir=sys.argv[2])
PY
  then
    return 0
  fi
  printf 'ModelScope download failed for %s; falling back to Hugging Face\n' "$repo" >&2
  download_from_hf hf download "$repo" --local-dir "$destination"
}

download_slime_dataset() {
  local repo=$1
  local destination=$2
  printf 'Downloading %s from ModelScope\n' "$repo"
  if timeout --kill-after=15s 30m python - "$repo" "$destination" <<'PY'
import sys
from modelscope import snapshot_download

snapshot_download(sys.argv[1], repo_type="dataset", local_dir=sys.argv[2])
PY
  then
    return 0
  fi
  printf 'ModelScope dataset download failed for %s; falling back to Hugging Face\n' "$repo" >&2
  download_from_hf hf download --repo-type dataset "$repo" --local-dir "$destination"
}

record_slime_env() {
  local key
  local value
  local entry
  for entry in "$@"; do
    key=${entry%%=*}
    value=${entry#*=}
    printf -v "$key" '%s' "$value"
    export "$key"
    printf '%s=%s\n' "$key" "$value" >> "$GITHUB_ENV"
  done
}

setup_slime_runtime() {
  local min_npus=$1
  local deps_root=/workspace
  local ascend_root="$deps_root/slime-ascend"
  local slime_root="$ascend_root/slime"

  case "$EXAMPLE_PATH" in
    *.sh) bash -n "$TARGET_ROOT/$EXAMPLE_PATH" ;;
    *.py) python -m py_compile "$TARGET_ROOT/$EXAMPLE_PATH" ;;
  esac
  printf 'Upstream example commit: %s\n' "$(git -C "$TARGET_ROOT" rev-parse HEAD)"
  install_ascend_runtime "$ascend_root"

  ln -sfnT "$slime_root" /root/slime
  ln -sfnT "$deps_root/Megatron-LM" /root/Megatron-LM
  local site_packages
  site_packages=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
  printf '%s\n' "$deps_root/Megatron-Bridge/src" > "$site_packages/slime_examples.pth"

  mkdir -p "$slime_root/examples" "$slime_root/scripts"
  cp -a "$TARGET_ROOT/examples/." "$slime_root/examples/"
  cp -a "$TARGET_ROOT/scripts/." "$slime_root/scripts/"

  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
  export SLIME_ACCELERATOR=npu
  export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
  export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050

  npu_count=$(python - <<'PY'
import torch
import torch_npu

print(torch.npu.device_count())
PY
  )
  if (( npu_count < min_npus )); then
    printf 'Expected at least %d visible Ascend NPUs, found %d\n' "$min_npus" "$npu_count" >&2
    return 1
  fi
  printf 'Visible Ascend NPUs: %d\n' "$npu_count"

  export SLIME_ROOT="$slime_root"
  record_slime_env \
    "SLIME_ROOT=$slime_root" \
    "HCCL_HOST_SOCKET_PORT_RANGE=$HCCL_HOST_SOCKET_PORT_RANGE" \
    "HCCL_NPU_SOCKET_PORT_RANGE=$HCCL_NPU_SOCKET_PORT_RANGE"
}

prepare_slime_model() {
  local repo=$1
  local model_config=$2
  local asset_name=$3
  local model_dir="$GITHUB_WORKSPACE/slime-assets/models/$asset_name"

  mkdir -p "$GITHUB_WORKSPACE/slime-assets/models"
  bash -n "$TARGET_ROOT/$model_config"
  download_slime_model "$repo" "$model_dir"
  cd "$SLIME_ROOT"
  unset MODEL_ARGS
  # shellcheck source=/dev/null
  source "$SLIME_ROOT/$model_config"
  torchrun --standalone --nproc-per-node 1 tools/convert_hf_to_torch_dist.py \
    "${MODEL_ARGS[@]}" --hf-checkpoint "$model_dir" --save "${model_dir}_torch_dist"
  test -s "${model_dir}_torch_dist/latest_checkpointed_iteration.txt"

  record_slime_env \
    "MODEL_DIR=$model_dir" \
    "MODEL_TORCH_DIST=${model_dir}_torch_dist"
}

prepare_jsonl_smoke_data() {
  local repo=$1
  local source_name=$2
  local destination=$3
  local rows=${4:-64}
  local env_name=${5:-DATA_PATH}
  local dataset_dir
  mkdir -p "$GITHUB_WORKSPACE/slime-assets"
  dataset_dir=$(mktemp -d "$GITHUB_WORKSPACE/slime-assets/data.XXXXXX")

  download_slime_dataset "$repo" "$dataset_dir"
  local source
  source=$(find "$dataset_dir" -type f -name "$source_name" -print -quit)
  if [[ -z "$source" ]]; then
    rm -rf "$dataset_dir"
    mkdir -p "$dataset_dir"
    download_from_hf hf download --repo-type dataset "$repo" --local-dir "$dataset_dir"
    source=$(find "$dataset_dir" -type f -name "$source_name" -print -quit)
  fi
  if [[ -z "$source" ]]; then
    printf 'Dataset file %s was not found under %s\n' "$source_name" "$dataset_dir" >&2
    return 1
  fi
  mkdir -p "$(dirname "$destination")"
  head -n "$rows" "$source" > "$destination"
  test -s "$destination"
  record_slime_env "$env_name=$destination"
}

prepare_parquet_smoke_data() {
  local repo=$1
  local source_name=$2
  local destination=$3
  local rows=${4:-16}
  local env_name=${5:-DATA_PATH}
  local dataset_dir
  mkdir -p "$GITHUB_WORKSPACE/slime-assets"
  dataset_dir=$(mktemp -d "$GITHUB_WORKSPACE/slime-assets/data.XXXXXX")

  download_slime_dataset "$repo" "$dataset_dir"
  local source
  source=$(find "$dataset_dir" -type f -name "$source_name" -print -quit)
  if [[ -z "$source" ]]; then
    rm -rf "$dataset_dir"
    mkdir -p "$dataset_dir"
    download_from_hf hf download --repo-type dataset "$repo" --local-dir "$dataset_dir"
    source=$(find "$dataset_dir" -type f -name "$source_name" -print -quit)
  fi
  if [[ -z "$source" ]]; then
    printf 'Dataset file %s was not found under %s\n' "$source_name" "$dataset_dir" >&2
    return 1
  fi
  mkdir -p "$(dirname "$destination")"
  python - "$source" "$destination" "$rows" <<'PY'
import sys

import pyarrow.parquet as pq

table = pq.read_table(sys.argv[1]).slice(0, int(sys.argv[3]))
pq.write_table(table, sys.argv[2])
PY
  test -s "$destination"
  record_slime_env "$env_name=$destination"
}

prepare_parquet_from_file() {
  local source=$1
  local destination=$2
  local rows=$3
  local env_name=$4
  mkdir -p "$(dirname "$destination")"
  python - "$source" "$destination" "$rows" <<'PY'
import sys

import pyarrow.parquet as pq

table = pq.read_table(sys.argv[1]).slice(0, int(sys.argv[3]))
pq.write_table(table, sys.argv[2])
PY
  test -s "$destination"
  record_slime_env "$env_name=$destination"
}

setup_qwen35_9b_fully_async() {
  local deps_root=/workspace
  local ascend_root="$deps_root/slime-ascend"
  local slime_root="$ascend_root/slime"
  local model_config=scripts/models/qwen3.5-9B.sh
  local model_dir="$GITHUB_WORKSPACE/slime-assets/Qwen3.5-9B"
  local dataset_dir="$GITHUB_WORKSPACE/slime-assets/dapo-math-17k"
  local data_path="$dataset_dir/dapo-math-17k.jsonl"

  bash -n "$TARGET_ROOT/$EXAMPLE_PATH"
  bash -n "$TARGET_ROOT/$model_config"
  printf 'Upstream example commit: %s\n' "$(git -C "$TARGET_ROOT" rev-parse HEAD)"
  install_ascend_runtime "$ascend_root"

  # The original launcher sets its own PYTHONPATH and expects Megatron here.
  ln -sT "$deps_root/Megatron-LM" /root/Megatron-LM
  local site_packages
  site_packages=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
  printf '%s\n' "$deps_root/Megatron-Bridge/src" > "$site_packages/slime_fully_async.pth"

  cd "$slime_root"
  # Preserve the relative layout used by the upstream launcher.
  install -D -m 644 "$TARGET_ROOT/$EXAMPLE_PATH" "$EXAMPLE_PATH"
  install -D -m 644 "$TARGET_ROOT/$model_config" "$model_config"
  sha256sum "$EXAMPLE_PATH" "$model_config"

  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
  export SLIME_ACCELERATOR=npu
  export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
  export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050
  python - <<'PY'
import torch
import torch_npu

count = torch.npu.device_count()
if count < 4:
    raise SystemExit(f"Expected at least 4 visible Ascend NPUs, found {count}")
print(f"Visible Ascend NPUs: {count}")
PY

  # Qwen3.5 GatedDeltaNet imports ShortConvolution from flash-linear-attention.
  python -m pip install -q --no-deps \
    --extra-index-url "${PIP_EXTRA_INDEX_URL:-https://repo.huaweicloud.com/ascend/repos/pypi}" \
    triton-ascend==3.2.2
  python -m pip install -q pybind11 psutil einops
  python -m pip install -q --no-deps \
    "flash-linear-attention @ git+https://github.com/fla-org/flash-linear-attention.git@e52dbc0ea19d3a40d7ab7f9eed855d2b473994d2"
  python - <<'PY'
import torch
import triton
from fla.modules import FusedRMSNormGated, ShortConvolution  # noqa: F401
from fla.ops.gated_delta_rule import (  # noqa: F401
    chunk_gated_delta_rule,
    fused_recurrent_gated_delta_rule,
)

print(f"Qwen3.5 FLA stack: triton {triton.__version__}, torch {torch.__version__}")
PY

  download_slime_model Qwen/Qwen3.5-9B "$model_dir"
  download_from_hf hf download --repo-type dataset zhuzilin/dapo-math-17k dapo-math-17k.jsonl --local-dir "$dataset_dir"
  # shellcheck source=/dev/null
  source "$model_config"
  torchrun --standalone --nproc-per-node 1 tools/convert_hf_to_torch_dist.py \
    "${MODEL_ARGS[@]}" --hf-checkpoint "$model_dir" --save "${model_dir}_torch_dist"
  test -s "${model_dir}_torch_dist/latest_checkpointed_iteration.txt"

  {
    printf 'SLIME_ROOT=%s\n' "$slime_root"
    printf 'MODEL_DIR=%s\n' "$model_dir"
    printf 'DATA_PATH=%s\n' "$data_path"
    printf 'HCCL_HOST_SOCKET_PORT_RANGE=%s\n' "$HCCL_HOST_SOCKET_PORT_RANGE"
    printf 'HCCL_NPU_SOCKET_PORT_RANGE=%s\n' "$HCCL_NPU_SOCKET_PORT_RANGE"
  } >> "$GITHUB_ENV"
}

setup_qwen25_05b_fully_async() {
  local deps_root=/workspace
  local ascend_root="$deps_root/slime-ascend"
  local slime_root="$ascend_root/slime"
  local model_config=scripts/models/qwen2.5-0.5B.sh
  local model_dir="$GITHUB_WORKSPACE/slime-assets/Qwen2.5-0.5B-Instruct"
  local dataset_dir="$GITHUB_WORKSPACE/slime-assets/dapo-math-17k"
  local data_path="$dataset_dir/dapo-math-17k.jsonl"

  bash -n "$TARGET_ROOT/$EXAMPLE_PATH"
  bash -n "$TARGET_ROOT/$model_config"
  printf 'Upstream example commit: %s\n' "$(git -C "$TARGET_ROOT" rev-parse HEAD)"
  install_ascend_runtime "$ascend_root"

  # The original launcher sets its own PYTHONPATH and expects Megatron here.
  ln -sT "$deps_root/Megatron-LM" /root/Megatron-LM
  local site_packages
  site_packages=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
  printf '%s\n' "$deps_root/Megatron-Bridge/src" > "$site_packages/slime_fully_async.pth"

  cd "$slime_root"
  # Preserve the relative layout used by the upstream launcher.
  install -D -m 644 "$TARGET_ROOT/$EXAMPLE_PATH" "$EXAMPLE_PATH"
  install -D -m 644 "$TARGET_ROOT/$model_config" "$model_config"
  sha256sum "$EXAMPLE_PATH" "$model_config"

  set +u
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
  export SLIME_ACCELERATOR=npu
  export HCCL_HOST_SOCKET_PORT_RANGE=60000-60050
  export HCCL_NPU_SOCKET_PORT_RANGE=61000-61050
  python - <<'PY'
import torch
import torch_npu

count = torch.npu.device_count()
if count < 4:
    raise SystemExit(f"Expected at least 4 visible Ascend NPUs, found {count}")
print(f"Visible Ascend NPUs: {count}")
PY

  download_slime_model Qwen/Qwen2.5-0.5B-Instruct "$model_dir"
  download_from_hf hf download --repo-type dataset zhuzilin/dapo-math-17k dapo-math-17k.jsonl --local-dir "$dataset_dir"
  # shellcheck source=/dev/null
  source "$model_config"
  torchrun --standalone --nproc-per-node 1 tools/convert_hf_to_torch_dist.py \
    "${MODEL_ARGS[@]}" --hf-checkpoint "$model_dir" --save "${model_dir}_torch_dist"
  test -s "${model_dir}_torch_dist/latest_checkpointed_iteration.txt"

  {
    printf 'SLIME_ROOT=%s\n' "$slime_root"
    printf 'MODEL_DIR=%s\n' "$model_dir"
    printf 'DATA_PATH=%s\n' "$data_path"
    printf 'HCCL_HOST_SOCKET_PORT_RANGE=%s\n' "$HCCL_HOST_SOCKET_PORT_RANGE"
    printf 'HCCL_NPU_SOCKET_PORT_RANGE=%s\n' "$HCCL_NPU_SOCKET_PORT_RANGE"
  } >> "$GITHUB_ENV"
}

prepare_dapo_smoke() {
  prepare_jsonl_smoke_data \
    zhuzilin/dapo-math-17k dapo-math-17k.jsonl \
    "$GITHUB_WORKSPACE/slime-assets/data/dapo-math-17k.smoke.jsonl" 64 DATA_PATH
  mkdir -p /root/dapo-math-17k
  ln -sfnT "$DATA_PATH" /root/dapo-math-17k/dapo-math-17k.jsonl
  ln -sfnT "$DATA_PATH" /root/dapo-math-17k.jsonl
}

prepare_aime_smoke() {
  prepare_jsonl_smoke_data \
    zhuzilin/aime-2024 aime-2024.jsonl \
    "$GITHUB_WORKSPACE/slime-assets/data/aime-2024.smoke.jsonl" 16 EVAL_DATA_PATH
  mkdir -p /root/aime-2024 /root/data
  ln -sfnT "$EVAL_DATA_PATH" /root/aime-2024/aime-2024.jsonl
  ln -sfnT "$EVAL_DATA_PATH" /root/aime-2024.jsonl
  ln -sfnT "$EVAL_DATA_PATH" /root/data/aime-2024.jsonl
}

install_qwen35_fla_runtime() {
  python -m pip install -q --no-deps \
    --extra-index-url "${PIP_EXTRA_INDEX_URL:-https://repo.huaweicloud.com/ascend/repos/pypi}" \
    triton-ascend==3.2.2
  python -m pip install -q pybind11 psutil einops
  python -m pip install -q --no-deps \
    "flash-linear-attention @ git+https://github.com/fla-org/flash-linear-attention.git@e52dbc0ea19d3a40d7ab7f9eed855d2b473994d2"
  python -c 'from fla.modules import FusedRMSNormGated, ShortConvolution'
}

setup_kimi_k2_thinking_int4() {
  setup_slime_runtime 8
  python -m pip install -q xxhash zstandard
  prepare_slime_model moonshotai/Kimi-K2-Thinking scripts/models/kimi-k2-thinking.sh Kimi-K2-Thinking
  prepare_dapo_smoke
  prepare_aime_smoke
}

setup_moonlight_16b_a3b_int4() {
  setup_slime_runtime 4
  python -m pip install -q xxhash zstandard
  prepare_slime_model moonshotai/Moonlight-16B-A3B-Instruct scripts/models/moonlight.sh Moonlight-16B-A3B-Instruct
  prepare_dapo_smoke
  prepare_aime_smoke
}

setup_qwen3_235b_a22b_int4() {
  setup_slime_runtime 8
  python -m pip install -q xxhash zstandard
  prepare_slime_model Qwen/Qwen3-235B-A22B-Instruct-2507 scripts/models/qwen3-235B-A22B.sh Qwen3-235B-A22B
  prepare_dapo_smoke
  prepare_aime_smoke
}

setup_qwen3_30b_a3b_int4() {
  setup_slime_runtime 8
  python -m pip install -q xxhash zstandard
  prepare_slime_model Qwen/Qwen3-30B-A3B-Instruct-2507 scripts/models/qwen3-30B-A3B.sh Qwen3-30B-A3B
  prepare_dapo_smoke
  prepare_aime_smoke
}

setup_qwen3_30b_a3b_fp8() {
  setup_slime_runtime 8
  prepare_slime_model Qwen/Qwen3-30B-A3B-FP8 scripts/models/qwen3-30B-A3B.sh Qwen3-30B-A3B-FP8
  prepare_dapo_smoke
  prepare_aime_smoke
}

setup_qwen3_4b_fp8() {
  setup_slime_runtime 4
  prepare_slime_model Qwen/Qwen3-4B-FP8 scripts/models/qwen3-4B.sh Qwen3-4B-FP8
  prepare_dapo_smoke
  prepare_aime_smoke
}

setup_qwen25_05b_reproducibility() {
  setup_slime_runtime 4
  prepare_slime_model Qwen/Qwen2.5-0.5B-Instruct scripts/models/qwen2.5-0.5B.sh Qwen2.5-0.5B-Instruct
  prepare_parquet_smoke_data openai/gsm8k 'train*.parquet' \
    "$GITHUB_WORKSPACE/slime-assets/data/gsm8k-train.smoke.parquet" 32 DATA_PATH
  prepare_parquet_smoke_data openai/gsm8k 'test*.parquet' \
    "$GITHUB_WORKSPACE/slime-assets/data/gsm8k-test.smoke.parquet" 8 EVAL_DATA_PATH
  mkdir -p /root/gsm8k
  ln -sfnT "$DATA_PATH" /root/gsm8k/train.parquet
  ln -sfnT "$EVAL_DATA_PATH" /root/gsm8k/test.parquet
}

setup_coding_agent_rl() {
  if [[ -z ${E2B_API_KEY:-} || -z ${SLIME_AGENT_NODE_TARBALL:-} || -z ${SLIME_AGENT_CC_TARBALL:-} ]]; then
    printf 'Coding Agent RL requires E2B_API_KEY, SLIME_AGENT_NODE_TARBALL and SLIME_AGENT_CC_TARBALL\n' >&2
    return 1
  fi
  setup_slime_runtime 8
  install_qwen35_fla_runtime
  prepare_slime_model Qwen/Qwen3.6-35B-A3B scripts/models/qwen3.5-35B-A3B.sh Qwen3.6-35B-A3B
  prepare_dapo_smoke
}

setup_delta_weight_sync() {
  setup_slime_runtime 8
  python -m pip install -q xxhash zstandard
  prepare_slime_model zai-org/GLM-4.7-Flash scripts/models/glm4.7-30B-A3B.sh GLM-4.7-Flash
  prepare_dapo_smoke
}

setup_eval_multi_task() {
  setup_slime_runtime 4
  prepare_slime_model Qwen/Qwen3-4B scripts/models/qwen3-4B.sh Qwen3-4B
  prepare_dapo_smoke
  prepare_jsonl_smoke_data zhuzilin/aime-2024 aime-2024.jsonl \
    /root/aime-2024/aime-2024.jsonl 1 EVAL_AIME_PATH
  prepare_jsonl_smoke_data zyzshishui0627/gpqa_diamond gpqa_eval.jsonl \
    /root/gpqa/gpqa_eval.jsonl 1 EVAL_GPQA_PATH
  prepare_jsonl_smoke_data zyzshishui0627/IFBench IFBench_eval.jsonl \
    /root/ifbench/IFBench_eval.jsonl 1 EVAL_IFBENCH_PATH
}

setup_geo3k_vlm() {
  setup_slime_runtime 8
  install_qwen35_fla_runtime
  python -m pip install -q -U transformers
  local model_dir="$GITHUB_WORKSPACE/slime-assets/models/Qwen3.5-35B-A3B"
  local data_dir=/root/datasets/geo3k_imgurl
  download_slime_model Qwen/Qwen3.5-35B-A3B "$model_dir"
  mkdir -p /root/models /root/datasets
  ln -sfnT "$model_dir" /root/models/Qwen3.5-35B-A3B
  download_slime_dataset chenhegu/geo3k_imgurl "$data_dir"
  prepare_parquet_from_file "$(find "$data_dir" -type f -name 'train*.parquet' -print -quit)" \
    "$GITHUB_WORKSPACE/slime-assets/data/geo3k-train.smoke.parquet" 2 DATA_PATH
  prepare_parquet_from_file "$(find "$data_dir" -type f -name 'test*.parquet' -print -quit)" \
    "$GITHUB_WORKSPACE/slime-assets/data/geo3k-test.smoke.parquet" 1 EVAL_DATA_PATH
  ln -sfnT "$DATA_PATH" "$data_dir/train.parquet"
  ln -sfnT "$EVAL_DATA_PATH" "$data_dir/test.parquet"
  record_slime_env MODEL_DIR="$model_dir"
}

setup_geo3k_vlm_multi_turn() {
  setup_slime_runtime 4
  install_qwen35_fla_runtime
  python -m pip install -q -U transformers
  local model_dir="$GITHUB_WORKSPACE/slime-assets/models/Qwen3.5-35B-A3B"
  local data_dir=/root/datasets/geo3k_imgurl_processed
  download_slime_model Qwen/Qwen3.5-35B-A3B "$model_dir"
  mkdir -p /root/models /root/datasets
  ln -sfnT "$model_dir" /root/models/Qwen3.5-35B-A3B
  download_slime_dataset VeraIsHere/geo3k_imgurl_processed "$data_dir"
  prepare_parquet_from_file "$(find "$data_dir" -type f -name 'train*.parquet' -print -quit)" \
    "$GITHUB_WORKSPACE/slime-assets/data/geo3k-multi-turn.smoke.parquet" 2 DATA_PATH
  ln -sfnT "$DATA_PATH" "$data_dir/train.parquet"
  record_slime_env MODEL_DIR="$model_dir"
}

setup_qwen3_30b_a3b_multi_agent() {
  setup_slime_runtime 8
  prepare_slime_model Qwen/Qwen3-30B-A3B-Instruct-2507 scripts/models/qwen3-30B-A3B.sh Qwen3-30B-A3B
  prepare_dapo_smoke
}

setup_qwen3_8b_opd_megatron() {
  setup_slime_runtime 4
  prepare_slime_model Qwen/Qwen3-8B scripts/models/qwen3-8B.sh Qwen3-8B
  record_slime_env TEACHER_TORCH_DIST="$MODEL_TORCH_DIST"
  prepare_dapo_smoke
}

setup_qwen3_8b_opd_sglang() {
  setup_slime_runtime 8
  prepare_slime_model Qwen/Qwen3-8B scripts/models/qwen3-8B.sh Qwen3-8B
  record_slime_env STUDENT_MODEL_DIR="$MODEL_DIR" STUDENT_TORCH_DIST="$MODEL_TORCH_DIST"
  local teacher_model_dir="$GITHUB_WORKSPACE/slime-assets/models/Qwen3-32B"
  download_slime_model Qwen/Qwen3-32B "$teacher_model_dir"
  record_slime_env TEACHER_MODEL_DIR="$teacher_model_dir"
  prepare_dapo_smoke
}

setup_retool_qwen3_4b_rl() {
  setup_slime_runtime 4
  python -m pip install -q -r "$SLIME_ROOT/examples/retool/requirements.txt"
  prepare_slime_model Qwen/Qwen3-4B-Instruct-2507 scripts/models/qwen3-4B.sh Qwen3-4B-Instruct-2507
  prepare_dapo_smoke
  prepare_aime_smoke
}

setup_retool_qwen3_4b_sft() {
  setup_slime_runtime 4
  prepare_slime_model Qwen/Qwen3-4B-Instruct-2507 scripts/models/qwen3-4B.sh Qwen3-4B-Instruct-2507
  local device_name
  device_name=$(python -c 'import torch_npu; print(torch_npu.npu.get_device_name(0))')
  if [[ "${device_name,,}" == *910b* ]]; then
    record_slime_env RETOOL_SFT_TP=2
  fi
  mkdir -p "$SLIME_ROOT/data/retool"
  python - "$SLIME_ROOT/data/retool/ReTool-SFT.smoke.parquet" <<'PY'
import sys
from datasets import load_dataset

dataset = load_dataset("JoeYing/ReTool-SFT", split="train[:8]")
dataset.to_parquet(sys.argv[1])
PY
  record_slime_env DATA_PATH="$SLIME_ROOT/data/retool/ReTool-SFT.smoke.parquet"
}

setup_search_r1_qwen25_3b() {
  setup_slime_runtime 4
  python -m pip install -q chardet
  # The JSONL fixture does not need the upstream dataset conversion stack.
  python -c 'import torch_npu'
  prepare_slime_model Qwen/Qwen2.5-3B scripts/models/qwen2.5-3B.sh Qwen2.5-3B
  mkdir -p "$GITHUB_WORKSPACE/slime-assets/data"
  python - "$GITHUB_WORKSPACE/slime-assets/data/search-r1.smoke.jsonl" <<'PY'
import json
import sys

row = {
    "prompt": "Answer the question and put the final answer in <answer></answer>: what is 1 + 1?",
    "reward_model": {"ground_truth": "2"},
}
with open(sys.argv[1], "w", encoding="utf-8") as handle:
    handle.write(json.dumps(row) + "\n")
PY
  record_slime_env DATA_PATH="$GITHUB_WORKSPACE/slime-assets/data/search-r1.smoke.jsonl"
}

setup_strands_qwen3_8b() {
  setup_slime_runtime 4
  python -m pip install -q "strands-sglang==0.4.2"
  prepare_slime_model Qwen/Qwen3-8B scripts/models/qwen3-8B.sh Qwen3-8B
  prepare_dapo_smoke
  prepare_aime_smoke
}

setup_tau_bench_qwen3_4b() {
  if [[ -z ${GEMINI_API_KEY:-} ]]; then
    printf 'Tau-bench requires GEMINI_API_KEY for its user simulator\n' >&2
    return 1
  fi
  setup_slime_runtime 2
  local tau_root=/workspace/tau-bench
  git clone --depth 1 --branch feature/litellm-retry https://github.com/JD-ETH/tau-bench.git "$tau_root"
  python -m pip install -q -e "$tau_root" --no-deps
  prepare_slime_model Qwen/Qwen3-4B-Instruct-2507 scripts/models/qwen3-4B-Instruct-2507.sh Qwen3-4B-Instruct-2507
  python "$SLIME_ROOT/examples/tau-bench/tau1_mock.py" --local_dir "$GITHUB_WORKSPACE/slime-assets/tau-bench"
  mkdir -p /root/tau-bench
  ln -sfnT "$GITHUB_WORKSPACE/slime-assets/tau-bench/retail_train_tasks.jsonl" /root/tau-bench/retail_train_tasks.jsonl
  ln -sfnT "$GITHUB_WORKSPACE/slime-assets/tau-bench/retail_dev_tasks.jsonl" /root/tau-bench/retail_dev_tasks.jsonl
  record_slime_env DATA_PATH="$GITHUB_WORKSPACE/slime-assets/tau-bench/retail_train_tasks.jsonl" \
    EVAL_DATA_PATH="$GITHUB_WORKSPACE/slime-assets/tau-bench/retail_dev_tasks.jsonl"
}

setup_qwen3_4b_mis() {
  setup_slime_runtime 4
  prepare_slime_model Qwen/Qwen3-4B scripts/models/qwen3-4B.sh Qwen3-4B
  prepare_dapo_smoke
}

case "${1:-}" in
  qwen25_05b_fully_async) setup_qwen25_05b_fully_async ;;
  qwen35_9b_fully_async) setup_qwen35_9b_fully_async ;;
  kimi_k2_thinking_int4) setup_kimi_k2_thinking_int4 ;;
  moonlight_16b_a3b_int4) setup_moonlight_16b_a3b_int4 ;;
  qwen3_235b_a22b_int4) setup_qwen3_235b_a22b_int4 ;;
  qwen3_30b_a3b_int4) setup_qwen3_30b_a3b_int4 ;;
  qwen3_30b_a3b_fp8) setup_qwen3_30b_a3b_fp8 ;;
  qwen3_4b_fp8) setup_qwen3_4b_fp8 ;;
  qwen25_05b_reproducibility) setup_qwen25_05b_reproducibility ;;
  coding_agent_rl) setup_coding_agent_rl ;;
  delta_weight_sync) setup_delta_weight_sync ;;
  eval_multi_task) setup_eval_multi_task ;;
  geo3k_vlm) setup_geo3k_vlm ;;
  geo3k_vlm_multi_turn) setup_geo3k_vlm_multi_turn ;;
  qwen3_30b_a3b_multi_agent) setup_qwen3_30b_a3b_multi_agent ;;
  qwen3_8b_opd_megatron) setup_qwen3_8b_opd_megatron ;;
  qwen3_8b_opd_sglang) setup_qwen3_8b_opd_sglang ;;
  retool_qwen3_4b_rl) setup_retool_qwen3_4b_rl ;;
  retool_qwen3_4b_sft) setup_retool_qwen3_4b_sft ;;
  search_r1_qwen25_3b) setup_search_r1_qwen25_3b ;;
  strands_qwen3_8b) setup_strands_qwen3_8b ;;
  tau_bench_qwen3_4b) setup_tau_bench_qwen3_4b ;;
  qwen3_4b_mis) setup_qwen3_4b_mis ;;
  *) echo "Unknown Slime example profile: ${1:-}" >&2; exit 1 ;;
esac
