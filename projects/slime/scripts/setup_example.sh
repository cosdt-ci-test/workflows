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
  for attempt in 1 2 3 4 5; do
    if "$@"; then
      return 0
    fi
    if (( attempt < 5 )); then
      printf 'Hugging Face download failed (attempt %d/5); retrying\n' "$attempt" >&2
      sleep $(( attempt * 60 ))
    fi
  done
  return 1
}

download_slime_model() {
  local repo=$1
  local destination=$2
  if python - "$repo" "$destination" <<'PY'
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

case "${1:-}" in
  qwen25_05b_fully_async) setup_qwen25_05b_fully_async ;;
  qwen35_9b_fully_async) setup_qwen35_9b_fully_async ;;
  *) echo "Unknown Slime example profile: ${1:-}" >&2; exit 1 ;;
esac
