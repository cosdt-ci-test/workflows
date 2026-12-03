#!/usr/bin/env bash
set -euo pipefail

if [[ ${1:-} != slime_fully_async ]]; then
  echo "Unknown Slime example profile: ${1:-}" >&2
  exit 1
fi

# Use the official quick installer with the Slime Ascend A2 Dockerfile's kernel package.
ascend_commit=6ab892b2465ef2db676e683b425404e35097c292
export SLIME_ASCEND_DEPS_ROOT=/workspace
ascend_root="$SLIME_ASCEND_DEPS_ROOT/slime-ascend"
slime_root="$ascend_root/slime"
model_config=scripts/models/qwen2.5-0.5B.sh
model_dir="$GITHUB_WORKSPACE/slime-assets/Qwen2.5-0.5B-Instruct"
dataset_dir="$GITHUB_WORKSPACE/slime-assets/dapo-math-17k"

# Check the selected upstream example and its model configuration before installing.
bash -n "$TARGET_ROOT/$EXAMPLE_PATH"
bash -n "$TARGET_ROOT/$model_config"

apt-get update
apt-get install -y --no-install-recommends build-essential cmake git libnuma-dev unzip wget
mkdir -p "$SLIME_ASCEND_DEPS_ROOT"
git init -q "$ascend_root"
git -C "$ascend_root" remote add origin https://gitcode.com/Ascend/slime-ascend.git
git -C "$ascend_root" fetch --depth 1 origin "$ascend_commit"
git -C "$ascend_root" checkout --detach FETCH_HEAD
git -C "$ascend_root" submodule update --init --recursive slime
printf 'Upstream example commit: %s\n' "$(git -C "$TARGET_ROOT" rev-parse HEAD)"
printf 'Slime Ascend commit: %s\n' "$(git -C "$ascend_root" rev-parse HEAD)"
printf 'Slime Ascend baseline: %s\n' "$(git -C "$slime_root" rev-parse HEAD)"

# Match the A2 Dockerfile's 910B archive, checksum, and Sunabako exclusion.
ci_installer="$ascend_root/scripts/quick_install_ci.sh"
sed -e 's/-a3-aarch64[.]zip/-910b-aarch64.zip/g' \
  -e 's/sgl-kernel-npu-a3[.]zip/sgl-kernel-npu-910b.zip/g' \
  -e 's/1fec018f7842f505cdf13555a0bd948e4f5b6c8b0ef2c6a4dc800d1df8373e97/3a91e625fdbf5f419c811ebb720af2f298ac85743a8b7799d453fcb1b0f1daa4/' \
  -e '/^cd slime\/$/a sed -i '\''/^sunabako>=0[.]1[.]2$/d'\'' requirements.txt' \
  "$ascend_root/scripts/quick_install.sh" > "$ci_installer"
# The installer uses git am when preparing its dependency checkouts.
GIT_COMMITTER_NAME='Slime examples CI' GIT_COMMITTER_EMAIL='slime-ci@users.noreply.github.com' \
  bash "$ci_installer"

# The original launcher sets its own PYTHONPATH and expects Megatron here.
ln -sT "$SLIME_ASCEND_DEPS_ROOT/Megatron-LM" /root/Megatron-LM
site_packages=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
printf '%s\n' "$SLIME_ASCEND_DEPS_ROOT/Megatron-Bridge/src" > "$site_packages/slime_ascend_ci.pth"

# Preserve the source layout the upstream launcher uses to find its model arguments.
install -D -m 644 "$TARGET_ROOT/$EXAMPLE_PATH" "$slime_root/$EXAMPLE_PATH"
install -D -m 644 "$TARGET_ROOT/$model_config" "$slime_root/$model_config"
sha256sum "$slime_root/$EXAMPLE_PATH" "$slime_root/$model_config"

set +u
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
set -u
export SLIME_ACCELERATOR=npu

hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir "$model_dir"
hf download --repo-type dataset zhuzilin/dapo-math-17k dapo-math-17k.jsonl --local-dir "$dataset_dir"
cd "$slime_root"
# shellcheck source=/dev/null
source "$model_config"
torchrun --standalone --nproc-per-node 1 tools/convert_hf_to_torch_dist.py \
  "${MODEL_ARGS[@]}" --hf-checkpoint "$model_dir" --save "${model_dir}_torch_dist"
test -s "${model_dir}_torch_dist/latest_checkpointed_iteration.txt"

{
  printf 'SLIME_ROOT=%s\n' "$slime_root"
  printf 'MODEL_DIR=%s\n' "$model_dir"
  printf 'DATA_PATH=%s/dapo-math-17k.jsonl\n' "$dataset_dir"
} >> "$GITHUB_ENV"
