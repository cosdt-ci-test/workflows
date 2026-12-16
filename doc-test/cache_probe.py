"""Read-only ARC cache inventory. Never invoke model download APIs or load weights."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

CACHE = Path("/root/.cache")
# Known snapshots and converted weights from workflows run 49614943434.
MODELS = {
    "Qwen/Qwen3-8B": "b968826d9c46dd6066d109eabc6255188de91218",
    "Qwen/Qwen2.5-VL-3B-Instruct": "66285546d2b821cf421d4f5eb2576359d3770cd3",
    "Qwen/Qwen2.5-7B-Instruct": "",
    "black-forest-labs/FLUX.1-dev": "",
    "sgl-npu/DeepSeek-V4-Flash-W8A8": "",
    "kmon03f/DeepSeek-V4-Flash-KT-MXFP4-CPU-Experts": "",
}
DATASETS = ("zhuzilin/dapo-math-17k", "zhuzilin/aime-2024", "hiyouga/geometry3k",
            "AI-ModelScope/alpaca-gpt4-data-zh")
CONVERTED = "Qwen3-8B_torch_dist_a3_ac8036e43df859c436dc49aabd1a7d6efbf34811_8npu"


def mounts():
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        left, right = line.split(" - ", 1)
        root, target, flags = left.split()[3:6]
        fs, source = right.split()[:2]
        # Same source:root fingerprint as Ascend/docs probe 49735312542.
        key = hashlib.sha256(f"{source}:{root}".encode()).hexdigest()[:12]
        yield Path(target), fs, flags.split(",")[0], key, source.split("-")[0][:8] if ".sfsturbo." in source else "-"


def describe(path, table):
    resolved = path.resolve()
    target, fs, mode, key, share = max(
        (m for m in table if resolved.is_relative_to(m[0])), key=lambda m: len(m[0].parts)
    )
    space = shutil.disk_usage(target)
    return (f"| `{path}` | {'present' if path.exists() else 'absent'} | `{target}` | "
            f"{fs} {mode} | {key} | {share} | {space.free // 2**30}/{space.total // 2**30} |")


def tool_cache(command):
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=15)
        value = result.stdout.strip().splitlines()
        if result.returncode == 0 and value and value[-1].startswith("/"):
            return Path(value[-1])
    except (OSError, subprocess.TimeoutExpired):
        pass
    return None


def candidates(repo, dataset=False):
    group = "datasets" if dataset else "models"
    owner, name = repo.split("/")
    slug = f"{owner}--{name}"
    hf = CACHE / "huggingface/hub"
    ms = CACHE / "modelscope"
    for base in (hf / f"{group}--{slug}", ms / group / slug):
        snapshots = base / "snapshots"
        if snapshots.resolve().is_relative_to(CACHE) and snapshots.is_dir():
            yield from sorted(snapshots.iterdir())
    for folder in dict.fromkeys((name, name.replace(".", "___"))):
        yield ms / "hub" / group / owner / folder


def checked(path):
    # HF files can be symlinks into blobs. Never follow links out of the cache.
    real = path.resolve(strict=True)
    if not real.is_relative_to(CACHE) or not real.is_file():
        raise ValueError("unexpected file path")
    return real


def sample(path):
    real = checked(path)
    with real.open("rb", buffering=0) as stream:
        if not stream.read(1):
            raise ValueError("empty file")
    return real.stat().st_size


def inspect_model(repo, folder):
    if "MXFP4" in repo:
        sample(folder / "SHA256SUMS")
        files = list(folder.glob("dsv4_layer*_mxfp4.gguf"))
        expected = 43
    else:
        flux = repo == "black-forest-labs/FLUX.1-dev"
        sample(folder / ("model_index.json" if flux else "config.json"))
        indexes = (["transformer/diffusion_pytorch_model.safetensors.index.json",
                    "text_encoder_2/model.safetensors.index.json"] if flux else ["model.safetensors.index.json"])
        files = [folder / "vae/diffusion_pytorch_model.safetensors", folder / "text_encoder/model.safetensors"] if flux else []
        for name in indexes:
            index = checked(folder / name)
            if index.stat().st_size > 16 * 1024**2:
                raise ValueError("oversized index")
            shards = set(json.loads(index.read_bytes())["weight_map"].values())
            if not shards or len(shards) > 512:
                raise ValueError("unexpected shard count")
            files.extend(index.parent / shard for shard in shards)
        expected = len(files)
    size = sum(sample(path) for path in files)
    return f"{len(files)}/{expected} files readable, {size / 2**30:.2f} GiB"


def inventory():
    for repo, revision in MODELS.items():
        found = False
        try:
            for folder in candidates(repo):
                if not folder.resolve().is_relative_to(CACHE) or not folder.is_dir():
                    continue
                found = True
                try:
                    status = inspect_model(repo, folder)
                except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError) as exc:
                    status = f"incomplete or unreadable ({type(exc).__name__})"
                if folder.name == revision:
                    status += ", exact prior revision"
                yield f"| {repo} | {status} | `{folder.relative_to(CACHE)}` |"
        except (OSError, RuntimeError) as exc:
            yield f"| {repo} | {type(exc).__name__} | - |"
            continue
        if not found:
            yield f"| {repo} | no candidate | - |"


def main():
    table = list(mounts())
    label = os.environ["PROBE_LABEL"]
    report = [f"### Default cache · {label}", "", f"Runner `{os.getenv('RUNNER_NAME', 'unknown')}`",
              "", "| Path | Exists | Mount | Type | Mount ID | SFS prefix | Free/total GiB |",
              "|---|---|---|---|---|---|---|"]
    paths = [CACHE, Path("/tmp"), Path.home() / ".cache"]
    paths.extend(CACHE / name for name in ("pip", "uv", "huggingface/hub", "huggingface/datasets",
                                          "modelscope/hub/models", "modelscope/models", "torch-dist"))
    tools = {"pip": tool_cache([sys.executable, "-B", "-m", "pip", "cache", "dir"]),
             "uv": tool_cache(["uv", "cache", "dir"])}
    for path in dict.fromkeys(paths + [p for p in tools.values() if p]):
        try:
            report.append(describe(path, table))
        except (OSError, RuntimeError) as exc:
            report.append(f"| `{path}` | {type(exc).__name__} | - | - | - | - | - |")
    report.append("")
    for tool, path in tools.items():
        report.append(f"- {tool} cache dir: `{path or 'unavailable'}`")
    for key in ("HF_HOME", "HF_HUB_CACHE", "HF_DATASETS_CACHE", "MODELSCOPE_CACHE", "XDG_CACHE_HOME"):
        if os.getenv(key):
            report.append(f"- {key}: `{os.environ[key]}`")
    report.extend(["", "#### Weight samples under /root/.cache", "",
                   "One byte per indexed shard or GGUF file. No full hash or model load.",
                   "", "| Model | Result | Relative path |", "|---|---|---|", *inventory(),
                   "", "#### Previous doc-test files and dataset candidates", ""])
    release = CACHE / "torch-dist" / CONVERTED
    for file in [CACHE / "ktransformers-cache.json", release / "latest_checkpointed_iteration.txt",
                 release / "release/.metadata"]:
        try:
            status = f"readable ({sample(file)} bytes)"
        except (OSError, ValueError, RuntimeError) as exc:
            status = type(exc).__name__
        report.append(f"- `{file.relative_to(CACHE)}`: {status}")
    for repo in DATASETS:
        try:
            folders = [str(p.relative_to(CACHE)) for p in candidates(repo, True)
                       if p.resolve().is_relative_to(CACHE) and p.is_dir()]
            report.append(f"- {repo} (directories only): {', '.join(folders) or 'none found'}")
        except (OSError, RuntimeError) as exc:
            report.append(f"- {repo}: {type(exc).__name__}")
    text = "\n".join(report) + "\n"
    print(text)
    Path("cache-probe.md").write_text(text, encoding="utf-8")
    with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
        summary.write(text)


if __name__ == "__main__":
    main()
