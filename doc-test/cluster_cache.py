"""Read ARC's preloaded assets without letting download clients manage shared directories."""
import json
from pathlib import Path

ROOT = Path("/root/.cache")


def candidates(repo, dataset):
    category = "datasets" if dataset else "models"
    owner, name = repo.split("/")
    key = f"{owner}--{name}"
    for base in (ROOT / "huggingface/hub" / f"{category}--{key}",
                 ROOT / "modelscope" / category / key):
        snapshots = base / "snapshots"
        if snapshots.resolve().is_relative_to(ROOT) and snapshots.is_dir():
            yield from sorted(snapshots.iterdir())
    for folder in dict.fromkeys((name, name.replace(".", "___"))):
        yield ROOT / "modelscope/hub" / category / owner / folder


def readable(path, root=None):
    real = path.resolve(strict=True)
    if not real.is_relative_to(root or ROOT) or not real.is_file():
        raise ValueError(f"Invalid cache path: {path}")
    with real.open("rb") as stream:
        if not stream.read(1):
            raise ValueError(f"Empty file: {path}")
    return real


def check_weights(folder, index_name="model.safetensors.index.json", *, root=None):
    index = folder / index_name
    shards = set(json.loads(readable(index, root).read_bytes())["weight_map"].values())
    if not shards:
        raise ValueError(f"Empty weight index: {index}")
    for shard in shards:
        readable(index.parent / shard, root)


def check_model(folder):
    for name in ("config.json", "tokenizer_config.json", "tokenizer.json"):
        json.loads(readable(folder / name).read_bytes())
    check_weights(folder)


def lookup(repo, validate=check_model, *, dataset=False):
    try:
        for folder in candidates(repo, dataset):
            try:
                if not folder.resolve().is_relative_to(ROOT) or not folder.is_dir():
                    continue
                validate(folder)
            except (OSError, RuntimeError, ValueError, TypeError, KeyError, AttributeError) as exc:
                print(f"Skipping incomplete cluster cache {folder}: {exc}", flush=True)
                continue
            print(f"Cluster cache hit: {repo} -> {folder}", flush=True)
            return folder
    except (OSError, RuntimeError) as exc:
        print(f"Cannot inspect cache for {repo}: {exc}", flush=True)
    print(f"Cluster cache miss: {repo}", flush=True)
    return None
