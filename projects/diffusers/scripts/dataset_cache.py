"""Read standard Hub snapshots and stage small offline inputs for this job."""

import io
import json
import os
import tarfile
import tempfile
from contextlib import contextmanager
from pathlib import Path

VIDEO = "Wild-Heart/Disney-VideoGeneration-Dataset"
LCM = "laion/conceptual-captions-12m-webdataset"
# Only retain columns actually consumed by the examples. PickAScore uses validation.
TABLES = {
    "lambdalabs/naruto-blip-captions": "image text",
    "hf-internal-testing/dummy_image_text_data": "image text",
    "hf-internal-testing/dummy_image_class_data": "image",
    "hf-internal-testing/fill10": "image conditioning_image text",
    "fusing/instructpix2pix-1000-samples": "input_image edited_image edit_prompt",
    "instruction-tuning-sd/cartoonization": "original_image cartoonized_image edit_prompt",
    "kashif/pickascore": "jpg_0 jpg_1 label_0 caption",
    "linoyts/3d_icon": "image prompt",
    "uoft-cs/cifar10": "img label",
    "Salesforce/wikitext": "text",
}
SOURCES = (*TABLES, VIDEO, LCM)


def split(repo):
    return "validation" if repo == "kashif/pickascore" else "train"


def check(repo, folder):
    """Validate the staged inputs before the offline training step."""
    try:
        if repo == VIDEO:
            videos = (folder / "videos.txt").read_text().splitlines()
            prompts = (folder / "prompt.txt").read_text().splitlines()
            if (
                len(videos) < 2
                or len(videos) != len(prompts)
                or any(not (folder / v).stat().st_size for v in videos)
            ):
                raise ValueError("invalid video list")
        elif repo == LCM:
            with tarfile.open(folder / "00000.tar") as tar:
                if len(tar.getmembers()) < 6:
                    raise ValueError("empty shard")
        else:
            import pyarrow.parquet as pq

            table = pq.ParquetFile(folder / f"{split(repo)}.parquet")
            missing = set(TABLES[repo].split()) - set(table.schema_arrow.names)
            # SDXL ControlNet selects range(4) before preprocessing.
            min_rows = 4 if repo == "hf-internal-testing/fill10" else 2
            if missing or table.metadata.num_rows < min_rows:
                raise ValueError(f"missing columns {missing} or insufficient rows")
    except (OSError, ValueError, tarfile.TarError) as exc:
        raise RuntimeError(f"{repo} missing or invalid at {folder}: {exc}") from exc


def prepare_table(repo, folder, snapshot):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets import Dataset, Image, load_dataset

    columns = TABLES[repo].split()
    if repo == "linoyts/3d_icon":
        images = load_dataset(
            "imagefolder", data_dir=str(snapshot), split="train", streaming=True
        )
        rows = [
            {"image": row["image"].convert("RGB"), "prompt": row["prompt"]}
            for row in images.take(8)
        ]
        sample = Dataset.from_list(rows)
    else:
        # Read one local batch without a background scanner at interpreter exit.
        path = next(
            p for p in snapshot.glob(pattern(repo)) if p.is_file() and p.stat().st_size
        )
        with pq.ParquetFile(path) as source:
            batch = next(
                source.iter_batches(
                    batch_size=64 if repo == "Salesforce/wikitext" else 8,
                    use_threads=False,
                )
            )
        sample = Dataset(pa.Table.from_batches([batch])).select_columns(columns)
        # Raw Hub shards can lack the image feature declared in the dataset card.
        for name in columns:
            if name == "img" or name.endswith("image"):
                sample = sample.cast_column(name, Image())
        if repo == "Salesforce/wikitext":
            sample = sample.filter(lambda row: bool(row["text"].strip())).select(
                range(8)
            )
    sample.to_parquet(folder / f"{split(repo)}.parquet")


def pattern(repo):
    if repo == "kashif/pickascore":
        return "validation*.parquet"
    if repo == "Salesforce/wikitext":
        return "wikitext-2-raw-v1/train-00000*.parquet"
    return "**/train-00000*.parquet"


def prepare_video(folder, snapshot):
    from huggingface_hub import hf_hub_download

    def fetch(name):
        if Path(name).is_absolute() or ".." in Path(name).parts:
            raise ValueError(f"Invalid video path: {name}")
        if snapshot and (snapshot / name).is_file():
            return snapshot / name
        return Path(hf_hub_download(VIDEO, name, repo_type="dataset"))

    names = fetch("videos.txt").read_text().splitlines()[:4]
    captions = fetch("prompt.txt").read_text().splitlines()[:4]
    for i, name in enumerate(names):
        (folder / f"{i}.mp4").write_bytes(fetch(name.strip()).read_bytes())
    (folder / "videos.txt").write_text("".join(f"{i}.mp4\n" for i in range(len(names))))
    (folder / "prompt.txt").write_text("\n".join(captions) + "\n")


@contextmanager
def lcm_source(snapshot):
    if snapshot:
        with (snapshot / "data/00000.tar").open("rb") as src:
            yield src
        return
    # Avoid downloading the full 1 GB shard just to extract eight records.
    import requests

    url = f"https://www.modelscope.cn/datasets/{LCM}/resolve/master/data/00000.tar"
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        yield response.raw


def prepare_lcm(folder, snapshot):
    from PIL import Image

    # ResampledShards loops over this local tar. Keep only samples passing SDXL's size filter.
    with lcm_source(snapshot) as raw, tarfile.open(folder / "00000.tar", "w") as out:
        sample = {}
        previous = None
        count = 0
        with tarfile.open(fileobj=raw, mode="r|*") as src:
            for member in src:
                key, _, ext = member.name.rpartition(".")
                if key != previous:
                    sample = {}
                    previous = key
                if not member.isfile() or ext not in ("jpg", "txt", "json"):
                    continue
                sample[ext] = src.extractfile(member).read()
                if len(sample) != 3:
                    continue
                meta = json.loads(sample["json"])
                with Image.open(io.BytesIO(sample["jpg"])) as image:
                    w, h = image.size
                    image.verify()
                w = int(meta.get("width") or w)
                h = int(meta.get("height") or h)
                if min(w, h) < 700 or (meta.get("pwatermark") or 0) > 0.5:
                    continue
                meta.update(width=w, height=h)
                sample["json"] = json.dumps(meta).encode()
                for suffix, data in sample.items():
                    info = tarfile.TarInfo(f"{count:06d}.{suffix}")
                    info.size = len(data)
                    out.addfile(info, io.BytesIO(data))
                count += 1
                if count == 8:
                    break
        if count < 2:
            raise ValueError("not enough eligible LCM samples")


def source(repo, snapshots):
    from huggingface_hub import snapshot_download

    if repo == VIDEO:
        patterns = ["videos.txt", "prompt.txt"]
    elif repo == LCM:
        patterns = ["data/00000.tar"]
    elif repo == "linoyts/3d_icon":
        patterns = ["metadata.jsonl", "*.jpg"]
    else:
        patterns = [pattern(repo)]
    for root in snapshots:
        if all(
            any(p.is_file() and p.stat().st_size for p in root.glob(glob))
            for glob in patterns
        ):
            print(f"Using cached dataset: {root}", flush=True)
            return root
    if repo in (VIDEO, LCM):
        return None
    print(f"Downloading {repo} into the Hugging Face Hub cache", flush=True)
    return Path(snapshot_download(repo, repo_type="dataset", allow_patterns=patterns))


def prepare(args, snapshots):
    prefix = "${DIFFUSERS_DATASETS}/"
    needed = {
        arg.split(prefix, 1)[1].removesuffix("/00000.tar")
        for arg in args
        if prefix in arg
    }
    if not needed:
        return None
    # Only derived files live in the job workspace. SDK caches retain their native layout.
    root = Path(tempfile.mkdtemp(prefix="example-", dir=os.environ["GITHUB_WORKSPACE"]))
    for repo in sorted(needed):
        if repo not in SOURCES:
            raise ValueError(f"Unknown dataset: {repo}")
        folder = root / repo
        folder.mkdir(parents=True)
        snapshot = source(repo, snapshots(repo))
        if repo == VIDEO:
            prepare_video(folder, snapshot)
        elif repo == LCM:
            prepare_lcm(folder, snapshot)
        else:
            prepare_table(repo, folder, snapshot)
        check(repo, folder)
    return root
