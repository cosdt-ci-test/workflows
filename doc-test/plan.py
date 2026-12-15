"""Resolve doc-test targets, then monitor each selected project once."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import sys
import tomllib

from swr import prefer_mirror

from doc_monitor import run_monitor

ROOT = Path(__file__).resolve().parent
SELECTION = Path("selected-docs.json")


def select(target, image="", slime_image=""):
    projects = tomllib.loads((ROOT / "targets.toml").read_text())
    selectors = {part for part in re.split(r"[,\s]+", target) if part}
    if not selectors:
        raise ValueError("Empty doc-test target")
    everything = "all" in selectors
    if slime_image and (not everything and not selectors & {"slime", "slime-docker"}) or (
        slime_image and image
    ):
        raise ValueError("Use slime_image with all, slime or slime-docker only")
    jobs = []
    docs = {}
    for name, routes in projects.items():
        for mode, route in routes.items():
            key = f"{name}-{mode}"
            if not everything and name not in selectors and key not in selectors:
                continue
            container = route["image"]
            if key == "slime-docker":
                container = slime_image or container
                if not container and key not in selectors:
                    continue
            container = image or container
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9./:@_-]+", container):
                raise ValueError(f"Missing or invalid image for {key}")
            if not (ROOT / name / "verify.py").is_file() or not route["docs"]:
                raise ValueError(f"Missing verifier or documentation for {key}")
            cards = int(route["runner"].rsplit("-", 1)[1])
            visible = route.get("visible_cards", cards)
            if not 1 <= visible <= cards:
                raise ValueError(f"Unsupported visible device count for {key}")
            urls = docs.setdefault(name, [])
            for url in route["docs"]:
                if url not in urls:
                    urls.append(url)
            jobs.append(dict(route, project=name, mode=mode, image=container, cards=cards,
                             visible_cards=visible, docs=" ".join(route["docs"])))
    if not jobs:
        raise ValueError(f"Unknown doc-test target: {target}")
    if image and (everything or len(jobs) != 1):
        raise ValueError("Select one route to override its image")
    return {"include": jobs}, docs


def monitor(item):
    name, urls = item
    out = Path("doc-results") / f"{name}.json"
    try:
        run_monitor(project=name, doc_urls=urls, out_json=out,
                    snapshot_dir=Path("doc-snapshots") / name,
                    run_id=os.environ.get("GITHUB_RUN_ID", ""))
    except Exception as exc:
        print(f"::warning::Document check failed for {name}: {exc}")
        out.write_text(json.dumps({"project": name, "overall_status": "ERROR", "error": str(exc)}))


if __name__ == "__main__":
    if sys.argv[1:] == ["--monitor"]:
        Path("doc-results").mkdir(exist_ok=True)
        docs = json.loads(SELECTION.read_text())
        with ThreadPoolExecutor(max_workers=5) as pool:
            list(pool.map(monitor, docs.items()))
    else:
        matrix, docs = select(os.environ["TARGET"], os.getenv("IMAGE", ""), os.getenv("SLIME_IMAGE", ""))
        # Explicit image inputs take precedence over automatic mirror selection.
        if not os.getenv("IMAGE"):
            routes = [job for job in matrix["include"] if not (os.getenv("SLIME_IMAGE") and job["project"] == "slime" and job["mode"] == "docker")]
            with ThreadPoolExecutor(max_workers=5) as pool:
                list(pool.map(prefer_mirror, routes))
        SELECTION.write_text(json.dumps(docs))
        print(f"Monitoring {len(docs)} projects, verifying {len(matrix['include'])} routes")
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            print("matrix=" + json.dumps(matrix), file=output)
