"""Select doc-test routes once, then monitor each selected project once."""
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
    if slime_image and (target not in ("all", "slime") or image):
        raise ValueError("Use slime_image with all or slime only")
    jobs = []
    docs = {}
    for name, config in projects.items():
        for route, default in config["routes"].items():
            if target not in ("all", name, f"{name}-{route}"):
                continue
            docker = name == "slime" and route == "docker"
            if docker and target != "slime-docker" and not slime_image:
                continue
            container = image or (slime_image if docker else "") or default
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9./:@_-]+", container):
                raise ValueError(f"Missing or invalid image for {name}-{route}")
            if not (ROOT / name / "verify.py").is_file() or not config["docs"]:
                raise ValueError(f"Missing verifier or documentation for {name}")
            cards = int(config["runner"].rsplit("-", 1)[1])
            visible = config.get("visible_cards", cards)
            if visible not in (1, cards):
                raise ValueError(f"Unsupported visible device count for {name}")
            docs[name] = config["docs"]
            jobs.append(dict(project=name, mode="upstream-dockerfile" if docker else route,
                             runner=config["runner"], timeout=config["timeout"], image=container,
                             cards=cards, visible_cards=visible, docs=" ".join(docs[name])))
    if not jobs:
        raise ValueError(f"Unknown doc-test target: {target}")
    if image and (target == "all" or len(jobs) != 1):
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
            routes = [job for job in matrix["include"] if job["mode"] != "upstream-dockerfile"]
            with ThreadPoolExecutor(max_workers=5) as pool:
                list(pool.map(prefer_mirror, routes))
        SELECTION.write_text(json.dumps(docs))
        print(f"Monitoring {len(docs)} projects, verifying {len(matrix['include'])} routes")
        with open(os.environ["GITHUB_OUTPUT"], "a") as output:
            print("matrix=" + json.dumps(matrix), file=output)
