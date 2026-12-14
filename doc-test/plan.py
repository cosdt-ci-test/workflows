"""Select ARC jobs before allocating any NPUs."""
import json
import os
import re
from pathlib import Path


def select(target, image=""):
    rows = json.loads(Path(__file__).with_name("projects.json").read_text())
    selection = "slime" if target == "slime-docker" else target
    jobs = []
    for row in rows:
        project = row["project"]
        route = f"{project}-{row['mode']}"
        if selection not in ("all", project, route):
            continue
        if image:
            if target in ("all", "ms-swift"):
                raise ValueError("Select one route to override its image")
            if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9./:@_-]+", image):
                raise ValueError("Invalid container image")
            row["image"] = image
        if target == "slime-docker":
            if not image:
                raise ValueError("Supply the prebuilt Slime A3 image")
            row["mode"] = "upstream-dockerfile"
        row["cards"] = int(row["runner"].rsplit("-", 1)[1])
        row.setdefault("visible_cards", row["cards"])
        if row["visible_cards"] not in (1, row["cards"]):
            raise ValueError(f"Unsupported visible device count for {project}")
        row["docs"] = " ".join(row["docs"])
        jobs.append(row)
    if not jobs:
        raise ValueError(f"Unknown target {target}")
    return {"include": jobs}


if __name__ == "__main__":
    matrix = select(os.environ["TARGET"], os.environ.get("IMAGE", ""))
    print(json.dumps(matrix, indent=2))
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        print("matrix=" + json.dumps(matrix), file=output)
