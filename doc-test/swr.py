"""Resolve public ARM64 mirrors before ARC creates its job containers."""
import json
from urllib.request import Request, urlopen

REGISTRY = "swr.cn-north-4.myhuaweicloud.com"
NAMESPACE = "lltiaor"


def mirror(image):
    return f"{REGISTRY}/{NAMESPACE}/{image.rsplit('/', 1)[-1]}"


def available(image):
    repo, tag = image.split("/", 1)[1].rsplit(":", 1)
    base = f"https://{REGISTRY}"
    auth = f"{base}/swr/auth/v2/registry/auth/?service=dockyard&scope=repository:{repo}:pull"
    with urlopen(auth, timeout=8) as response:
        token = json.load(response)["token"]

    def fetch(path):
        req = Request(f"{base}/v2/{repo}/{path}", headers={
            "Accept": "application/vnd.oci.image.index.v1+json, application/vnd.oci.image.manifest.v1+json, "
                      "application/vnd.docker.distribution.manifest.list.v2+json, "
                      "application/vnd.docker.distribution.manifest.v2+json",
        })
        req.add_unredirected_header("Authorization", f"Bearer {token}")
        with urlopen(req, timeout=8) as response:
            return json.load(response)

    manifest = fetch(f"manifests/{tag}")
    if "manifests" in manifest:
        platforms = [entry.get("platform", {}) for entry in manifest["manifests"]]
    else:
        platforms = [fetch("blobs/" + manifest["config"]["digest"])]
    return any(p.get("os") == "linux" and p.get("architecture") == "arm64" for p in platforms)


def prefer_mirror(job):
    candidate = mirror(job["image"])
    if candidate == job["image"]:
        print(f"{job['project']} ({job['mode']}): {candidate}")
        return
    try:
        if available(candidate):
            job["image"] = candidate
        else:
            print(f"No linux/arm64 image at {candidate}")
    except (OSError, KeyError, ValueError) as error:
        print(f"Mirror unavailable: {candidate} ({error})")
    print(f"{job['project']} ({job['mode']}): {job['image']}")


