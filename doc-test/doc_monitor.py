#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Monitor upstream documentation changes via rolling GitHub Actions snapshot artifacts."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import zipfile

USER_AGENT = "ttfhw-doc-monitor/1.0"
DEFAULT_API_URL = "https://api.github.com"
STATUS_PRIORITY = {"CHANGED": 4, "ERROR": 3, "INIT": 2, "UNCHANGED": 1}
STATUS_BADGE = {
    "INIT": "🆕 INIT",
    "UNCHANGED": "✅ UNCHANGED",
    "CHANGED": "⚠️ CHANGED",
    "ERROR": "❌ ERROR",
}


def _emit_warning(message: str) -> None:
    """Emit a GitHub Actions workflow warning line to stdout."""
    clean = message.replace("\r", " ").replace("\n", " ").strip()
    print(f"::warning::{clean}", flush=True)


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 Z format (Python 3.10+ compatible)."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso_dt(value: str) -> datetime:
    """Parse ISO-8601 timestamp string into timezone-aware UTC datetime."""
    text = (value or "").strip()
    if not text:
        return datetime.min.replace(tzinfo=timezone.utc)
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return datetime.min.replace(tzinfo=timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _is_github_host(url: str) -> bool:
    """Return True only for github.com and *.github.com hosts."""
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    return host == "github.com" or host.endswith(".github.com")


class _AuthStrippingRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization header when redirecting to non-github.com hosts or downgrading scheme."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new_req is None:
            return None
        old_scheme = urllib.parse.urlsplit(req.full_url).scheme.lower()
        new_scheme = urllib.parse.urlsplit(newurl).scheme.lower()
        keep_auth = _is_github_host(newurl) and not (old_scheme == "https" and new_scheme != "https")
        if not keep_auth:
            for hdr_map in (new_req.headers, new_req.unredirected_hdrs):
                for key in list(hdr_map.keys()):
                    if key.lower() == "authorization":
                        del hdr_map[key]
        return new_req


def _build_opener() -> urllib.request.OpenerDirector:
    """Build a urllib opener that strips Authorization on cross-host redirects."""
    return urllib.request.build_opener(_AuthStrippingRedirectHandler())


def parse_doc_urls(cli_urls: list[str] | None, env_url: str = "") -> list[str]:
    """Split one or more URL inputs on whitespace/commas/newlines and deduplicate in order."""
    if cli_urls and any(item.strip() for item in cli_urls):
        raw_items = cli_urls
    elif env_url and env_url.strip():
        raw_items = [env_url]
    else:
        return []

    seen: set[str] = set()
    urls: list[str] = []
    for item in raw_items:
        for token in re.split(r"[\s,]+", item.strip()):
            if token and token not in seen:
                seen.add(token)
                urls.append(token)
    return urls


def to_raw_url(doc_url: str) -> str:
    """Convert GitHub/Gitee/GitCode blob URLs to raw download URLs and strip #fragment."""
    cleaned = doc_url.strip()
    parts = urllib.parse.urlsplit(cleaned)
    host = (parts.hostname or "").lower()
    scheme = parts.scheme or "https"
    segments = [seg for seg in (parts.path or "").split("/") if seg]

    if host in ("github.com", "www.github.com") and len(segments) >= 5 and segments[2] == "blob":
        raw_path = "/" + "/".join([segments[0], segments[1], *segments[3:]])
        return urllib.parse.urlunsplit((scheme, "raw.githubusercontent.com", raw_path, "", ""))

    if host in ("gitcode.com", "www.gitcode.com", "gitcode.net", "www.gitcode.net"):
        # Keep browser links in reports and fetch the file from the content host.
        if len(segments) >= 5 and segments[2] == "blob":
            raw_path = "/" + "/".join([segments[0], segments[1], "raw", *segments[3:]])
            return urllib.parse.urlunsplit((scheme, "raw.gitcode.com", raw_path, "", ""))

    if host in ("gitee.com", "www.gitee.com"):
        if len(segments) >= 5 and segments[2] == "blob":
            raw_path = "/" + "/".join([segments[0], segments[1], "raw", *segments[3:]])
            return urllib.parse.urlunsplit((scheme, parts.netloc, raw_path, "", ""))
        if len(segments) >= 6 and segments[2] == "-" and segments[3] == "blob":
            raw_path = "/" + "/".join([segments[0], segments[1], "-", "raw", *segments[4:]])
            return urllib.parse.urlunsplit((scheme, parts.netloc, raw_path, "", ""))

    return urllib.parse.urlunsplit((parts.scheme, parts.netloc, parts.path, parts.query, ""))


def _gitcode_raw_fallback(url: str, timeout: int = 30) -> bytes | None:
    """Read a GitCode document via git if its HTTP endpoint rejects the request."""
    parts = urllib.parse.urlsplit(url)
    if parts.netloc not in ("raw.gitcode.com", "www.raw.gitcode.com"):
        return None
    segments = [seg for seg in parts.path.split("/") if seg]
    if len(segments) < 5 or segments[2] != "raw":
        return None
    owner, repo, ref = segments[0], segments[1], segments[3]
    path = "/".join(segments[4:])

    with tempfile.TemporaryDirectory() as workdir:
        clone = subprocess.run(
            ["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", "--branch", ref,
             f"https://gitcode.com/{owner}/{repo}.git", workdir],
            capture_output=True, text=True, timeout=max(timeout, 60),
        )
        if clone.returncode:
            print(f"::warning::git fallback clone failed for {owner}/{repo}: {clone.stderr.strip()[:200]}")
            return None
        show = subprocess.run(
            ["git", "-C", workdir, "show", f"HEAD:{path}"],
            capture_output=True, timeout=max(timeout, 60),
        )
        if show.returncode:
            print(f"::warning::git fallback could not read {ref}:{path}")
            return None
        return show.stdout


def _http_get_bytes(url: str, headers: dict[str, str] | None = None, timeout: int = 30) -> bytes:
    """Perform an HTTP GET request using the auth-stripping redirect opener."""
    req_headers = {"User-Agent": USER_AGENT}
    if headers:
        req_headers.update(headers)
    req = urllib.request.Request(url, headers=req_headers, method="GET")
    opener = _build_opener()
    with opener.open(req, timeout=timeout) as resp:
        return resp.read()


def _select_prior_artifact(artifacts: list[dict], artifact_name: str, current_run_id: str) -> dict | None:
    """Pick newest non-expired artifact matching name and not from current_run_id."""
    candidates: list[dict] = []
    for item in artifacts:
        if not isinstance(item, dict):
            continue
        if item.get("name", artifact_name) != artifact_name:
            continue
        if bool(item.get("expired")):
            continue
        wf_run = item.get("workflow_run") or {}
        art_run_id = wf_run.get("id")
        if current_run_id and art_run_id is not None and str(art_run_id) == str(current_run_id):
            continue
        if not item.get("archive_download_url"):
            continue
        candidates.append(item)

    if not candidates:
        return None
    return max(
        candidates,
        key=lambda a: (_parse_iso_dt(str(a.get("created_at", ""))), int(a.get("id") or 0)),
    )


def _is_safe_rel_path(rel_path: str) -> bool:
    """Verify a zip/snapshot relative path has no traversal or absolute components."""
    if not rel_path or rel_path.startswith(("/", "\\")):
        return False
    if re.match(r"^[A-Za-z]:", rel_path):
        return False
    parts = Path(rel_path.replace("\\", "/")).parts
    return all(part not in ("", ".", "..") for part in parts)


def _extract_snapshot_from_zip(zip_bytes: bytes) -> tuple[dict | None, dict[str, bytes]]:
    """Extract snapshot.json and referenced snapshot files from an artifact zip."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        names = [n for n in zf.namelist() if not n.endswith("/")]
        snap_member = None
        if "snapshot.json" in names:
            snap_member = "snapshot.json"
        else:
            nested = sorted((n for n in names if n.endswith("/snapshot.json")), key=len)
            if nested:
                snap_member = nested[0]

        if snap_member is None:
            return None, {}

        prefix = snap_member[: -len("snapshot.json")]
        raw_snap = zf.read(snap_member).decode("utf-8")
        snapshot_data = json.loads(raw_snap)
        if not isinstance(snapshot_data, dict):
            return None, {}

        files: dict[str, bytes] = {}
        docs_map = snapshot_data.get("docs")
        if isinstance(docs_map, dict):
            name_set = set(names)
            for entry in docs_map.values():
                if not isinstance(entry, dict):
                    continue
                rel_file = str(entry.get("file", "")).replace("\\", "/")
                if not _is_safe_rel_path(rel_file):
                    continue
                candidate = prefix + rel_file
                if candidate in name_set:
                    files[rel_file] = zf.read(candidate)
                elif rel_file in name_set:
                    files[rel_file] = zf.read(rel_file)
        return snapshot_data, files


def _fetch_prior_snapshot(
    api_url: str,
    repo: str,
    run_id: str,
    token: str,
    artifact_name: str,
    snapshot_dir: Path,
    timeout: int = 30,
) -> tuple[dict | None, dict[str, bytes]]:
    """Load prior snapshot from GitHub Actions artifacts, or local snapshot_dir when unconfigured."""
    if repo and token:
        query = urllib.parse.urlencode({"name": artifact_name, "per_page": "30"})
        list_url = f"{api_url.rstrip('/')}/repos/{repo}/actions/artifacts?{query}"
        api_headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        try:
            payload_bytes = _http_get_bytes(list_url, headers=api_headers, timeout=timeout)
            payload = json.loads(payload_bytes.decode("utf-8"))
            artifacts = payload.get("artifacts", []) if isinstance(payload, dict) else []
            chosen = _select_prior_artifact(artifacts, artifact_name, run_id)
            if chosen is None:
                return None, {}
            zip_bytes = _http_get_bytes(str(chosen["archive_download_url"]), headers=api_headers, timeout=timeout)
            return _extract_snapshot_from_zip(zip_bytes)
        except (
            urllib.error.URLError,
            urllib.error.HTTPError,
            TimeoutError,
            OSError,
            json.JSONDecodeError,
            zipfile.BadZipFile,
            UnicodeDecodeError,
            ValueError,
        ) as exc:
            _emit_warning(f"[doc-monitor] Failed to load prior artifact {artifact_name}: {exc}")
            return None, {}

    local_snap = snapshot_dir / "snapshot.json"
    if local_snap.is_file():
        try:
            snapshot_data = json.loads(local_snap.read_text(encoding="utf-8"))
            if not isinstance(snapshot_data, dict):
                return None, {}
            files: dict[str, bytes] = {}
            docs_map = snapshot_data.get("docs")
            if isinstance(docs_map, dict):
                base_resolved = snapshot_dir.resolve()
                for entry in docs_map.values():
                    if not isinstance(entry, dict):
                        continue
                    rel_file = str(entry.get("file", "")).replace("\\", "/")
                    if not _is_safe_rel_path(rel_file):
                        continue
                    target = (snapshot_dir / rel_file).resolve()
                    if base_resolved in target.parents and target.is_file():
                        files[rel_file] = target.read_bytes()
            return snapshot_data, files
        except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            _emit_warning(f"[doc-monitor] Failed to read local snapshot {local_snap}: {exc}")
    return None, {}


def _snapshot_rel_filename(doc_url: str) -> str:
    """Create a deterministic, collision-free relative file path inside snapshot_dir."""
    parts = urllib.parse.urlsplit(doc_url)
    basename = Path(parts.path).name or "doc.txt"
    safe_base = re.sub(r"[^A-Za-z0-9._-]+", "_", basename).strip("._") or "doc.txt"
    tag = hashlib.sha256(doc_url.encode("utf-8")).hexdigest()[:8]
    return f"{tag}-{safe_base}"


def _write_text_lf(path: Path, text: str) -> None:
    """Write UTF-8 text using explicit LF line endings across all platforms."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def _write_snapshot_file(snapshot_dir: Path, rel_path: str, content: bytes) -> None:
    """Safely write a file inside snapshot_dir using a verified relative path."""
    if not _is_safe_rel_path(rel_path):
        raise ValueError(f"Unsafe snapshot relative path: {rel_path}")
    base_resolved = snapshot_dir.resolve()
    target = (snapshot_dir / rel_path).resolve()
    if base_resolved not in target.parents:
        raise ValueError(f"Snapshot path escapes snapshot_dir: {rel_path}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(content)


def _overall_status(doc_results: list[dict]) -> str:
    """Compute overall status with priority CHANGED > ERROR > INIT > UNCHANGED."""
    if not doc_results:
        return "ERROR"
    best = max(doc_results, key=lambda d: STATUS_PRIORITY.get(d.get("status", "UNCHANGED"), 0))
    return str(best.get("status", "UNCHANGED"))


def _escape_md_cell(text: str) -> str:
    """Escape characters that could break Markdown table structure."""
    return str(text).replace("\r", " ").replace("\n", " ").replace("|", "\\|").strip()


def _format_doc_link(doc_url: str) -> str:
    """Render a concise clickable Markdown link for a documentation URL."""
    parts = urllib.parse.urlsplit(doc_url)
    label = Path(parts.path).name or doc_url
    return f"[{_escape_md_cell(label)}]({_escape_md_cell(doc_url)})"


def format_summary_markdown(project: str, doc_results: list[dict]) -> str:
    """Format concise Markdown table showing ONLY project, doc link, and change status."""
    lines = [
        f"### 📄 上游文档监控（{_escape_md_cell(project or 'unknown')}）",
        "",
        "| 项目 | 上游文档 | 变更状态 |",
        "|---|---|---|",
    ]
    if not doc_results:
        lines.append(f"| {_escape_md_cell(project or '-')} | - | {STATUS_BADGE['ERROR']} |")
    else:
        for item in doc_results:
            status = str(item.get("status", "ERROR"))
            badge = STATUS_BADGE.get(status, _escape_md_cell(status))
            link = _format_doc_link(str(item.get("doc_url", "")))
            lines.append(f"| {_escape_md_cell(project or '-')} | {link} | {badge} |")
    return "\n".join(lines) + "\n"


def _append_summary(markdown: str, summary_out: str) -> None:
    """Append concise summary markdown to --summary-out and $GITHUB_STEP_SUMMARY (without duplicates)."""
    targets: list[Path] = []
    seen_resolved: set[Path] = set()

    for raw_path in (summary_out, os.environ.get("GITHUB_STEP_SUMMARY", "")):
        if not raw_path:
            continue
        path = Path(raw_path)
        resolved = path.resolve()
        if resolved in seen_resolved:
            continue
        seen_resolved.add(resolved)
        targets.append(path)

    for target in targets:
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(markdown)


def run_monitor(
    *,
    project: str,
    doc_urls: list[str],
    out_json: Path,
    snapshot_dir: Path,
    summary_out: str = "",
    repo: str = "",
    run_id: str = "",
    token: str = "",
    artifact_prefix: str = "doc-snapshot-",
    api_url: str = DEFAULT_API_URL,
    timeout: int = 30,
) -> dict:
    """Execute doc monitoring, write out_json and snapshot_dir, and append summary."""
    checked_at = _utc_now_iso()
    artifact_name = f"{artifact_prefix}{project}"

    prior_snapshot, prior_files = _fetch_prior_snapshot(
        api_url=api_url,
        repo=repo,
        run_id=run_id,
        token=token,
        artifact_name=artifact_name,
        snapshot_dir=snapshot_dir,
        timeout=timeout,
    )
    prior_run_id = str(prior_snapshot.get("run_id", "")) if isinstance(prior_snapshot, dict) else ""
    prior_docs = prior_snapshot.get("docs", {}) if isinstance(prior_snapshot, dict) else {}
    if not isinstance(prior_docs, dict):
        prior_docs = {}

    snapshot_dir.mkdir(parents=True, exist_ok=True)
    new_snapshot_docs: dict[str, dict] = {}
    doc_results: list[dict] = []

    if not doc_urls:
        _emit_warning(f"[doc-monitor] No doc URLs provided for project {project or 'unknown'}")

    for doc_url in doc_urls:
        raw_url = to_raw_url(doc_url)
        prior_entry = prior_docs.get(doc_url, prior_docs.get(raw_url))
        if not isinstance(prior_entry, dict):
            prior_entry = None
        prev_sha256 = str(prior_entry.get("sha256", "")) if prior_entry else ""
        entry_prev_run_id = prior_run_id if prior_entry else ""

        try:
            try:
                content_bytes = _http_get_bytes(raw_url, timeout=timeout)
            except urllib.error.HTTPError as exc:
                if exc.code not in (403, 418):
                    raise
                content_bytes = _gitcode_raw_fallback(raw_url, timeout)
                if content_bytes is None:
                    raise
        except (urllib.error.URLError, subprocess.TimeoutExpired, OSError, ValueError) as exc:
            err_msg = str(exc)
            _emit_warning(f"[doc-monitor] Fetch failed for {project} ({doc_url}): {err_msg}")
            doc_results.append(
                {
                    "doc_url": doc_url,
                    "raw_url": raw_url,
                    "status": "ERROR",
                    "prev_sha256": prev_sha256,
                    "curr_sha256": "",
                    "prev_run_id": entry_prev_run_id,
                    "error": err_msg,
                }
            )
            if prior_entry is not None:
                preserved_entry = dict(prior_entry)
                new_snapshot_docs[doc_url] = preserved_entry
                rel_file = str(preserved_entry.get("file", "")).replace("\\", "/")
                if rel_file and rel_file in prior_files:
                    _write_snapshot_file(snapshot_dir, rel_file, prior_files[rel_file])
            continue

        curr_sha256 = hashlib.sha256(content_bytes).hexdigest()
        if prior_entry is None or not prev_sha256:
            status = "INIT"
        elif curr_sha256 != prev_sha256:
            status = "CHANGED"
            _emit_warning(
                f"[doc-monitor] Upstream doc changed for {project}: {doc_url} "
                f"(prev={prev_sha256[:12]}, curr={curr_sha256[:12]})"
            )
        else:
            status = "UNCHANGED"

        rel_file = _snapshot_rel_filename(doc_url)
        _write_snapshot_file(snapshot_dir, rel_file, content_bytes)
        new_snapshot_docs[doc_url] = {
            "raw_url": raw_url,
            "sha256": curr_sha256,
            "bytes": len(content_bytes),
            "file": rel_file,
        }
        doc_results.append(
            {
                "doc_url": doc_url,
                "raw_url": raw_url,
                "status": status,
                "prev_sha256": prev_sha256,
                "curr_sha256": curr_sha256,
                "prev_run_id": entry_prev_run_id,
                "error": "",
            }
        )

    overall_status = _overall_status(doc_results)
    changed_count = sum(1 for item in doc_results if item["status"] == "CHANGED")

    result_payload = {
        "project": project,
        "run_id": run_id,
        "checked_at": checked_at,
        "overall_status": overall_status,
        "changed_count": changed_count,
        "docs": doc_results,
    }
    snapshot_payload = {
        "project": project,
        "run_id": run_id,
        "updated_at": checked_at,
        "docs": new_snapshot_docs,
    }

    _write_text_lf(out_json, json.dumps(result_payload, indent=2, ensure_ascii=False) + "\n")

    snap_json_path = snapshot_dir / "snapshot.json"
    _write_text_lf(snap_json_path, json.dumps(snapshot_payload, indent=2, ensure_ascii=False) + "\n")

    summary_md = format_summary_markdown(project, doc_results)
    print(summary_md, end="", flush=True)
    _append_summary(summary_md, summary_out)
    return result_payload


def build_arg_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for doc_monitor."""
    parser = argparse.ArgumentParser(description="Monitor upstream doc changes via GitHub Actions artifacts")
    parser.add_argument("--project", default="", help="Project name (env fallback: PROJECT_NAME)")
    parser.add_argument(
        "--doc-urls",
        nargs="+",
        action="extend",
        default=None,
        help="One or more doc URLs (env fallback: DOC_URL)",
    )
    parser.add_argument("--out-json", default="doc_monitor.json", help="Output result JSON path")
    parser.add_argument("--snapshot-dir", default="doc-snapshot", help="Rolling snapshot output directory")
    parser.add_argument("--summary-out", default="", help="Optional Markdown summary output file")
    parser.add_argument("--repo", default="", help="GitHub repository owner/name (env fallback: GITHUB_REPOSITORY)")
    parser.add_argument("--run-id", default="", help="Current workflow run ID (env fallback: GITHUB_RUN_ID)")
    parser.add_argument("--token", default="", help="GitHub token (env fallback: GITHUB_TOKEN)")
    parser.add_argument("--artifact-prefix", default="doc-snapshot-", help="Rolling snapshot artifact prefix")
    parser.add_argument("--api-url", default="", help="GitHub API base URL (env fallback: GITHUB_API_URL)")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint. Always returns 0 so downstream verification is never blocked."""
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    project = (args.project or os.environ.get("PROJECT_NAME", "")).strip()
    doc_urls = parse_doc_urls(args.doc_urls, os.environ.get("DOC_URL", ""))
    repo = (args.repo or os.environ.get("GITHUB_REPOSITORY", "")).strip()
    run_id = str(args.run_id or os.environ.get("GITHUB_RUN_ID", "")).strip()
    token = (args.token or os.environ.get("GITHUB_TOKEN", "")).strip()
    api_url = (args.api_url or os.environ.get("GITHUB_API_URL", DEFAULT_API_URL)).strip() or DEFAULT_API_URL

    try:
        run_monitor(
            project=project,
            doc_urls=doc_urls,
            out_json=Path(args.out_json),
            snapshot_dir=Path(args.snapshot_dir),
            summary_out=args.summary_out,
            repo=repo,
            run_id=run_id,
            token=token,
            artifact_prefix=args.artifact_prefix,
            api_url=api_url,
        )
    except Exception as exc:  # noqa: BLE001 - doc monitor must never block downstream verification
        _emit_warning(f"[doc-monitor] Unexpected error for {project or 'unknown'}: {exc}")
    return 0


if __name__ == "__main__":
    # A legacy console encoding must not prevent writing the UTF-8 step summary.
    sys.stdout.reconfigure(errors="backslashreplace")
    raise SystemExit(main())
