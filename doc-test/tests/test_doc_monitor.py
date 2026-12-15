#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Unit tests for doc-test/doc_monitor.py."""

from __future__ import annotations

import contextlib
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.parse
import urllib.request
import zipfile

SHARED_DIR = Path(__file__).resolve().parents[1]
if str(SHARED_DIR) not in sys.path:
    sys.path.insert(0, str(SHARED_DIR))

import doc_monitor  # noqa: E402


def _build_synthetic_token() -> str:
    """Construct a synthetic bearer token dynamically without real token prefixes."""
    return "-".join(["synthetic", "bearer", "token", "20261208"])


def _make_zip_bytes(entries: dict[str, bytes]) -> bytes:
    """Create an in-memory zip archive from {archive_path: content_bytes}."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in entries.items():
            zf.writestr(name, data)
    return buf.getvalue()


class TestUrlConversion(unittest.TestCase):
    def test_github_blob_to_raw_and_strip_fragment(self) -> None:
        url = "https://github.com/modelscope/ms-swift/blob/main/docs/source/BestPractices/NPU-support.md#quick-start"
        expected = "https://raw.githubusercontent.com/modelscope/ms-swift/main/docs/source/BestPractices/NPU-support.md"
        self.assertEqual(doc_monitor.to_raw_url(url), expected)

    def test_github_blob_branch_with_slash(self) -> None:
        url = "https://www.github.com/org/repo/blob/feat/doc-test/README.md#top"
        expected = "https://raw.githubusercontent.com/org/repo/feat/doc-test/README.md"
        self.assertEqual(doc_monitor.to_raw_url(url), expected)

    def test_gitee_and_gitcode_blob_to_raw(self) -> None:
        gitee = "https://gitee.com/ascend/samples/blob/master/docs/guide.md#install"
        self.assertEqual(
            doc_monitor.to_raw_url(gitee),
            "https://gitee.com/ascend/samples/raw/master/docs/guide.md",
        )
        gitcode = "https://gitcode.com/open/project/blob/main/docs/npu.md#env"
        self.assertEqual(
            doc_monitor.to_raw_url(gitcode),
            "https://raw.gitcode.com/open/project/raw/main/docs/npu.md",
        )

    def test_raw_urls_passthrough_without_fragment(self) -> None:
        raw_gh = "https://raw.githubusercontent.com/org/repo/main/README.md#sec"
        self.assertEqual(
            doc_monitor.to_raw_url(raw_gh),
            "https://raw.githubusercontent.com/org/repo/main/README.md",
        )
        raw_other = "https://docs.example.org/raw/guide.md?lang=zh#part2"
        self.assertEqual(
            doc_monitor.to_raw_url(raw_other),
            "https://docs.example.org/raw/guide.md?lang=zh",
        )

    def test_parse_doc_urls_splits_and_dedups(self) -> None:
        urls = doc_monitor.parse_doc_urls(
            ["https://a.example/1.md, https://b.example/2.md\nhttps://a.example/1.md\thttps://c.example/3.md"]
        )
        self.assertEqual(
            urls,
            [
                "https://a.example/1.md",
                "https://b.example/2.md",
                "https://c.example/3.md",
            ],
        )
        env_urls = doc_monitor.parse_doc_urls(None, " https://a.example/1.md , https://b.example/2.md ")
        self.assertEqual(env_urls, ["https://a.example/1.md", "https://b.example/2.md"])


class TestRedirectAuthStripping(unittest.TestCase):
    def test_redirect_keeps_auth_on_https_github_host(self) -> None:
        handler = doc_monitor._AuthStrippingRedirectHandler()
        token = _build_synthetic_token()
        orig = urllib.request.Request(
            "https://api.github.com/repos/a/b/actions/artifacts/1/zip",
            headers={"Authorization": f"Bearer {token}"},
        )
        new_req = handler.redirect_request(orig, None, 302, "Found", {}, "https://github.com/a/b/zip")
        self.assertIsNotNone(new_req)
        self.assertEqual(new_req.get_header("Authorization"), f"Bearer {token}")

    def test_redirect_strips_auth_on_non_github_hosts(self) -> None:
        handler = doc_monitor._AuthStrippingRedirectHandler()
        token = _build_synthetic_token()
        orig = urllib.request.Request(
            "https://api.github.com/repos/a/b/actions/artifacts/1/zip",
            headers={"Authorization": f"Bearer {token}", "User-Agent": "test"},
        )
        for target in (
            "https://objects.githubusercontent.com/artifact.zip?sig=abc",
            "https://pipelines.actions.githubusercontent.com/blob.zip",
            "https://myacct.blob.core.windows.net/artifacts/blob.zip",
            "http://127.0.0.1:8080/blob.zip",
        ):
            new_req = handler.redirect_request(orig, None, 302, "Found", {}, target)
            self.assertIsNotNone(new_req)
            self.assertIsNone(new_req.get_header("Authorization"), f"Authorization leaked to {target}")
            self.assertNotIn("authorization", {k.lower() for k in new_req.headers})
            self.assertNotIn("authorization", {k.lower() for k in new_req.unredirected_hdrs})

    def test_redirect_strips_auth_on_https_to_http_downgrade(self) -> None:
        handler = doc_monitor._AuthStrippingRedirectHandler()
        token = _build_synthetic_token()
        orig = urllib.request.Request(
            "https://api.github.com/repos/a/b/actions/artifacts/1/zip",
            headers={"Authorization": f"Bearer {token}"},
        )
        new_req = handler.redirect_request(orig, None, 302, "Found", {}, "http://github.com/downgrade")
        self.assertIsNotNone(new_req)
        self.assertIsNone(new_req.get_header("Authorization"))


class _MockServers:
    """Dual HTTP servers separating GitHub API host/port from blob/doc storage host/port."""

    def __init__(self) -> None:
        self.artifacts_payload: dict = {"total_count": 0, "artifacts": []}
        self.zip_map: dict[str, bytes] = {}
        self.doc_responses: dict[str, tuple[int, bytes]] = {}
        self.api_auth_headers: list[str | None] = []
        self.blob_auth_headers: list[str | None] = []
        self.api_status_override: int | None = None

        parent = self

        class ApiHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args) -> None:
                return

            def do_GET(self) -> None:
                parent.api_auth_headers.append(self.headers.get("Authorization"))
                parsed = urllib.parse.urlsplit(self.path)
                if parent.api_status_override is not None:
                    self.send_response(parent.api_status_override)
                    self.end_headers()
                    return
                if parsed.path.endswith("/actions/artifacts"):
                    body = json.dumps(parent.artifacts_payload).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if parsed.path.startswith("/download/"):
                    blob_name = parsed.path[len("/download/") :]
                    self.send_response(302)
                    self.send_header("Location", f"{parent.blob_base_url}/blobs/{blob_name}")
                    self.end_headers()
                    return
                self.send_response(404)
                self.end_headers()

        class BlobHandler(BaseHTTPRequestHandler):
            def log_message(self, format, *args) -> None:
                return

            def do_GET(self) -> None:
                parsed = urllib.parse.urlsplit(self.path)
                if parsed.path.startswith("/blobs/"):
                    parent.blob_auth_headers.append(self.headers.get("Authorization"))
                    key = parsed.path[len("/blobs/") :]
                    if key in parent.zip_map:
                        data = parent.zip_map[key]
                        self.send_response(200)
                        self.send_header("Content-Type", "application/zip")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                        return
                    self.send_response(404)
                    self.end_headers()
                    return
                status, data = parent.doc_responses.get(parsed.path, (404, b"not found"))
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.api_server = ThreadingHTTPServer(("127.0.0.1", 0), ApiHandler)
        self.blob_server = ThreadingHTTPServer(("127.0.0.1", 0), BlobHandler)
        self.api_port = self.api_server.server_address[1]
        self.blob_port = self.blob_server.server_address[1]
        self.api_base_url = f"http://127.0.0.1:{self.api_port}"
        self.blob_base_url = f"http://127.0.0.1:{self.blob_port}"

    def start(self) -> None:
        self._t1 = threading.Thread(target=self.api_server.serve_forever, daemon=True)
        self._t2 = threading.Thread(target=self.blob_server.serve_forever, daemon=True)
        self._t1.start()
        self._t2.start()

    def stop(self) -> None:
        self.api_server.shutdown()
        self.api_server.server_close()
        self.blob_server.shutdown()
        self.blob_server.server_close()


class TestDocMonitorEndToEnd(unittest.TestCase):
    def setUp(self) -> None:
        self.servers = _MockServers()
        self.servers.start()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmpdir.name)
        self.token = _build_synthetic_token()

    def tearDown(self) -> None:
        self.servers.stop()
        self.tmpdir.cleanup()

    def _run_main(self, argv: list[str], extra_env: dict[str, str] | None = None) -> tuple[int, str]:
        buf = io.StringIO()
        old_env = os.environ.copy()
        try:
            if extra_env is not None:
                os.environ.update(extra_env)
            with contextlib.redirect_stdout(buf):
                rc = doc_monitor.main(argv)
            return rc, buf.getvalue()
        finally:
            os.environ.clear()
            os.environ.update(old_env)

    def test_init_when_no_prior_artifact(self) -> None:
        doc_bytes = b"# NPU Support\nStep 1: install\n"
        doc_url = f"{self.servers.blob_base_url}/docs/npu.md"
        self.servers.doc_responses["/docs/npu.md"] = (200, doc_bytes)
        self.servers.artifacts_payload = {"total_count": 0, "artifacts": []}

        out_json = self.tmp_path / "doc_monitor.json"
        snap_dir = self.tmp_path / "snapshot"
        summary_file = self.tmp_path / "summary.md"

        rc, _ = self._run_main(
            [
                "--project",
                "ms-swift",
                "--doc-urls",
                doc_url,
                "--out-json",
                str(out_json),
                "--snapshot-dir",
                str(snap_dir),
                "--summary-out",
                str(summary_file),
                "--repo",
                "org/ttfhw",
                "--run-id",
                "101",
                "--token",
                self.token,
                "--api-url",
                self.servers.api_base_url,
            ]
        )

        self.assertEqual(rc, 0)
        result = json.loads(out_json.read_text(encoding="utf-8"))
        expected_hash = hashlib.sha256(doc_bytes).hexdigest()
        self.assertEqual(result["project"], "ms-swift")
        self.assertEqual(result["run_id"], "101")
        self.assertEqual(result["overall_status"], "INIT")
        self.assertEqual(result["changed_count"], 0)
        self.assertEqual(len(result["docs"]), 1)
        doc_res = result["docs"][0]
        self.assertEqual(
            doc_res,
            {
                "doc_url": doc_url,
                "raw_url": doc_url,
                "status": "INIT",
                "prev_sha256": "",
                "curr_sha256": expected_hash,
                "prev_run_id": "",
                "error": "",
            },
        )

        snap = json.loads((snap_dir / "snapshot.json").read_text(encoding="utf-8"))
        self.assertEqual(snap["project"], "ms-swift")
        self.assertEqual(snap["run_id"], "101")
        self.assertIn(doc_url, snap["docs"])
        saved_rel = snap["docs"][doc_url]["file"]
        self.assertEqual((snap_dir / saved_rel).read_bytes(), doc_bytes)
        self.assertEqual(snap["docs"][doc_url]["bytes"], len(doc_bytes))
        self.assertEqual(snap["docs"][doc_url]["sha256"], expected_hash)

    def test_artifact_filtering_redirect_auth_stripping_and_unchanged_refresh(self) -> None:
        doc_bytes = b"# NPU Support\nStable content\n"
        doc_hash = hashlib.sha256(doc_bytes).hexdigest()
        doc_url = f"{self.servers.blob_base_url}/docs/npu.md"
        self.servers.doc_responses["/docs/npu.md"] = (200, doc_bytes)

        old_snap = {
            "project": "ms-swift",
            "run_id": "400",
            "updated_at": "2026-12-01T00:00:00Z",
            "docs": {
                doc_url: {
                    "raw_url": doc_url,
                    "sha256": "deadbeef" * 8,
                    "bytes": 10,
                    "file": "old.md",
                }
            },
        }
        newest_snap = {
            "project": "ms-swift",
            "run_id": "450",
            "updated_at": "2026-12-05T00:00:00Z",
            "docs": {
                doc_url: {
                    "raw_url": doc_url,
                    "sha256": doc_hash,
                    "bytes": len(doc_bytes),
                    "file": "npu.md",
                }
            },
        }
        self.servers.zip_map["10.zip"] = _make_zip_bytes({"snapshot.json": json.dumps(old_snap).encode("utf-8")})
        self.servers.zip_map["11.zip"] = _make_zip_bytes(
            {
                "doc-snapshot/snapshot.json": json.dumps(newest_snap).encode("utf-8"),
                "doc-snapshot/npu.md": doc_bytes,
            }
        )
        self.servers.artifacts_payload = {
            "total_count": 4,
            "artifacts": [
                {
                    "id": 99,
                    "name": "doc-snapshot-ms-swift",
                    "expired": True,
                    "created_at": "2026-12-07T00:00:00Z",
                    "archive_download_url": f"{self.servers.api_base_url}/download/99.zip",
                    "workflow_run": {"id": 490},
                },
                {
                    "id": 88,
                    "name": "doc-snapshot-ms-swift",
                    "expired": False,
                    "created_at": "2026-12-06T00:00:00Z",
                    "archive_download_url": f"{self.servers.api_base_url}/download/88.zip",
                    "workflow_run": {"id": 500},
                },
                {
                    "id": 10,
                    "name": "doc-snapshot-ms-swift",
                    "expired": False,
                    "created_at": "2026-12-01T00:00:00Z",
                    "archive_download_url": f"{self.servers.api_base_url}/download/10.zip",
                    "workflow_run": {"id": 400},
                },
                {
                    "id": 11,
                    "name": "doc-snapshot-ms-swift",
                    "expired": False,
                    "created_at": "2026-12-05T00:00:00Z",
                    "archive_download_url": f"{self.servers.api_base_url}/download/11.zip",
                    "workflow_run": {"id": 450},
                },
            ],
        }

        out_json = self.tmp_path / "doc_monitor.json"
        snap_dir = self.tmp_path / "fresh-snapshot"
        rc, stdout = self._run_main(
            [
                "--project",
                "ms-swift",
                "--doc-urls",
                doc_url,
                "--out-json",
                str(out_json),
                "--snapshot-dir",
                str(snap_dir),
                "--repo",
                "org/ttfhw",
                "--run-id",
                "500",
                "--token",
                self.token,
                "--api-url",
                self.servers.api_base_url,
            ]
        )

        self.assertEqual(rc, 0)
        self.assertNotIn("::warning::", stdout)
        # API calls received Bearer token; redirected blob call MUST NOT have Authorization
        self.assertEqual(self.servers.api_auth_headers, [f"Bearer {self.token}", f"Bearer {self.token}"])
        self.assertEqual(self.servers.blob_auth_headers, [None])

        result = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(result["overall_status"], "UNCHANGED")
        self.assertEqual(result["changed_count"], 0)
        self.assertEqual(result["docs"][0]["prev_run_id"], "450")
        self.assertEqual(result["docs"][0]["prev_sha256"], doc_hash)
        self.assertEqual(result["docs"][0]["curr_sha256"], doc_hash)

        # Snapshot files and snapshot.json must be written on UNCHANGED runs to refresh retention
        self.assertTrue((snap_dir / "snapshot.json").is_file())
        snap = json.loads((snap_dir / "snapshot.json").read_text(encoding="utf-8"))
        self.assertEqual(snap["run_id"], "500")
        saved_rel = snap["docs"][doc_url]["file"]
        self.assertEqual((snap_dir / saved_rel).read_bytes(), doc_bytes)

    def test_changed_emits_warning_and_summary_excludes_diff(self) -> None:
        old_bytes = b"# Doc\nUNIQUE_OLD_SECRET_LINE\n"
        new_bytes = b"# Doc\nUNIQUE_NEW_CONTENT_LINE\n"
        old_hash = hashlib.sha256(old_bytes).hexdigest()
        new_hash = hashlib.sha256(new_bytes).hexdigest()
        doc_url = f"{self.servers.blob_base_url}/docs/guide.md"
        self.servers.doc_responses["/docs/guide.md"] = (200, new_bytes)

        prior_snap = {
            "project": "ms-swift",
            "run_id": "200",
            "updated_at": "2026-12-05T00:00:00Z",
            "docs": {
                doc_url: {
                    "raw_url": doc_url,
                    "sha256": old_hash,
                    "bytes": len(old_bytes),
                    "file": "guide.md",
                }
            },
        }
        self.servers.zip_map["21.zip"] = _make_zip_bytes(
            {"snapshot.json": json.dumps(prior_snap).encode("utf-8"), "guide.md": old_bytes}
        )
        self.servers.artifacts_payload = {
            "total_count": 1,
            "artifacts": [
                {
                    "id": 21,
                    "name": "doc-snapshot-ms-swift",
                    "expired": False,
                    "created_at": "2026-12-05T00:00:00Z",
                    "archive_download_url": f"{self.servers.api_base_url}/download/21.zip",
                    "workflow_run": {"id": 200},
                }
            ],
        }

        out_json = self.tmp_path / "out.json"
        snap_dir = self.tmp_path / "snap"
        summary_out = self.tmp_path / "summary.md"
        step_summary = self.tmp_path / "gh_step_summary.md"

        rc, stdout = self._run_main(
            [
                "--project",
                "ms-swift",
                "--doc-urls",
                doc_url,
                "--out-json",
                str(out_json),
                "--snapshot-dir",
                str(snap_dir),
                "--summary-out",
                str(summary_out),
                "--repo",
                "org/ttfhw",
                "--run-id",
                "201",
                "--token",
                self.token,
                "--api-url",
                self.servers.api_base_url,
            ],
            extra_env={"GITHUB_STEP_SUMMARY": str(step_summary)},
        )

        self.assertEqual(rc, 0)
        self.assertIn("::warning::", stdout)
        result = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(result["overall_status"], "CHANGED")
        self.assertEqual(result["changed_count"], 1)
        self.assertEqual(result["docs"][0]["prev_sha256"], old_hash)
        self.assertEqual(result["docs"][0]["curr_sha256"], new_hash)

        for path in (summary_out, step_summary):
            md = path.read_text(encoding="utf-8")
            self.assertIn("ms-swift", md)
            self.assertIn(doc_url, md)
            self.assertIn("CHANGED", md)
            self.assertNotIn("UNIQUE_OLD_SECRET_LINE", md)
            self.assertNotIn("UNIQUE_NEW_CONTENT_LINE", md)
            self.assertNotIn("@@", md)
            self.assertNotIn("+++", md)

    def test_error_preserves_prior_snapshot_entry_and_file(self) -> None:
        doc_a_bytes = b"baseline doc A"
        doc_b_bytes = b"baseline doc B"
        hash_a = hashlib.sha256(doc_a_bytes).hexdigest()
        hash_b = hashlib.sha256(doc_b_bytes).hexdigest()
        url_a = f"{self.servers.blob_base_url}/docs/a.md"
        url_b = f"{self.servers.blob_base_url}/docs/b.md"

        self.servers.doc_responses["/docs/a.md"] = (503, b"service unavailable")
        self.servers.doc_responses["/docs/b.md"] = (200, doc_b_bytes)

        prior_snap = {
            "project": "ms-swift",
            "run_id": "300",
            "updated_at": "2026-12-05T00:00:00Z",
            "docs": {
                url_a: {
                    "raw_url": url_a,
                    "sha256": hash_a,
                    "bytes": len(doc_a_bytes),
                    "file": "saved-a.md",
                },
                url_b: {
                    "raw_url": url_b,
                    "sha256": hash_b,
                    "bytes": len(doc_b_bytes),
                    "file": "saved-b.md",
                },
            },
        }
        self.servers.zip_map["31.zip"] = _make_zip_bytes(
            {
                "snapshot.json": json.dumps(prior_snap).encode("utf-8"),
                "saved-a.md": doc_a_bytes,
                "saved-b.md": doc_b_bytes,
            }
        )
        self.servers.artifacts_payload = {
            "total_count": 1,
            "artifacts": [
                {
                    "id": 31,
                    "name": "doc-snapshot-ms-swift",
                    "expired": False,
                    "created_at": "2026-12-05T00:00:00Z",
                    "archive_download_url": f"{self.servers.api_base_url}/download/31.zip",
                    "workflow_run": {"id": 300},
                }
            ],
        }

        out_json = self.tmp_path / "out.json"
        snap_dir = self.tmp_path / "snap"
        rc, stdout = self._run_main(
            [
                "--project",
                "ms-swift",
                "--doc-urls",
                f"{url_a},{url_b}",
                "--out-json",
                str(out_json),
                "--snapshot-dir",
                str(snap_dir),
                "--repo",
                "org/ttfhw",
                "--run-id",
                "301",
                "--token",
                self.token,
                "--api-url",
                self.servers.api_base_url,
            ]
        )

        self.assertEqual(rc, 0)
        self.assertIn("::warning::", stdout)
        result = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(result["overall_status"], "ERROR")
        self.assertEqual(result["changed_count"], 0)

        by_url = {item["doc_url"]: item for item in result["docs"]}
        self.assertEqual(by_url[url_a]["status"], "ERROR")
        self.assertEqual(by_url[url_a]["prev_sha256"], hash_a)
        self.assertEqual(by_url[url_a]["curr_sha256"], "")
        self.assertEqual(by_url[url_a]["prev_run_id"], "300")
        self.assertIn("503", by_url[url_a]["error"])
        self.assertEqual(by_url[url_b]["status"], "UNCHANGED")

        # Baseline entry and file for url_a must be preserved in snapshot_dir
        snap = json.loads((snap_dir / "snapshot.json").read_text(encoding="utf-8"))
        self.assertEqual(snap["docs"][url_a], prior_snap["docs"][url_a])
        self.assertEqual((snap_dir / "saved-a.md").read_bytes(), doc_a_bytes)

    def test_overall_status_priority_and_corrupt_api_exit_zero(self) -> None:
        url_unchanged = f"{self.servers.blob_base_url}/docs/u.md"
        url_init = f"{self.servers.blob_base_url}/docs/i.md"
        url_error = f"{self.servers.blob_base_url}/docs/e.md"
        url_changed = f"{self.servers.blob_base_url}/docs/c.md"

        u_bytes = b"u"
        c_old = b"c_old"
        c_new = b"c_new"
        e_old = b"e_old"

        self.servers.doc_responses["/docs/u.md"] = (200, u_bytes)
        self.servers.doc_responses["/docs/i.md"] = (200, b"init")
        self.servers.doc_responses["/docs/e.md"] = (500, b"err")
        self.servers.doc_responses["/docs/c.md"] = (200, c_new)

        prior_snap = {
            "project": "p",
            "run_id": "10",
            "updated_at": "2026-12-05T00:00:00Z",
            "docs": {
                url_unchanged: {
                    "raw_url": url_unchanged,
                    "sha256": hashlib.sha256(u_bytes).hexdigest(),
                    "bytes": len(u_bytes),
                    "file": "u.md",
                },
                url_error: {
                    "raw_url": url_error,
                    "sha256": hashlib.sha256(e_old).hexdigest(),
                    "bytes": len(e_old),
                    "file": "e.md",
                },
                url_changed: {
                    "raw_url": url_changed,
                    "sha256": hashlib.sha256(c_old).hexdigest(),
                    "bytes": len(c_old),
                    "file": "c.md",
                },
            },
        }
        self.servers.zip_map["41.zip"] = _make_zip_bytes(
            {"snapshot.json": json.dumps(prior_snap).encode("utf-8"), "e.md": e_old}
        )
        self.servers.artifacts_payload = {
            "total_count": 1,
            "artifacts": [
                {
                    "id": 41,
                    "name": "doc-snapshot-p",
                    "expired": False,
                    "created_at": "2026-12-05T00:00:00Z",
                    "archive_download_url": f"{self.servers.api_base_url}/download/41.zip",
                    "workflow_run": {"id": 10},
                }
            ],
        }

        out_json = self.tmp_path / "prio.json"
        snap_dir = self.tmp_path / "prio_snap"
        rc, _ = self._run_main(
            [
                "--project",
                "p",
                "--doc-urls",
                url_unchanged,
                url_init,
                url_error,
                url_changed,
                "--out-json",
                str(out_json),
                "--snapshot-dir",
                str(snap_dir),
                "--repo",
                "org/ttfhw",
                "--run-id",
                "11",
                "--token",
                self.token,
                "--api-url",
                self.servers.api_base_url,
            ]
        )
        self.assertEqual(rc, 0)
        res = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(res["overall_status"], "CHANGED")
        self.assertEqual(res["changed_count"], 1)

        # Test INIT > UNCHANGED when ERROR/CHANGED are absent
        out_json_init = self.tmp_path / "init_over_unchanged.json"
        snap_dir_init = self.tmp_path / "init_over_unchanged_snap"
        rc_init, _ = self._run_main(
            [
                "--project",
                "p",
                "--doc-urls",
                url_unchanged,
                url_init,
                "--out-json",
                str(out_json_init),
                "--snapshot-dir",
                str(snap_dir_init),
                "--repo",
                "org/ttfhw",
                "--run-id",
                "11",
                "--token",
                self.token,
                "--api-url",
                self.servers.api_base_url,
            ]
        )
        self.assertEqual(rc_init, 0)
        res_init = json.loads(out_json_init.read_text(encoding="utf-8"))
        self.assertEqual(res_init["overall_status"], "INIT")

        # Test corrupt artifact zip falls back gracefully and exits 0
        self.servers.zip_map["41.zip"] = b"not-a-valid-zip"
        out_json_badzip = self.tmp_path / "badzip.json"
        snap_dir_badzip = self.tmp_path / "badzip_snap"
        rc_badzip, stdout_badzip = self._run_main(
            [
                "--project",
                "p",
                "--doc-urls",
                url_unchanged,
                "--out-json",
                str(out_json_badzip),
                "--snapshot-dir",
                str(snap_dir_badzip),
                "--repo",
                "org/ttfhw",
                "--run-id",
                "11",
                "--token",
                self.token,
                "--api-url",
                self.servers.api_base_url,
            ]
        )
        self.assertEqual(rc_badzip, 0)
        self.assertIn("::warning::", stdout_badzip)
        self.assertEqual(json.loads(out_json_badzip.read_text(encoding="utf-8"))["overall_status"], "INIT")

        # Now test ERROR > INIT when API returns 500
        self.servers.api_status_override = 500
        out_json2 = self.tmp_path / "api500.json"
        snap_dir2 = self.tmp_path / "api500_snap"
        rc2, stdout2 = self._run_main(
            [
                "--project",
                "p",
                "--doc-urls",
                url_unchanged,
                url_error,
                "--out-json",
                str(out_json2),
                "--snapshot-dir",
                str(snap_dir2),
                "--repo",
                "org/ttfhw",
                "--run-id",
                "12",
                "--token",
                self.token,
                "--api-url",
                self.servers.api_base_url,
            ]
        )
        self.assertEqual(rc2, 0)
        self.assertIn("::warning::", stdout2)
        res2 = json.loads(out_json2.read_text(encoding="utf-8"))
        self.assertEqual(res2["overall_status"], "ERROR")

    def test_local_snapshot_fallback_without_repo_or_token(self) -> None:
        doc_url = f"{self.servers.blob_base_url}/docs/local.md"
        self.servers.doc_responses["/docs/local.md"] = (200, b"local baseline\n")
        out_json = self.tmp_path / "local_out.json"
        snap_dir = self.tmp_path / "local_snap"

        rc1, _ = self._run_main(
            ["--project", "p", "--doc-urls", doc_url, "--out-json", str(out_json), "--snapshot-dir", str(snap_dir), "--run-id", "1"]
        )
        self.assertEqual(rc1, 0)
        self.assertEqual(json.loads(out_json.read_text(encoding="utf-8"))["overall_status"], "INIT")

        rc2, _ = self._run_main(
            ["--project", "p", "--doc-urls", doc_url, "--out-json", str(out_json), "--snapshot-dir", str(snap_dir), "--run-id", "2"]
        )
        self.assertEqual(rc2, 0)
        res2 = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertEqual(res2["overall_status"], "UNCHANGED")
        self.assertEqual(res2["docs"][0]["prev_run_id"], "1")

    def test_cli_subprocess_exit_zero_and_summary_dedup(self) -> None:
        doc_url = f"{self.servers.blob_base_url}/docs/cli.md"
        self.servers.doc_responses["/docs/cli.md"] = (500, b"boom")
        summary_path = self.tmp_path / "shared_summary.md"
        out_json = self.tmp_path / "cli_out.json"
        snap_dir = self.tmp_path / "cli_snap"

        env = os.environ.copy()
        env["PROJECT_NAME"] = "ms-swift"
        env["DOC_URL"] = doc_url
        env["GITHUB_REPOSITORY"] = "org/ttfhw"
        env["GITHUB_RUN_ID"] = "700"
        env["GITHUB_TOKEN"] = self.token
        env["GITHUB_API_URL"] = self.servers.api_base_url
        env["GITHUB_STEP_SUMMARY"] = str(summary_path)

        proc = subprocess.run(
            [
                sys.executable,
                str(SHARED_DIR / "doc_monitor.py"),
                "--out-json",
                str(out_json),
                "--snapshot-dir",
                str(snap_dir),
                "--summary-out",
                str(summary_path),
            ],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("::warning::", proc.stdout)
        summary_text = summary_path.read_text(encoding="utf-8")
        self.assertEqual(summary_text.count("### 📄 上游文档监控"), 1)


if __name__ == "__main__":
    unittest.main()
