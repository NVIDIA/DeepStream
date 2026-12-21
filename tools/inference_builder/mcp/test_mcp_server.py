# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import asyncio
import unittest
import tempfile
import os
import uuid
from pathlib import Path
from types import SimpleNamespace

import httpx

from mcp_server import ApiKeyMiddleware, InferenceBuilderMCPServer, create_sse_app
from mcp.types import CallToolRequest, CallToolRequestParams


class MCPServerTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.server = InferenceBuilderMCPServer()

    async def test_list_tools_contains_expected(self):
        # Our server ignores the request payload; pass None
        result = await self.server.list_tools(None)
        tool_names = {t.name for t in result.tools}
        self.assertIn("generate_inference_pipeline", tool_names)
        self.assertIn("build_docker_image", tool_names)
        self.assertIn("generate_nvinfer_config", tool_names)

    async def test_call_unknown_tool(self):
        params = CallToolRequestParams(name="does_not_exist", arguments={})
        req = CallToolRequest(params=params)
        res = await self.server.call_tool(req)
        self.assertTrue(res.isError)
        self.assertIn("Unknown tool", res.content[0].text)

    async def test_generate_deepstream_nvinfer_config(self):
        """generate_nvinfer_config returns YAML text (no output_path needed)."""
        params = CallToolRequestParams(
            name="generate_nvinfer_config",
            arguments={
                "onnx_file": "test_model.onnx",
                "network_type": 0,  # detection
                "input_dims": "3;640;640",
                "label_file": "labels.txt",
                "precision_mode": 2,  # FP16
                "num_classes": 80,
                "custom_lib_path": "/opt/nvidia/deepstream/deepstream/lib/libnvds_infercustomparser_tao.so",
            }
        )
        req = CallToolRequest(params=params)
        res = await self.server.call_tool(req)

        self.assertFalse(res.isError, f"Tool call failed: {res.content[0].text if res.content else 'No content'}")
        content = res.content[0].text
        self.assertIn("onnx-file: test_model.onnx", content)
        self.assertIn("network-type: 0", content)
        self.assertIn("network-mode: 2", content)
        self.assertIn("infer-dims: 3;640;640", content)
        self.assertIn("num-detected-classes: 80", content)

    async def test_generate_deepstream_nvinfer_config_invalid_network_type(self):
        """Invalid network type is rejected."""
        params = CallToolRequestParams(
            name="generate_nvinfer_config",
            arguments={
                "onnx_file": "test_model.onnx",
                "network_type": 99,  # invalid
                "input_dims": "3;640;640",
                "label_file": "labels.txt",
            }
        )
        req = CallToolRequest(params=params)
        res = await self.server.call_tool(req)

        self.assertTrue(res.isError)
        self.assertIn("Invalid network_type", res.content[0].text)

    async def test_generate_deepstream_nvinfer_config_invalid_dims(self):
        """Invalid input dimensions are rejected."""
        params = CallToolRequestParams(
            name="generate_nvinfer_config",
            arguments={
                "onnx_file": "test_model.onnx",
                "network_type": 0,
                "input_dims": "3;640",  # invalid - missing dimension
                "label_file": "labels.txt",
            }
        )
        req = CallToolRequest(params=params)
        res = await self.server.call_tool(req)

        self.assertTrue(res.isError)
        self.assertIn("Invalid input_dims format", res.content[0].text)

    async def test_generate_deepstream_nvinfer_config_with_output_tensor_meta(self):
        """output_tensor_meta flag is reflected in the returned YAML text."""
        params = CallToolRequestParams(
            name="generate_nvinfer_config",
            arguments={
                "onnx_file": "custom_model.onnx",
                "network_type": 0,  # detection
                "input_dims": "3;640;640",
                "label_file": "labels.txt",
                "precision_mode": 2,
                "num_classes": 80,
                "output_tensor_meta": 1,
            }
        )
        req = CallToolRequest(params=params)
        res = await self.server.call_tool(req)

        self.assertFalse(res.isError, f"Tool call failed: {res.content[0].text if res.content else 'No content'}")
        content = res.content[0].text
        self.assertIn("output-tensor-meta: 1", content)
        self.assertIn("onnx-file: custom_model.onnx", content)

class SSETransportTests(unittest.IsolatedAsyncioTestCase):
    """Tests for the SSE/HTTP remote transport layer.

    All requests are dispatched in-process via ``httpx.ASGITransport`` — no
    real network socket is opened.  The tests cover:

    * ``ApiKeyMiddleware`` authentication logic (missing / wrong / correct key).
    * MCP SSE-transport endpoint plumbing (missing / invalid / unknown session).
    """

    async def asyncSetUp(self):
        self.server = InferenceBuilderMCPServer()

    # ------------------------------------------------------------------
    # Helper
    # ------------------------------------------------------------------

    async def _post_messages(
        self,
        app,
        *,
        extra_headers: dict | None = None,
        params: dict | None = None,
        body: bytes = b"{}",
    ) -> httpx.Response:
        """POST to /messages/ through the ASGI app in-process.

        Content-Type is set to application/json by default because the MCP
        transport security layer rejects POST requests that lack it.
        """
        headers = {"Content-Type": "application/json"}
        if extra_headers:
            headers.update(extra_headers)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            return await client.post(
                "/messages/", headers=headers, params=params or {}, content=body
            )

    # ------------------------------------------------------------------
    # ApiKeyMiddleware — authentication
    # ------------------------------------------------------------------

    async def test_no_api_key_configured_allows_requests(self):
        """When no api_key is configured the middleware is absent; requests
        flow through to MCP handling (which returns 400, not 401)."""
        app = create_sse_app(self.server, api_key=None)
        response = await self._post_messages(app)
        self.assertNotEqual(response.status_code, 401)

    async def test_valid_api_key_allows_requests(self):
        """A correct Bearer token passes the middleware."""
        app = create_sse_app(self.server, api_key="secret-token")
        response = await self._post_messages(
            app, extra_headers={"Authorization": "Bearer secret-token"}
        )
        self.assertNotEqual(response.status_code, 401)

    async def test_missing_authorization_header_rejected(self):
        """Requests with no Authorization header are rejected with 401."""
        app = create_sse_app(self.server, api_key="secret-token")
        response = await self._post_messages(app)
        self.assertEqual(response.status_code, 401)

    async def test_wrong_api_key_rejected(self):
        """Requests with an incorrect Bearer token are rejected with 401."""
        app = create_sse_app(self.server, api_key="secret-token")
        response = await self._post_messages(
            app, extra_headers={"Authorization": "Bearer wrong-token"}
        )
        self.assertEqual(response.status_code, 401)

    async def test_non_bearer_scheme_rejected(self):
        """Non-Bearer auth schemes (e.g. Basic) are rejected with 401."""
        app = create_sse_app(self.server, api_key="secret-token")
        response = await self._post_messages(
            app, extra_headers={"Authorization": "Basic c2VjcmV0LXRva2Vu"}
        )
        self.assertEqual(response.status_code, 401)

    # ------------------------------------------------------------------
    # SSE transport /messages/ endpoint plumbing
    # ------------------------------------------------------------------

    async def test_messages_missing_session_id_returns_400(self):
        """POST /messages/ without a session_id query param → 400."""
        app = create_sse_app(self.server, api_key=None)
        response = await self._post_messages(app)
        self.assertEqual(response.status_code, 400)

    async def test_messages_invalid_session_id_returns_400(self):
        """POST /messages/ with a malformed session_id UUID → 400."""
        app = create_sse_app(self.server, api_key=None)
        response = await self._post_messages(app, params={"session_id": "not-a-uuid"})
        self.assertEqual(response.status_code, 400)

    async def test_messages_unknown_session_id_returns_404(self):
        """POST /messages/ with a valid UUID that has no live SSE session → 404."""
        app = create_sse_app(self.server, api_key=None)
        valid_uuid = uuid.uuid4().hex
        response = await self._post_messages(app, params={"session_id": valid_uuid})
        self.assertEqual(response.status_code, 404)


class ArtifactEndpointTests(unittest.IsolatedAsyncioTestCase):
    """Tests for the GET /artifact/{session_id}/{filename} download endpoint.

    All requests are dispatched in-process via httpx.ASGITransport — no real
    network socket is opened.  Tests cover:

    * Serving an existing file from a registered session workspace.
    * 404 for unknown session IDs and missing files.
    * 400 for path traversal attempts in the filename.
    * 401 when an API key is configured but the request lacks a valid token.
    """

    async def asyncSetUp(self):
        self.server = InferenceBuilderMCPServer()

    # ------------------------------------------------------------------
    # Helper
    # ------------------------------------------------------------------

    async def _get_artifact(
        self,
        app,
        session_id: str,
        filename: str,
        *,
        extra_headers: dict | None = None,
    ) -> httpx.Response:
        headers = {"mcp-session-id": session_id, **(extra_headers or {})}
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            return await client.get(f"/{filename}", headers=headers)

    def _register_workspace(self, session_id: str, tmp_path: Path) -> None:
        """Inject a session workspace directly into the server's registry."""
        self.server._session_workspaces[session_id] = tmp_path

    # ------------------------------------------------------------------
    # Happy path
    # ------------------------------------------------------------------

    async def test_download_existing_file(self):
        """A registered session file is returned with 200 and correct content."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            content = b"PK\x03\x04fake-tar-gz-content"
            (ws / "my-pipeline.tgz").write_bytes(content)

            sid = uuid.uuid4().hex
            self._register_workspace(sid, ws)

            app = create_sse_app(self.server, api_key=None)
            response = await self._get_artifact(app, sid, "my-pipeline.tgz")

            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.content, content)
            self.assertIn("application/", response.headers["content-type"])

    async def test_download_text_file(self):
        """Text files (e.g. config.yaml) are also served correctly."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            (ws / "config.yaml").write_text("name: test-pipeline\n")

            sid = uuid.uuid4().hex
            self._register_workspace(sid, ws)

            app = create_sse_app(self.server, api_key=None)
            response = await self._get_artifact(app, sid, "config.yaml")

            self.assertEqual(response.status_code, 200)
            self.assertIn(b"test-pipeline", response.content)

    # ------------------------------------------------------------------
    # Error paths
    # ------------------------------------------------------------------

    async def test_unknown_session_returns_404(self):
        """A session_id that has no registered workspace returns 404."""
        app = create_sse_app(self.server, api_key=None)
        response = await self._get_artifact(app, "nonexistent-session-id", "file.tgz")
        self.assertEqual(response.status_code, 404)

    async def test_missing_file_returns_404(self):
        """A valid session but a filename that does not exist returns 404."""
        with tempfile.TemporaryDirectory() as tmpdir:
            sid = uuid.uuid4().hex
            self._register_workspace(sid, Path(tmpdir))

            app = create_sse_app(self.server, api_key=None)
            response = await self._get_artifact(app, sid, "ghost.tgz")
            self.assertEqual(response.status_code, 404)

    async def test_path_traversal_dotdot_rejected(self):
        """Filenames containing '..' are rejected (httpx normalises '..' before send, so router returns 4xx)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            sid = uuid.uuid4().hex
            self._register_workspace(sid, Path(tmpdir))

            app = create_sse_app(self.server, api_key=None)
            response = await self._get_artifact(app, sid, "../secret.txt")
            self.assertGreaterEqual(response.status_code, 400)

    async def test_path_traversal_slash_rejected(self):
        """Filenames containing '/' are rejected (Starlette {filename} param doesn't capture slashes, returns 4xx)."""
        with tempfile.TemporaryDirectory() as tmpdir:
            sid = uuid.uuid4().hex
            self._register_workspace(sid, Path(tmpdir))

            app = create_sse_app(self.server, api_key=None)
            response = await self._get_artifact(app, sid, "sub/secret.txt")
            self.assertGreaterEqual(response.status_code, 400)

    # ------------------------------------------------------------------
    # Authentication
    # ------------------------------------------------------------------

    async def test_valid_api_key_allows_download(self):
        """A correct Bearer token is accepted."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            (ws / "artifact.tgz").write_bytes(b"data")

            sid = uuid.uuid4().hex
            self._register_workspace(sid, ws)

            app = create_sse_app(self.server, api_key="tok")
            response = await self._get_artifact(
                app, sid, "artifact.tgz",
                extra_headers={"Authorization": "Bearer tok"},
            )
            self.assertEqual(response.status_code, 200)

    async def test_missing_api_key_returns_401(self):
        """Requests without a token are rejected when an API key is configured."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            (ws / "artifact.tgz").write_bytes(b"data")

            sid = uuid.uuid4().hex
            self._register_workspace(sid, ws)

            app = create_sse_app(self.server, api_key="tok")
            response = await self._get_artifact(app, sid, "artifact.tgz")
            self.assertEqual(response.status_code, 401)

    async def test_wrong_api_key_returns_401(self):
        """Requests with an incorrect token are rejected with 401."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            (ws / "artifact.tgz").write_bytes(b"data")

            sid = uuid.uuid4().hex
            self._register_workspace(sid, ws)

            app = create_sse_app(self.server, api_key="tok")
            response = await self._get_artifact(
                app, sid, "artifact.tgz",
                extra_headers={"Authorization": "Bearer wrong"},
            )
            self.assertEqual(response.status_code, 401)


class DockerToolTests(unittest.IsolatedAsyncioTestCase):
    """Integration tests for docker_run_image, docker_stop_container, and docker_fetch_log.

    Requires Docker to be installed and accessible on the host.  Tests are
    automatically skipped when Docker is unavailable.

    alpine is used as the test image — it is tiny (~8 MB) and needs no GPU.
    Tests that require a running container start one directly via subprocess
    (without --rm) so they can be inspected and stopped independently of the
    MCP tool under test.
    """

    TEST_IMAGE = "alpine"

    # ------------------------------------------------------------------
    # Class-level Docker availability check
    # ------------------------------------------------------------------

    @classmethod
    def setUpClass(cls):
        import subprocess
        try:
            r = subprocess.run(
                ["docker", "info"], capture_output=True, timeout=10, check=False
            )
            cls._docker_available = r.returncode == 0
        except (FileNotFoundError, subprocess.TimeoutExpired):
            cls._docker_available = False

    def setUp(self):
        if not self._docker_available:
            self.skipTest("Docker is not available on this host")

    async def asyncSetUp(self):
        self.server = InferenceBuilderMCPServer()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    async def _call(self, name: str, arguments: dict):
        params = CallToolRequestParams(name=name, arguments=arguments)
        req = CallToolRequest(params=params)
        return await self.server.call_tool(req)

    @staticmethod
    def _structured(res) -> dict:
        """Parse the structured JSON block (second content item)."""
        import json
        return json.loads(res.content[-1].text)

    @staticmethod
    async def _run_detached(image: str, name: str, cmd: list | None = None) -> int:
        """Start a detached container WITHOUT --rm so it can be inspected/stopped."""
        import asyncio
        docker_cmd = ["docker", "run", "-d", "--name", name, image]
        if cmd:
            docker_cmd.extend(cmd)
        proc = await asyncio.create_subprocess_exec(
            *docker_cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        _, _ = await asyncio.wait_for(proc.communicate(), timeout=30)
        return proc.returncode

    @staticmethod
    async def _force_remove(name: str) -> None:
        """Force-remove a container, ignoring any error (best-effort cleanup)."""
        import asyncio
        try:
            proc = await asyncio.create_subprocess_exec(
                "docker", "rm", "-f", name,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            await asyncio.wait_for(proc.communicate(), timeout=15)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # docker_run_image
    # ------------------------------------------------------------------

    async def test_run_image_clean_exit(self):
        """alpine echo exits 0 and structured data has container_name + exit_code."""
        res = await self._call("docker_run_image", {
            "image_name": self.TEST_IMAGE,
            "cmd": ["echo", "hello-mcp"],
            "gpus": None,
            "server_type": "serverless",
            "timeout": 30,
        })
        self.assertFalse(res.isError, res.content[0].text)
        data = self._structured(res)
        self.assertIn("container_name", data)
        self.assertEqual(data["image_name"], self.TEST_IMAGE)
        self.assertEqual(data["status"], "exited")
        self.assertEqual(data["exit_code"], 0)

    async def test_run_image_nonzero_exit(self):
        """alpine sh -c 'exit 42' is captured correctly in exit_code."""
        res = await self._call("docker_run_image", {
            "image_name": self.TEST_IMAGE,
            "cmd": ["sh", "-c", "exit 42"],
            "gpus": None,
            "server_type": "serverless",
            "timeout": 30,
        })
        data = self._structured(res)
        self.assertEqual(data["status"], "exited")
        self.assertEqual(data["exit_code"], 42)

    async def test_run_image_stdout_captured(self):
        """Output written by the container appears in the text content block."""
        res = await self._call("docker_run_image", {
            "image_name": self.TEST_IMAGE,
            "cmd": ["echo", "mcp-marker-12345"],
            "gpus": None,
            "server_type": "serverless",
            "timeout": 30,
        })
        self.assertFalse(res.isError)
        self.assertIn("mcp-marker-12345", res.content[0].text)

    async def test_run_image_timeout_leaves_container_running(self):
        """Non-serverless container that outlives timeout returns status=running."""
        name = f"ib-test-{uuid.uuid4().hex[:10]}"
        # Override deterministic name not possible via MCP args, so we rely on
        # the structured response to tell us the generated name.
        res = await self._call("docker_run_image", {
            "image_name": self.TEST_IMAGE,
            "cmd": ["sleep", "300"],
            "gpus": None,
            "server_type": "fastapi",   # non-serverless → timeout leaves it running
            "timeout": 3,
        })
        data = self._structured(res)
        self.assertFalse(res.isError, res.content[0].text)
        self.assertEqual(data["status"], "running")
        self.assertIn("container_name", data)
        # Cleanup so the container doesn't linger
        await self._force_remove(data["container_name"])

    # ------------------------------------------------------------------
    # docker_stop_container
    # ------------------------------------------------------------------

    async def test_stop_container_removes_it(self):
        """docker_stop_container removes a running container."""
        name = f"ib-test-{uuid.uuid4().hex[:10]}"
        rc = await self._run_detached(self.TEST_IMAGE, name, ["sleep", "300"])
        self.assertEqual(rc, 0, f"Failed to start test container '{name}'")
        try:
            res = await self._call("docker_stop_container", {"container_name": name})
            self.assertFalse(res.isError, res.content[0].text)
            data = self._structured(res)
            self.assertEqual(data["container_name"], name)
            self.assertEqual(data["status"], "removed")
        except Exception:
            await self._force_remove(name)
            raise

    async def test_stop_nonexistent_container_is_idempotent(self):
        """docker rm -f on a non-existent container exits 0 (idempotent on modern Docker).
        The tool should therefore succeed rather than return an error."""
        res = await self._call("docker_stop_container", {
            "container_name": "ib-test-nonexistent-zzz",
        })
        # Modern Docker (20.10+) exits 0 for 'docker rm -f <missing>' — treat as OK.
        self.assertFalse(res.isError, res.content[0].text)
        data = self._structured(res)
        self.assertIn(data["status"], {"removed", "error"})

    async def test_stop_container_with_remove_image(self):
        """remove_image=True attempts image removal; response includes image_status."""
        name = f"ib-test-{uuid.uuid4().hex[:10]}"
        rc = await self._run_detached(self.TEST_IMAGE, name, ["sleep", "300"])
        self.assertEqual(rc, 0)
        try:
            res = await self._call("docker_stop_container", {
                "container_name": name,
                "remove_image": True,
            })
            self.assertFalse(res.isError, res.content[0].text)
            data = self._structured(res)
            self.assertEqual(data["status"], "removed")
            self.assertIn("image_name", data)
            # image_status may be "removed" or "error" (e.g. alpine has other tags /
            # is referenced elsewhere) — either is acceptable; what matters is the
            # field is present and the container itself was removed.
            self.assertIn(data.get("image_status"), {"removed", "error"})
        except Exception:
            await self._force_remove(name)
            raise

    # ------------------------------------------------------------------
    # docker_fetch_log
    # ------------------------------------------------------------------

    async def test_fetch_log_running_container(self):
        """Logs from a running container are returned with timestamps."""
        name = f"ib-test-{uuid.uuid4().hex[:10]}"
        rc = await self._run_detached(
            self.TEST_IMAGE, name,
            ["sh", "-c", "echo log-line-one; echo log-line-two; sleep 300"],
        )
        self.assertEqual(rc, 0)
        try:
            import asyncio
            await asyncio.sleep(1)   # give the container a moment to emit output

            res = await self._call("docker_fetch_log", {"container_name": name})
            self.assertFalse(res.isError, res.content[0].text)
            self.assertIn("log-line-one", res.content[0].text)
            self.assertIn("log-line-two", res.content[0].text)
            data = self._structured(res)
            self.assertEqual(data["container_name"], name)
            self.assertGreaterEqual(data["line_count"], 2)
        finally:
            await self._force_remove(name)

    async def test_fetch_log_with_tail(self):
        """tail=1 returns only the last line."""
        name = f"ib-test-{uuid.uuid4().hex[:10]}"
        rc = await self._run_detached(
            self.TEST_IMAGE, name,
            ["sh", "-c", "echo first-line; echo second-line; sleep 300"],
        )
        self.assertEqual(rc, 0)
        try:
            import asyncio
            await asyncio.sleep(1)

            res = await self._call("docker_fetch_log", {
                "container_name": name,
                "tail": 1,
            })
            self.assertFalse(res.isError, res.content[0].text)
            self.assertIn("second-line", res.content[0].text)
            data = self._structured(res)
            self.assertEqual(data["line_count"], 1)
        finally:
            await self._force_remove(name)

    async def test_fetch_log_last_timestamp_for_incremental_polling(self):
        """last_timestamp is returned and can be passed back as since."""
        name = f"ib-test-{uuid.uuid4().hex[:10]}"
        rc = await self._run_detached(
            self.TEST_IMAGE, name,
            ["sh", "-c", "echo poll-line-a; sleep 300"],
        )
        self.assertEqual(rc, 0)
        try:
            import asyncio
            await asyncio.sleep(1)

            res = await self._call("docker_fetch_log", {"container_name": name})
            data = self._structured(res)
            self.assertIn("last_timestamp", data)

            # Using last_timestamp as since should yield no MORE lines than the
            # original fetch. Docker's --since is inclusive of the boundary
            # timestamp so the last line may appear once more, but nothing new.
            res2 = await self._call("docker_fetch_log", {
                "container_name": name,
                "since": data["last_timestamp"],
            })
            self.assertFalse(res2.isError)
            data2 = self._structured(res2)
            self.assertLessEqual(data2["line_count"], data["line_count"])
        finally:
            await self._force_remove(name)

    async def test_fetch_log_nonexistent_container_returns_error(self):
        """Fetching logs from a non-existent container returns isError=True."""
        res = await self._call("docker_fetch_log", {
            "container_name": "ib-test-nonexistent-log-zzz",
        })
        self.assertTrue(res.isError)
        data = self._structured(res)
        self.assertEqual(data["status"], "error")


class GetSystemInfoTests(unittest.IsolatedAsyncioTestCase):
    """Tests for the get_system_info tool.

    System info is collected once at startup via _collect_system_info and cached.
    The tool itself just returns the cached dict.
    """

    async def asyncSetUp(self):
        self.server = InferenceBuilderMCPServer()

    async def _collect(self, fake_run_subprocess):
        from unittest.mock import patch
        with patch.object(self.server, "_run_subprocess", side_effect=fake_run_subprocess):
            await self.server._collect_system_info()

    async def _call(self):
        params = CallToolRequestParams(name="get_system_info", arguments={})
        req = CallToolRequest(params=params)
        return await self.server.call_tool(req)

    async def test_returns_expected_keys(self):
        """Result is valid JSON containing arch, os, cuda_version, gpus, docker."""
        import json
        import subprocess

        smi_csv = "GPU 0, 8192\nGPU 1, 4096\n"
        smi_header = "+-------------+\n| CUDA Version: 12.4 |\n"
        docker_ver = "Docker version 24.0.5, build ced0996"

        async def fake_run(cmd, **kwargs):
            cmd0 = cmd[0] if cmd else ""
            if cmd0 == "nvidia-smi" and any(a.startswith("--query-gpu") for a in cmd):
                return subprocess.CompletedProcess(cmd, 0, smi_csv, "")
            if cmd0 == "nvidia-smi":
                return subprocess.CompletedProcess(cmd, 0, smi_header, "")
            if cmd0 == "docker":
                return subprocess.CompletedProcess(cmd, 0, docker_ver, "")
            return subprocess.CompletedProcess(cmd, 1, "", "not found")

        await self._collect(fake_run)
        res = await self._call()

        self.assertFalse(res.isError)
        data = json.loads(res.content[0].text)
        for key in ("arch", "os", "cuda_version", "gpus", "docker"):
            self.assertIn(key, data)

    async def test_gpu_list_parsed(self):
        """Each GPU entry contains name, driver_version, memory_mib, compute_capability."""
        import json
        import subprocess

        smi_csv = "NVIDIA A100-SXM4-80GB, 525.85.12, 81251, 8.0\n"

        async def fake_run(cmd, **kwargs):
            if cmd[0] == "nvidia-smi" and any(a.startswith("--query-gpu") for a in cmd):
                return subprocess.CompletedProcess(cmd, 0, smi_csv, "")
            return subprocess.CompletedProcess(cmd, 1, "", "")

        await self._collect(fake_run)
        res = await self._call()

        data = json.loads(res.content[0].text)
        self.assertEqual(len(data["gpus"]), 1)
        gpu = data["gpus"][0]
        self.assertEqual(gpu["name"], "NVIDIA A100-SXM4-80GB")
        self.assertEqual(gpu["driver_version"], "525.85.12")
        self.assertEqual(gpu["memory_mib"], "81251")
        self.assertEqual(gpu["compute_capability"], "8.0")

    async def test_no_nvidia_smi_returns_empty_gpus(self):
        """When nvidia-smi is absent, gpus list is empty and tool still succeeds."""
        import json
        import subprocess

        async def fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 1, "", "command not found")

        await self._collect(fake_run)
        res = await self._call()

        self.assertFalse(res.isError)
        data = json.loads(res.content[0].text)
        self.assertEqual(data["gpus"], [])
        self.assertIsNone(data["cuda_version"])


class DockerRunGpuSelectionTests(unittest.IsolatedAsyncioTestCase):
    """Tests for the automatic GPU selection logic in docker_run_image."""

    async def asyncSetUp(self):
        self.server = InferenceBuilderMCPServer()

    async def _call(self, arguments: dict):
        params = CallToolRequestParams(name="docker_run_image", arguments=arguments)
        req = CallToolRequest(params=params)
        return await self.server.call_tool(req)

    async def test_selects_gpu_with_most_free_memory(self):
        """docker run is invoked with the device index that has the most free memory."""
        from unittest.mock import patch
        import subprocess

        captured_cmds = []

        # GPU 0: 4096 MiB free, GPU 1: 12000 MiB free — expect device=1
        smi_out = "0, 4096\n1, 12000\n"

        async def fake_run_subprocess(cmd, **kwargs):
            captured_cmds.append(list(cmd))
            if cmd[0] == "nvidia-smi":
                return subprocess.CompletedProcess(cmd, 0, smi_out, "")
            # Simulate docker run completing immediately
            return subprocess.CompletedProcess(cmd, 0, "ok", "")

        with patch.object(self.server, "_run_subprocess", side_effect=fake_run_subprocess):
            await self._call({"image_name": "alpine", "cmd": ["echo", "hi"]})

        docker_cmd = next(c for c in captured_cmds if c[0] == "docker")
        self.assertIn("--gpus", docker_cmd)
        gpus_idx = docker_cmd.index("--gpus")
        self.assertEqual(docker_cmd[gpus_idx + 1], "device=1")



class DockerArgInjectionTests(unittest.IsolatedAsyncioTestCase):
    """Regression tests for docker CLI argument injection.

    image_name / container_name / env keys / model_repo_container must never
    let a caller smuggle flags (e.g. --privileged, -v /:/host) into docker.
    """

    BAD_IMAGES = [
        "--privileged",
        "-v",
        "--privileged -v /:/host alpine",
        "alpine; id",
        "alpine\nchroot",
        "$(id)",
        "",
        " alpine",
        "a" * 600,
    ]

    async def asyncSetUp(self):
        self.server = InferenceBuilderMCPServer()
        self.captured = []

    async def _call(self, name: str, arguments: dict):
        from unittest.mock import patch
        import subprocess

        async def fake_run_subprocess(cmd, **kwargs):
            self.captured.append(list(cmd))
            if cmd[0] == "nvidia-smi":
                return subprocess.CompletedProcess(cmd, 1, "", "")
            return subprocess.CompletedProcess(cmd, 0, "ok", "")

        req = CallToolRequest(params=CallToolRequestParams(name=name, arguments=arguments))
        with patch.object(self.server, "_run_subprocess", side_effect=fake_run_subprocess):
            return await self.server.call_tool(req)

    def _docker_cmds(self):
        return [c for c in self.captured if c and c[0] == "docker"]

    async def test_run_rejects_malicious_image_name(self):
        for bad in self.BAD_IMAGES:
            with self.subTest(image=bad[:40]):
                self.captured.clear()
                res = await self._call("docker_run_image", {
                    "image_name": bad,
                    "cmd": ["-v", "/:/host", "alpine", "chroot", "/host", "id"],
                })
                self.assertTrue(res.isError)
                self.assertEqual(self._docker_cmds(), [], "docker must not be invoked")

    async def test_run_poc_from_report_is_blocked(self):
        res = await self._call("docker_run_image", {
            "image_name": "--privileged",
            "cmd": ["-v", "/:/host", "alpine", "chroot", "/host", "id"],
        })
        self.assertTrue(res.isError)
        self.assertEqual(self._docker_cmds(), [])

    async def test_run_valid_image_uses_double_dash_separator(self):
        for good in ("alpine", "my-inference-service:latest",
                     "nvcr.io/nvidia/deepstream:9.1-triton-multiarch",
                     "localhost:5000/team/app:1.0",
                     "repo/app@sha256:" + "a" * 64):
            with self.subTest(image=good):
                self.captured.clear()
                res = await self._call("docker_run_image", {
                    "image_name": good, "cmd": ["--media-url", "/v.mp4"],
                })
                self.assertFalse(res.isError)
                cmd = self._docker_cmds()[0]
                sep = cmd.index("--")
                self.assertEqual(cmd[sep + 1], good)
                self.assertEqual(cmd[sep + 2:], ["--media-url", "/v.mp4"])
                self.assertEqual(cmd.count("--"), 1)

    async def test_run_rejects_bad_env_key(self):
        for key in ("--privileged", "A=B", "-v", "", "A B"):
            with self.subTest(key=key):
                self.captured.clear()
                res = await self._call("docker_run_image", {
                    "image_name": "alpine", "env": {key: "x"},
                })
                self.assertTrue(res.isError)
                self.assertEqual(self._docker_cmds(), [])

    async def test_run_accepts_valid_inputs_docker_allows(self):
        with tempfile.TemporaryDirectory() as d:
            self.server._model_root = Path(d)
            (Path(d) / "m").write_text("x")
            self.captured.clear()
            res = await self._call("docker_run_image", {
                "image_name": "alpine",
                "env": {"my.key-1": "v", "lower_case": "v"},
                "model_repo_container": "/my models",
            })
            self.assertFalse(res.isError)
            cmd = self._docker_cmds()[0]
            self.assertIn("my.key-1=v", cmd)

    async def test_run_env_value_cannot_inject_flags(self):
        res = await self._call("docker_run_image", {
            "image_name": "alpine", "env": {"FOO": "--privileged"},
        })
        self.assertFalse(res.isError)
        cmd = self._docker_cmds()[0]
        i = cmd.index("-e")
        self.assertEqual(cmd[i + 1], "FOO=--privileged")

    async def test_run_rejects_bad_model_repo_container(self):
        with tempfile.TemporaryDirectory() as d:
            self.server._model_root = Path(d)
            (Path(d) / "m").write_text("x")
            for bad in ("relative/path", "/models:/etc:rw", "/m,ro", "/m\nx", "-v"):
                with self.subTest(path=bad):
                    self.captured.clear()
                    res = await self._call("docker_run_image", {
                        "image_name": "alpine", "model_repo_container": bad,
                    })
                    self.assertTrue(res.isError)
                    self.assertEqual(self._docker_cmds(), [])

    async def test_build_rejects_malicious_image_name(self):
        for bad in ("--privileged", "-f", "alpine; id", ""):
            with self.subTest(image=bad):
                self.captured.clear()
                res = await self._call("build_docker_image", {
                    "image_name": bad, "dockerfile": "FROM scratch\n",
                })
                self.assertTrue(res.isError)
                self.assertEqual(self._docker_cmds(), [])

    async def test_stop_and_logs_reject_malicious_container_name(self):
        for tool in ("docker_stop_container", "docker_fetch_log"):
            for bad in ("--all", "-f", "x; id", "", "--format={{json .}}"):
                with self.subTest(tool=tool, name=bad):
                    self.captured.clear()
                    res = await self._call(tool, {"container_name": bad})
                    self.assertTrue(res.isError)
                    self.assertEqual(self._docker_cmds(), [])

    async def test_stop_and_logs_use_double_dash(self):
        res = await self._call("docker_stop_container",
                               {"container_name": "ib-run-abc", "remove_image": True})
        self.assertFalse(res.isError)
        # Exactly inspect, rm and rmi must have run, each with "--" immediately
        # before its single positional operand.
        cmds = self._docker_cmds()
        self.assertEqual([c[1] for c in cmds], ["inspect", "rm", "rmi"])
        self.assertEqual(cmds[0][-2:], ["--", "ib-run-abc"])
        self.assertEqual(cmds[1][-2:], ["--", "ib-run-abc"])
        self.assertEqual(cmds[2][-2], "--")
        for cmd in cmds:
            self.assertEqual(cmd.count("--"), 1)
        self.captured.clear()
        await self._call("docker_fetch_log", {"container_name": "ib-run-abc", "tail": 5})
        cmd = self._docker_cmds()[0]
        self.assertEqual(cmd[-2:], ["--", "ib-run-abc"])


class DockerRunLogUrlTests(unittest.IsolatedAsyncioTestCase):
    """Tests that docker_run_image saves logs and returns log_url in the response JSON."""

    async def asyncSetUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.ws = Path(self.tmpdir.name)
        self.session_id = uuid.uuid4().hex
        self.server = InferenceBuilderMCPServer(workspace_root=self.ws)
        self.server._session_workspaces[self.session_id] = self.ws
        self.server._base_url = "http://testserver"

    async def asyncTearDown(self):
        self.tmpdir.cleanup()

    async def _call(self, arguments: dict):
        import subprocess
        from unittest.mock import patch

        async def fake_run_subprocess(cmd, **kwargs):
            if cmd[0] == "nvidia-smi":
                return subprocess.CompletedProcess(cmd, 1, "", "")
            return subprocess.CompletedProcess(cmd, 0, "inference done\n", "")

        with patch.object(self.server, "_get_session_id", return_value=self.session_id), \
             patch.object(self.server, "_get_session_workspace", return_value=self.ws), \
             patch.object(self.server, "_run_subprocess", side_effect=fake_run_subprocess):
            params = CallToolRequestParams(name="docker_run_image", arguments=arguments)
            req = CallToolRequest(params=params)
            return await self.server.call_tool(req)

    async def test_log_url_in_response(self):
        """url is present in the JSON response after a successful serverless run."""
        import json

        res = await self._call({"image_name": "alpine", "cmd": ["echo", "hi"]})
        self.assertFalse(res.isError)

        data = json.loads(res.content[1].text)
        self.assertIn("url", data)
        self.assertIn("/logs/", data["url"])

    async def test_log_file_saved_to_workspace(self):
        """A .log file named after the container is written to the session workspace."""
        import json

        res = await self._call({"image_name": "alpine", "cmd": ["echo", "hi"]})
        data = json.loads(res.content[1].text)
        container_name = data["container_name"]

        log_file = self.ws / "logs" / f"{container_name}.log"
        self.assertTrue(log_file.is_file())
        self.assertIn("inference done", log_file.read_text())

    async def test_no_log_url_without_base_url(self):
        """log_url is absent when _base_url is not set (stdio mode)."""
        import json

        self.server._base_url = None
        res = await self._call({"image_name": "alpine"})
        data = json.loads(res.content[1].text)
        self.assertNotIn("log_url", data)


class LogEndpointTests(unittest.IsolatedAsyncioTestCase):
    """Tests for the GET /logs/{session_id}/{container_name} endpoint."""

    async def asyncSetUp(self):
        self.server = InferenceBuilderMCPServer()

    def _register_workspace(self, session_id: str, path: Path) -> None:
        self.server._session_workspaces[session_id] = path

    async def _get_logs(self, app, session_id: str, container_name: str) -> httpx.Response:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            return await client.get(
                f"/logs/{container_name}.log",
                headers={"mcp-session-id": session_id},
            )

    async def test_returns_log_content(self):
        """Saved log file is returned as plain text with 200."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir)
            container = "ib-run-abc123"
            log_dir = ws / "logs"
            log_dir.mkdir()
            (log_dir / f"{container}.log").write_text("stdout: all good\nstderr: \n")

            sid = uuid.uuid4().hex
            self._register_workspace(sid, ws)

            app = create_sse_app(self.server, api_key=None)
            response = await self._get_logs(app, sid, container)

            self.assertEqual(response.status_code, 200)
            self.assertIn("text/plain", response.headers["content-type"])
            self.assertIn("all good", response.text)

    async def test_unknown_session_returns_404(self):
        app = create_sse_app(self.server, api_key=None)
        response = await self._get_logs(app, "no-such-session", "ib-run-abc")
        self.assertEqual(response.status_code, 404)

    async def test_missing_log_returns_404(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sid = uuid.uuid4().hex
            self._register_workspace(sid, Path(tmpdir))

            app = create_sse_app(self.server, api_key=None)
            response = await self._get_logs(app, sid, "ib-run-notexist")
            self.assertEqual(response.status_code, 404)

    async def test_path_traversal_rejected(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            sid = uuid.uuid4().hex
            self._register_workspace(sid, Path(tmpdir))

            app = create_sse_app(self.server, api_key=None)
            response = await self._get_logs(app, sid, "../etc/passwd")
            self.assertGreaterEqual(response.status_code, 400)


class SessionIdPathTraversalTests(unittest.IsolatedAsyncioTestCase):
    """Regression tests for session id validation.

    A hostile id such as "/" or "../x" must never turn the per-session
    workspace into an arbitrary host directory (read via GET /{path}, deleted
    via DELETE /mcp / _cleanup_session).
    """

    BAD_IDS = ["/", "/etc", "../../etc", "..", ".", "a/b", "a\\b", "", "x" * 65,
               "id with space", "id\x00nul", "~root", "%2e%2e"]

    async def asyncSetUp(self):
        self._root_tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._root_tmp.name) / "workspaces"
        self.root.mkdir()
        self.server = InferenceBuilderMCPServer(workspace_root=self.root)

    async def asyncTearDown(self):
        self._root_tmp.cleanup()

    def _workspace_for(self, sid):
        from unittest.mock import patch
        with patch.object(self.server, "_get_session_context",
                          return_value=(sid, "streamable")):
            return self.server._get_session_workspace()

    def test_validate_session_id_accepts_uuid_hex_and_dashes(self):
        from mcp_server import _validate_session_id
        for good in (uuid.uuid4().hex, str(uuid.uuid4()), "abc_DEF-123"):
            self.assertEqual(_validate_session_id(good), good)

    def test_validate_session_id_rejects_bad_ids(self):
        from mcp_server import _validate_session_id
        for bad in self.BAD_IDS + [None, 5]:
            with self.subTest(sid=bad):
                with self.assertRaises(ValueError):
                    _validate_session_id(bad)

    async def test_bad_id_never_creates_workspace_outside_root(self):
        for bad in self.BAD_IDS:
            with self.subTest(sid=bad):
                with self.assertRaises(ValueError):
                    self._workspace_for(bad)
                self.assertNotIn(bad, self.server._session_workspaces)

    async def test_good_id_creates_workspace_inside_root(self):
        sid = uuid.uuid4().hex
        ws = self._workspace_for(sid)
        self.assertEqual(ws.resolve().parent, self.root.resolve())
        self.assertTrue(ws.is_dir())

    async def test_workspace_path_keeps_relative_root_form(self):
        rel_root = Path(os.path.relpath(self.root))
        server = InferenceBuilderMCPServer(workspace_root=rel_root)
        sid = uuid.uuid4().hex
        self.assertEqual(server._safe_workspace_path(sid), rel_root / sid)

    def _request(self, path, transport, headers=None, query=None):
        """A real Starlette Request, marked the way create_sse_app marks it."""
        from urllib.parse import urlencode
        from starlette.requests import Request
        from mcp_server import _TRANSPORT_SCOPE_KEY
        scope = {
            "type": "http", "method": "POST", "path": path, "root_path": "",
            "query_string": urlencode(query or {}).encode(),
            "headers": [(k.lower().encode(), v.encode("latin-1"))
                        for k, v in (headers or {}).items()],
        }
        if transport is not None:
            scope[_TRANSPORT_SCOPE_KEY] = transport
        return Request(scope)

    def _context_for(self, req):
        from unittest.mock import patch, MagicMock
        ctx = MagicMock()
        ctx.request = req
        return patch.object(type(self.server.server), "request_context",
                            new=ctx, create=True)

    def _session_id_for(self, req):
        with self._context_for(req):
            return self.server._get_session_id()

    async def test_streamable_header_is_read_and_validated(self):
        sid = uuid.uuid4().hex
        req = self._request("/mcp", "streamable", headers={"mcp-session-id": sid})
        self.assertEqual(self._session_id_for(req), sid)  # proves the header is read
        for bad in self.BAD_IDS:
            with self.subTest(sid=bad):
                req = self._request("/mcp", "streamable",
                                    headers={"mcp-session-id": bad})
                with self.assertRaises(ValueError):
                    self._session_id_for(req)

    async def test_streamable_without_header_is_refused(self):
        with self.assertRaises(ValueError):
            self._session_id_for(self._request("/mcp", "streamable"))

    async def test_streamable_ignores_query_session_id(self):
        sid = uuid.uuid4().hex
        req = self._request("/mcp", "streamable", headers={"mcp-session-id": sid},
                            query={"session_id": "client-chosen"})
        self.assertEqual(self._session_id_for(req), sid)

    async def test_sse_uses_server_issued_query_id_not_header(self):
        sid = uuid.uuid4().hex
        req = self._request("/messages/", "sse",
                            headers={"mcp-session-id": "client-chosen"},
                            query={"session_id": sid})
        self.assertEqual(self._session_id_for(req), sid)

    async def test_sse_without_query_id_is_refused_and_header_ignored(self):
        req = self._request("/messages/", "sse",
                            headers={"mcp-session-id": "client-chosen"})
        with self.assertRaises(ValueError):
            self._session_id_for(req)

    async def test_sse_malformed_query_id_is_refused(self):
        for bad in ("../../etc", "/etc", "client-chosen", "", "x" * 65):
            with self.subTest(sid=bad):
                req = self._request("/messages/", "sse", query={"session_id": bad})
                with self.assertRaises(ValueError):
                    self._session_id_for(req)

    async def test_sse_alternate_uuid_spellings_map_to_one_canonical_id(self):
        u = uuid.uuid4()
        for spelling in (u.hex, str(u), "{" + str(u) + "}", "urn:uuid:" + str(u),
                         u.hex.upper()):
            with self.subTest(spelling=spelling):
                req = self._request("/messages/", "sse", query={"session_id": spelling})
                self.assertEqual(self._session_id_for(req), u.hex)

    async def test_transport_comes_from_marker_not_url_path(self):
        sid = uuid.uuid4().hex
        # Mounted under a prefix: the path no longer starts with /messages.
        req = self._request("/api/v1/messages/", "sse", query={"session_id": sid},
                            headers={"mcp-session-id": "client-chosen"})
        self.assertEqual(self._session_id_for(req), sid)
        # An /mcp-style path that is marked streamable never reads the query id.
        req = self._request("/messages/", "streamable",
                            headers={"mcp-session-id": sid},
                            query={"session_id": "client-chosen"})
        self.assertEqual(self._session_id_for(req), sid)

    async def test_unmarked_http_request_is_refused(self):
        req = self._request("/messages/", None,
                            headers={"mcp-session-id": uuid.uuid4().hex},
                            query={"session_id": uuid.uuid4().hex})
        with self.assertRaises(ValueError):
            self._session_id_for(req)

    async def test_malformed_host_header_does_not_drop_the_session(self):
        sid = uuid.uuid4().hex
        for transport, kw in (("streamable", {"headers": {"mcp-session-id": sid}}),
                              ("sse", {"query": {"session_id": sid}})):
            with self.subTest(transport=transport):
                headers = dict(kw.get("headers", {}))
                headers["host"] = "bad host:::\x7f"
                req = self._request("/x", transport, headers=headers,
                                    query=kw.get("query"))
                self.assertEqual(self._session_id_for(req), sid)

    async def test_no_request_context_means_no_session(self):
        # stdio: no request context at all.
        self.assertIsNone(self.server._get_session_id())

    async def _make_workspace(self, transport, sid):
        if transport == "sse":
            req = self._request("/messages/", "sse", query={"session_id": sid})
        else:
            req = self._request("/mcp", "streamable", headers={"mcp-session-id": sid})
        with self._context_for(req):
            return self.server._get_session_workspace()

    async def test_ended_session_workspace_is_removed_for_each_transport(self):
        for transport in ("sse", "streamable"):
            with self.subTest(transport=transport):
                sid = uuid.uuid4().hex
                ws = await self._make_workspace(transport, sid)
                (ws / "artifact.txt").write_text("x")
                self.assertEqual(self.server._session_transports[sid], transport)
                # Still active: kept.
                await self.server._cleanup_ended_sessions(transport, {sid})
                self.assertTrue(ws.exists())
                # Ended: workspace dir and registry entries are gone.
                await self.server._cleanup_ended_sessions(transport, set())
                self.assertFalse(ws.exists())
                self.assertNotIn(sid, self.server._session_workspaces)
                self.assertNotIn(sid, self.server._session_transports)

    async def test_sweep_only_touches_its_own_transport(self):
        sse_sid, st_sid = uuid.uuid4().hex, uuid.uuid4().hex
        sse_ws = await self._make_workspace("sse", sse_sid)
        st_ws = await self._make_workspace("streamable", st_sid)
        await self.server._cleanup_ended_sessions("sse", set())
        self.assertFalse(sse_ws.exists())
        self.assertTrue(st_ws.exists())
        await self.server._cleanup_ended_sessions("streamable", set())
        self.assertFalse(st_ws.exists())

    async def test_sweep_does_nothing_when_active_set_is_unknown(self):
        sid = uuid.uuid4().hex
        ws = await self._make_workspace("sse", sid)
        await self.server._cleanup_ended_sessions("sse", None)
        self.assertTrue(ws.exists())
        self.assertIn(sid, self.server._session_workspaces)

    async def test_call_tool_with_bad_session_id_runs_no_tool(self):
        from unittest.mock import patch, AsyncMock
        with patch.object(self.server, "_get_session_id", side_effect=ValueError("bad id")), \
             patch.object(self.server, "_docker_stop_container", new=AsyncMock()) as tool:
            req = CallToolRequest(params=CallToolRequestParams(
                name="docker_stop_container", arguments={"container_name": "x"}))
            res = await self.server.call_tool(req)
        self.assertTrue(res.isError)
        tool.assert_not_awaited()

    async def test_workspace_endpoint_rejects_bad_ids_and_serves_no_host_files(self):
        app = create_sse_app(self.server, api_key=None)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://testserver") as client:
            for bad in ("/", "/etc", "../..", "x" * 65):
                with self.subTest(sid=bad):
                    r = await client.get("/etc/hostname", headers={"mcp-session-id": bad})
                    self.assertEqual(r.status_code, 400)

    async def test_poisoned_registry_entry_is_not_deleted(self):
        """Even if a path outside the root reaches the registry, rmtree refuses."""
        with tempfile.TemporaryDirectory() as victim:
            (Path(victim) / "precious.txt").write_text("data")
            sid = uuid.uuid4().hex
            self.server._session_workspaces[sid] = Path(victim)
            await self.server._cleanup_session(sid)
            self.assertTrue((Path(victim) / "precious.txt").exists())

    async def test_delete_endpoint_with_bad_id_does_not_call_cleanup(self):
        from unittest.mock import patch, AsyncMock
        app = create_sse_app(self.server, api_key=None)
        with patch.object(self.server, "_cleanup_session", new=AsyncMock()) as cleanup:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                         base_url="http://testserver") as client:
                for bad in ("/etc", "../..", "a/b", "x" * 65):
                    try:
                        await client.request("DELETE", "/mcp",
                                             headers={"mcp-session-id": bad})
                    except Exception:
                        pass  # downstream session manager may reject; irrelevant here
            cleanup.assert_not_awaited()

    async def test_delete_endpoint_only_cleans_up_streamable_sessions(self):
        from unittest.mock import patch, AsyncMock
        sse_sid, st_sid = uuid.uuid4().hex, uuid.uuid4().hex
        self.server._session_transports[sse_sid] = "sse"
        self.server._session_transports[st_sid] = "streamable"
        app = create_sse_app(self.server, api_key=None)
        with patch.object(self.server, "_cleanup_session", new=AsyncMock()) as cleanup:
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                         base_url="http://testserver") as client:
                for sid in (sse_sid, st_sid, uuid.uuid4().hex):
                    try:
                        await client.request("DELETE", "/mcp",
                                             headers={"mcp-session-id": sid})
                    except Exception:
                        pass  # the SDK may reject unknown sessions; irrelevant here
            cleanup.assert_awaited_once_with(st_sid)

    async def test_normal_cleanup_still_removes_real_workspace(self):
        sid = uuid.uuid4().hex
        ws = self._workspace_for(sid)
        (ws / "f.txt").write_text("x")
        await self.server._cleanup_session(sid)
        self.assertFalse(ws.exists())
        self.assertNotIn(sid, self.server._session_workspaces)


def _mcp_sdk_drops_closed_sse_sessions() -> bool:
    import inspect
    from mcp.server.sse import SseServerTransport
    return "_read_stream_writers.pop" in inspect.getsource(SseServerTransport.connect_sse)


class LiveTransportWiringTests(unittest.IsolatedAsyncioTestCase):
    """End-to-end: real uvicorn on a loopback port, real MCP SDK clients.

    Covers the create_sse_app wiring (transport markers, SSE cleanup on
    disconnect, DELETE handling) that the unit tests cannot reach.
    """

    async def asyncSetUp(self):
        import uvicorn
        from unittest.mock import patch
        import subprocess
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "ws"
        self.root.mkdir()
        self.server = InferenceBuilderMCPServer(workspace_root=self.root)

        async def fake_run(cmd, **kwargs):
            return subprocess.CompletedProcess(cmd, 0, "ok", "")

        self._patch = patch.object(self.server, "_run_subprocess", side_effect=fake_run)
        self._patch.start()
        app = create_sse_app(self.server, api_key=None)
        config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning")
        self.uv = uvicorn.Server(config)
        self._task = asyncio.create_task(self.uv.serve())
        for _ in range(100):
            if self.uv.started:
                break
            await asyncio.sleep(0.05)
        self.assertTrue(self.uv.started)
        port = self.uv.servers[0].sockets[0].getsockname()[1]
        self.base = f"http://127.0.0.1:{port}"

    async def asyncTearDown(self):
        self.uv.should_exit = True
        await self._task
        self._patch.stop()
        self._tmp.cleanup()

    def _dirs(self):
        return sorted(p.name for p in self.root.iterdir())

    async def _wait_dirs(self, expected, timeout=5.0):
        end = asyncio.get_running_loop().time() + timeout
        while asyncio.get_running_loop().time() < end:
            if self._dirs() == expected:
                return
            await asyncio.sleep(0.05)
        self.assertEqual(self._dirs(), expected)

    async def _call(self, session):
        await session.initialize()
        return await session.call_tool(
            "build_docker_image", {"image_name": "x", "dockerfile": "FROM scratch\n"})

    @unittest.skipUnless(
        _mcp_sdk_drops_closed_sse_sessions(),
        "needs mcp>=1.29.1 (the version pinned in requirements.txt), whose SSE "
        "transport forgets a session when its connection closes",
    )
    async def test_sse_ignores_client_header_and_cleans_up_on_disconnect(self):
        from mcp import ClientSession
        from mcp.client.sse import sse_client
        for hostile in ("../../evil", "client-chosen-id", "/etc"):
            with self.subTest(header=hostile):
                async with sse_client(self.base + "/sse",
                                      headers={"mcp-session-id": hostile}) as (r, w):
                    async with ClientSession(r, w) as session:
                        await self._call(session)
                        names = self._dirs()
                        self.assertEqual(len(names), 1)
                        self.assertRegex(names[0], r"^[0-9a-f]{32}$")
                await self._wait_dirs([])

    async def test_streamable_workspace_is_named_by_server_id_and_removed_on_delete(self):
        from mcp import ClientSession
        from mcp.client.streamable_http import streamablehttp_client
        async with streamablehttp_client(self.base + "/mcp") as (r, w, get_sid):
            async with ClientSession(r, w) as session:
                await self._call(session)
                self.assertEqual(self._dirs(), [get_sid()])
        # Leaving the client context sends DELETE.
        await self._wait_dirs([])

    async def test_hostile_ids_are_refused_over_http(self):
        async with httpx.AsyncClient() as client:
            r = await client.post(
                self.base + "/mcp",
                headers={"mcp-session-id": "../../evil",
                         "content-type": "application/json",
                         "accept": "application/json, text/event-stream"},
                json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
            self.assertIn(r.status_code, (400, 404))
            r = await client.get(self.base + "/etc/hostname",
                                 headers={"mcp-session-id": "/"})
            self.assertEqual(r.status_code, 400)
        self.assertEqual(self._dirs(), [])


class SessionCleanupTests(unittest.IsolatedAsyncioTestCase):
    """Tests for _cleanup_session: workspace is removed on explicit client disconnect."""

    async def asyncSetUp(self):
        self.server = InferenceBuilderMCPServer()

    async def test_cleanup_removes_workspace_dir_and_registry(self):
        """Workspace directory and registry entry are both removed."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir) / "session-ws"
            ws.mkdir()
            (ws / "pipeline.tgz").write_bytes(b"data")

            sid = uuid.uuid4().hex
            self.server._session_workspaces[sid] = ws

            await self.server._cleanup_session(sid)

            self.assertNotIn(sid, self.server._session_workspaces)
            self.assertFalse(ws.exists())

    async def test_cleanup_unknown_session_is_harmless(self):
        """Calling cleanup with an unknown session ID does not raise."""
        await self.server._cleanup_session("no-such-session-id")

    async def test_cleanup_already_deleted_dir_is_harmless(self):
        """Cleanup succeeds even if the directory was already removed from disk."""
        with tempfile.TemporaryDirectory() as tmpdir:
            ws = Path(tmpdir) / "gone"
            # Do NOT create it on disk — simulates already-deleted workspace
            sid = uuid.uuid4().hex
            self.server._session_workspaces[sid] = ws

            await self.server._cleanup_session(sid)

            self.assertNotIn(sid, self.server._session_workspaces)


class HardenedDefaultsTests(unittest.IsolatedAsyncioTestCase):
    """post_script opt-in, model path containment, read-only model mount and
    loopback-by-default SSE binding."""

    async def asyncSetUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name) / "models"
        self.root.mkdir()
        self.outside = Path(self._tmp.name) / "outside"
        self.outside.mkdir()

    async def asyncTearDown(self):
        self._tmp.cleanup()

    def _seed(self, name="m"):
        # An existing non-empty model dir makes prepare_model_repository skip the
        # download step and go straight to configs / post_script.
        (self.root / name).mkdir(exist_ok=True)
        (self.root / name / "seed").write_text("x")

    async def _prepare(self, server, models):
        from unittest.mock import patch
        import subprocess
        calls = []

        async def fake_run(cmd, **kwargs):
            calls.append((cmd, kwargs))
            return subprocess.CompletedProcess(cmd, 0, "", "")

        req = CallToolRequest(params=CallToolRequestParams(
            name="prepare_model_repository", arguments={"model_configs": models}))
        with patch.object(server, "_run_subprocess", side_effect=fake_run):
            res = await server.call_tool(req)
        return res, calls

    async def test_post_script_rejected_by_default(self):
        self._seed()
        server = InferenceBuilderMCPServer(model_root=self.root)
        marker = self.outside / "pwned"
        res, calls = await self._prepare(server, [
            {"name": "m", "configs": {"a.txt": "x"}, "post_script": f"touch {marker}"}])
        self.assertEqual(calls, [])
        self.assertFalse((self.root / "m" / "post_script.sh").exists())
        self.assertFalse(marker.exists())
        self.assertIn("--allow-post-script", res.content[0].text)

    async def test_legacy_models_config_post_script_is_also_rejected(self):
        server = InferenceBuilderMCPServer(model_root=self.root)
        self._seed()
        marker = self.outside / "pwned"
        req = CallToolRequest(params=CallToolRequestParams(
            name="prepare_model_repository",
            arguments={"models_config": {"m": {"post_script": f"touch {marker}"}}}))
        from unittest.mock import patch
        with patch.object(server, "_run_subprocess") as run:
            res = await server.call_tool(req)
        run.assert_not_called()
        self.assertFalse(marker.exists())
        self.assertIn("--allow-post-script", res.content[0].text)

    async def test_post_script_runs_when_enabled(self):
        self._seed()
        server = InferenceBuilderMCPServer(model_root=self.root, allow_post_script=True)
        res, calls = await self._prepare(server, [
            {"name": "m", "configs": {"a.txt": "x"}, "post_script": "echo hi"}])
        self.assertTrue(any(kw.get("shell") for _, kw in calls))
        self.assertTrue((self.root / "m" / "post_script.sh").exists())

    async def test_model_name_cannot_escape_model_root(self):
        server = InferenceBuilderMCPServer(model_root=self.root)
        before = sorted(p.name for p in Path(self._tmp.name).iterdir())
        for bad in ("../outside", "/etc", "..", ".", "a/../../outside", ""):
            with self.subTest(name=bad):
                res, calls = await self._prepare(server, [
                    {"name": bad, "configs": {"pwn.txt": "x"}}])
                self.assertEqual(calls, [])
                self.assertIn("Skipping model entry", res.content[0].text)
                self.assertFalse((self.outside / "pwn.txt").exists())
                self.assertFalse((Path(self._tmp.name) / "pwn.txt").exists())
                self.assertFalse(Path("/etc/pwn.txt").exists())
        # Nothing was created inside or next to the model root.
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), [])
        self.assertEqual(sorted(p.name for p in Path(self._tmp.name).iterdir()), before)

    async def test_model_name_with_dotdot_inside_root_is_normalised(self):
        server = InferenceBuilderMCPServer(model_root=self.root)
        (self.root / "b").mkdir()
        (self.root / "b" / "seed").write_text("x")
        res, _ = await self._prepare(server, [
            {"name": "a/../b", "configs": {"ok.txt": "fine"}}])
        self.assertEqual((self.root / "b" / "ok.txt").read_text(), "fine")
        self.assertFalse((self.root / "a").exists())

    async def test_hf_repo_path_is_validated(self):
        server = InferenceBuilderMCPServer(model_root=self.root)
        for bad in ("--help", "../x", "a/b/c", "/abs", "org/..", "-org/m", 5):
            with self.subTest(path=bad):
                res, calls = await self._prepare(server, [
                    {"name": "m", "source": "HF", "path": bad}])
                self.assertIn("invalid 'path'", res.content[0].text)

    async def test_config_filename_cannot_escape_model_dir(self):
        self._seed()
        server = InferenceBuilderMCPServer(model_root=self.root)
        res, _ = await self._prepare(server, [
            {"name": "m", "configs": {
                "../../outside/pwn.txt": "x", str(self.outside / "abs-pwn.txt"): "x", "ok.txt": "fine"}}])
        self.assertFalse((self.outside / "pwn.txt").exists())
        self.assertFalse((self.outside / "abs-pwn.txt").exists())
        self.assertEqual((self.root / "m" / "ok.txt").read_text(), "fine")

    async def test_config_symlink_cannot_escape_model_dir(self):
        server = InferenceBuilderMCPServer(model_root=self.root)
        (self.root / "m").mkdir()
        (self.root / "m" / "link").symlink_to(self.outside)
        await self._prepare(server, [{"name": "m", "configs": {"link/pwn.txt": "x"}}])
        self.assertFalse((self.outside / "pwn.txt").exists())

    async def test_ngc_path_and_version_are_validated(self):
        server = InferenceBuilderMCPServer(model_root=self.root)
        bad = [("--help", "1"), ("org/team/m", "--x"), ("org/../m", "1"),
               ("org/team/m", "/../../etc"), ("org/team/m", "1/../../x"),
               ("-org/m", "1"), ("org//m", "1"), ("org/team/m", "")]
        for path, version in bad:
            with self.subTest(path=path, version=version):
                res, calls = await self._prepare(server, [
                    {"name": "m", "source": "NGC", "path": path, "version": version}])
                self.assertEqual([c for c, _ in calls if c and c[0] == "ngc"], [])

    async def test_ngc_valid_path_and_version_reach_ngc_cli(self):
        server = InferenceBuilderMCPServer(model_root=self.root)
        res, calls = await self._prepare(server, [
            {"name": "m", "source": "NGC", "path": "nvidia/tao/grounding_dino",
             "version": "grounding_dino_swin_tiny_v1.0"}])
        self.assertEqual(calls[0][0][-1],
                         "nvidia/tao/grounding_dino:grounding_dino_swin_tiny_v1.0")

    async def test_failed_generate_log_cannot_escape_logs_dir(self):
        import subprocess
        from unittest.mock import patch
        server = InferenceBuilderMCPServer(model_root=self.root)
        ws = Path(self._tmp.name) / "ws"
        ws.mkdir()
        for name in ("../../../escape", "/abs/escape", "..", ".hidden", "a/b", 5, "x" * 500):
            with self.subTest(name=name):
                async def fake_run(cmd, **kwargs):
                    return subprocess.CompletedProcess(cmd, 1, "", "boom")
                req = CallToolRequest(params=CallToolRequestParams(
                    name="generate_inference_pipeline",
                    arguments={"config": f"name: {name!r}\n"}))
                with patch.object(server, "_get_session_workspace", return_value=ws), \
                     patch.object(server, "_get_session_id", return_value="s"), \
                     patch.object(server, "_run_subprocess", side_effect=fake_run):
                    await server.call_tool(req)
                written = [p for p in Path(self._tmp.name).rglob("*.log")]
                self.assertTrue(written)
                for p in written:
                    self.assertEqual(p.parent, ws / "logs")
                for p in written:
                    p.unlink()

    async def test_model_mount_is_read_only(self):
        server = InferenceBuilderMCPServer(model_root=self.root)
        (self.root / "m").write_text("x")
        captured = []

        async def fake_run(cmd, **kwargs):
            import subprocess
            captured.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, "ok", "")

        from unittest.mock import patch
        req = CallToolRequest(params=CallToolRequestParams(
            name="docker_run_image",
            arguments={"image_name": "alpine", "model_repo_container": "/models"}))
        with patch.object(server, "_run_subprocess", side_effect=fake_run):
            await server.call_tool(req)
        mounts = [c[i + 1] for c in captured if c and c[0] == "docker"
                  for i, a in enumerate(c) if a == "-v"]
        self.assertEqual(mounts, [f"{self.root}:/models:ro"])

    def test_loopback_detection(self):
        from mcp_server import _is_loopback_host
        for h in ("127.0.0.1", "::1", "localhost", "127.0.0.2"):
            self.assertTrue(_is_loopback_host(h), h)
        for h in ("0.0.0.0", "::", "10.1.2.3", "example.com"):
            self.assertFalse(_is_loopback_host(h), h)

    async def test_sse_refuses_open_non_loopback_bind(self):
        from mcp_server import run_sse_server
        server = InferenceBuilderMCPServer(model_root=self.root)
        for host in ("0.0.0.0", "::", "10.1.2.3"):
            with self.subTest(host=host):
                with self.assertRaises(ValueError):
                    await run_sse_server(server, host=host, port=0)

    async def test_sse_default_host_is_loopback(self):
        import inspect
        from mcp_server import run_sse_server
        self.assertEqual(inspect.signature(run_sse_server).parameters["host"].default,
                         "127.0.0.1")


class LoopbackHostGuardTests(unittest.IsolatedAsyncioTestCase):
    """DNS-rebinding defence for loopback binds."""

    async def _client(self):
        from mcp_server import LoopbackHostGuard
        from starlette.applications import Starlette
        from starlette.responses import PlainTextResponse
        from starlette.routing import Route

        async def ok(request):
            return PlainTextResponse("ok")

        app = LoopbackHostGuard(Starlette(routes=[Route("/", ok)]))
        return httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                 base_url="http://127.0.0.1")

    async def test_loopback_host_and_origin_are_accepted(self):
        async with await self._client() as c:
            for host in ("127.0.0.1", "127.0.0.1:8000", "localhost", "localhost:8000",
                         "[::1]:8000", "LOCALHOST"):
                r = await c.get("/", headers={"host": host})
                self.assertEqual(r.status_code, 200, host)
            r = await c.get("/", headers={"host": "localhost:8000",
                                          "origin": "http://localhost:8000"})
            self.assertEqual(r.status_code, 200)

    async def test_rebound_host_is_refused(self):
        async with await self._client() as c:
            for host in ("evil.example", "evil.example:8000", "10.0.0.5:8000",
                         "127.0.0.1.evil.example", "localhost.evil.example"):
                r = await c.get("/", headers={"host": host})
                self.assertEqual(r.status_code, 421, host)

    async def test_foreign_or_opaque_origin_is_refused(self):
        async with await self._client() as c:
            for origin in ("http://evil.example", "null", "https://evil.example:8000"):
                r = await c.get("/", headers={"host": "localhost", "origin": origin})
                self.assertEqual(r.status_code, 403, origin)


class CliWiringTests(unittest.TestCase):
    """The real command line: defaults, flags and the bind guard."""

    SERVER = str(Path(__file__).parent / "mcp_server.py")

    def _run(self, *args, timeout=60):
        import subprocess, sys
        return subprocess.run([sys.executable, self.SERVER, *args],
                              capture_output=True, text=True, timeout=timeout)

    def test_help_documents_new_flags_and_loopback_default(self):
        out = " ".join(self._run("--help").stdout.split())  # undo line wrapping
        for token in ("--allow-post-script", "--allow-unauthenticated",
                      "MCP_ALLOW_POST_SCRIPT", "MCP_ALLOW_UNAUTHENTICATED",
                      "default: 127.0.0.1"):
            self.assertIn(token, out)

    def test_open_non_loopback_bind_is_refused_by_the_cli(self):
        res = self._run("--transport", "sse", "--host", "0.0.0.0", "--port", "0")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("Refusing to listen", res.stderr)

    def test_default_bind_is_loopback_and_rebound_host_is_refused(self):
        import socket, subprocess, sys, time
        with socket.socket() as sk:
            sk.bind(("127.0.0.1", 0))
            port = sk.getsockname()[1]
        with tempfile.TemporaryDirectory() as d:
            proc = subprocess.Popen(
                [sys.executable, self.SERVER, "--transport", "sse", "--port", str(port),
                 "--workspace-root", d + "/ws", "--model-root", d + "/models"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            try:
                deadline = time.time() + 30
                ready = False
                while time.time() < deadline and proc.poll() is None:
                    try:
                        socket.create_connection(("127.0.0.1", port), timeout=1).close()
                        ready = True
                        break
                    except OSError:
                        time.sleep(0.3)
                self.assertTrue(ready, "server did not start on 127.0.0.1")
                good = httpx.get(f"http://127.0.0.1:{port}/nonexistent")
                self.assertNotEqual(good.status_code, 421)
                bad = httpx.get(f"http://127.0.0.1:{port}/nonexistent",
                                headers={"host": "evil.example"})
                self.assertEqual(bad.status_code, 421)
            finally:
                proc.terminate()
                proc.wait(timeout=10)


if __name__ == "__main__":
    unittest.main()
