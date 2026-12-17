"""Tests for the MCP endpoint served by the running nVIS app."""

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from nvis.server import NVisServer
from tests.test_schemas_and_inspector import create_synthetic_nifti1_bytes


def test_mcp_over_http_controls_running_app(tmp_path: Path) -> None:
    """Verify an MCP client can query atlases and drive the open window.

    Parameters
    ------------
    tmp_path: Path
        Pytest temporary directory fixture.

    Returns
    --------
        None: NoneType object
            Asserts MCP handshake, tool calls, viewer control, and rejection
            of requests coming from web pages.
    """
    nii_file: Path = tmp_path / "brain.nii"
    nii_file.write_bytes(create_synthetic_nifti1_bytes(8, 8, 8))
    viewer: NVisServer = NVisServer(host="127.0.0.1", port=0, workspace_dir=tmp_path)
    url: str = viewer.start() + "/mcp"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post(message: dict[str, Any], **headers: str) -> tuple[int, Any]:
        """Send one JSON-RPC message and return status and decoded body.

        Parameters
        ------------
        message: dict[str, Any]
            JSON-RPC message.
        **headers: str
            Extra HTTP headers.

        Returns
        --------
            tuple[int, Any]: tuple object
                HTTP status and parsed JSON body, or None when empty.
        """
        req = urllib.request.Request(
            url, data=json.dumps(message).encode(), headers=headers
        )
        with opener.open(req) as resp:
            body: bytes = resp.read()
            return resp.status, json.loads(body) if body else None

    def call(tool: str, arguments: dict[str, Any]) -> Any:
        """Call an MCP tool and decode its JSON text output.

        Parameters
        ------------
        tool: str
            Tool name.
        arguments: dict[str, Any]
            Tool arguments.

        Returns
        --------
            Any: object
                Decoded tool output.
        """
        _, body = post(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": tool, "arguments": arguments},
            }
        )
        assert "isError" not in body["result"], body
        return json.loads(body["result"]["content"][0]["text"])

    try:
        init_msg: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2025-03-26"},
        }
        _, init = post(init_msg)
        assert init["result"]["serverInfo"]["name"] == "nvis"
        assert init["result"]["protocolVersion"] == "2025-03-26"
        status, body = post({"jsonrpc": "2.0", "method": "notifications/initialized"})
        assert (status, body) == (202, None)

        hits = call(
            "query_mni_coordinate",
            {"x": -24, "y": -2, "z": -20, "include_neurosynth": False},
        )
        assert len(hits["fsl_anatomy"]["hits"]) > 0
        header = call("inspect_neuroimaging_header", {"path": str(nii_file)})
        assert header["shape"] == [8, 8, 8]

        call("push_viewer_scene", {"files": [str(nii_file)]})
        assert viewer.server is not None and viewer.server.active_scene is not None
        assert viewer.server.active_scene.volumes[0].name == "brain.nii"
        viewer.server.latest_selection = {"mni": [1.0, 2.0, 3.0]}
        assert call("get_viewer_selection", {}) == {"mni": [1.0, 2.0, 3.0]}

        for bad in ({"Origin": "https://example.com"}, {"Host": "example.com"}):
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                post(init_msg, **bad)
            assert exc_info.value.code == 403
    finally:
        viewer.stop()
