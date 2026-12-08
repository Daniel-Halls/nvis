"""Unit tests for the nVIS MCP stdio server and Typer CLI commands."""

import json
from pathlib import Path
from typing import Any

from typer.testing import CliRunner

from nvis.cli import NVisCLI
from nvis.mcp_server import NVisMCPServer
from nvis.server import NVisServer
from tests.test_schemas_and_inspector import create_synthetic_nifti1_bytes


def test_mcp_server_tools_and_live_scene_push(tmp_path: Path) -> None:
    """Verify MCP JSON-RPC lifecycle, FSL lookup, inspection, and viewer push.

    Parameters
    ------------
    tmp_path: Path
        Pytest temporary directory fixture.

    Returns
    --------
        None: NoneType object
            Asserts MCP initialize, tools/list, tools/call, and push_viewer_scene.
    """
    mcp: NVisMCPServer = NVisMCPServer()

    init_resp = mcp.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "nvis"

    list_resp = mcp.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert list_resp is not None
    tool_names: list[str] = [t["name"] for t in list_resp["result"]["tools"]]
    assert "query_mni_coordinate" in tool_names
    assert "search_fsl_brain_region" in tool_names
    assert "inspect_neuroimaging_header" in tool_names
    assert "push_viewer_scene" in tool_names
    assert "get_viewer_selection" in tool_names

    # Query MNI coordinate via MCP
    mni_out: dict[str, Any] = mcp.call_tool(
        "query_mni_coordinate",
        {"x": -24.0, "y": -2.0, "z": -20.0, "include_neurosynth": False},
    )
    assert len(mni_out["fsl_anatomy"]["hits"]) > 0

    # Inspect header via MCP
    nii_file: Path = tmp_path / "brain.nii"
    nii_file.write_bytes(create_synthetic_nifti1_bytes(8, 8, 8))
    hdr_out: dict[str, Any] = mcp.call_tool(
        "inspect_neuroimaging_header", {"path": str(nii_file)}
    )
    assert hdr_out["shape"] == [8, 8, 8]

    # Push scene to live NVisServer via MCP
    viewer: NVisServer = NVisServer(host="127.0.0.1", port=0, workspace_dir=tmp_path)
    viewer_url: str = viewer.start()
    try:
        push_res: dict[str, Any] = mcp.call_tool(
            "push_viewer_scene",
            {"files": [str(nii_file)], "viewer_url": viewer_url},
        )
        assert push_res["response"]["status"] == "ok"
        active = viewer.get_scene()
        assert active is not None
        assert active.volumes[0].artifact_uri == str(nii_file.resolve())
    finally:
        viewer.stop()


def test_cli_lookup_search_atlases_inspect_and_qa(tmp_path: Path) -> None:
    """Verify nVIS CLI commands run cleanly and output valid JSON/text.

    Parameters
    ------------
    tmp_path: Path
        Pytest temporary directory fixture.

    Returns
    --------
        None: NoneType object
            Asserts zero exit codes and expected JSON payloads.
    """
    runner: CliRunner = CliRunner()
    cli: NVisCLI = NVisCLI()

    ver_res = runner.invoke(cli.cli_app, ["--version"])
    assert ver_res.exit_code == 0
    assert "nvis version" in ver_res.output

    atl_res = runner.invoke(cli.cli_app, ["atlases", "--json"])
    assert atl_res.exit_code == 0
    atl_data = json.loads(atl_res.output)
    assert len(atl_data) == 20

    look_res = runner.invoke(
        cli.cli_app,
        ["lookup", "--no-neurosynth", "--json", "--", "-24", "-2", "-20"],
    )
    assert look_res.exit_code == 0
    look_data = json.loads(look_res.output)
    assert len(look_data["fsl_anatomy"]["hits"]) > 0

    search_res = runner.invoke(cli.cli_app, ["search", "Amygdala", "--json"])
    assert search_res.exit_code == 0
    search_data = json.loads(search_res.output)
    assert len(search_data) > 0

    nii_file: Path = tmp_path / "cli_test.nii"
    nii_file.write_bytes(create_synthetic_nifti1_bytes(10, 10, 10))
    insp_res = runner.invoke(cli.cli_app, ["inspect", str(nii_file), "--json"])
    assert insp_res.exit_code == 0
    insp_data = json.loads(insp_res.output)
    assert insp_data["shape"] == [10, 10, 10]

    qa_res = runner.invoke(
        cli.cli_app, ["qa", str(nii_file), "--out-dir", str(tmp_path / "qa")]
    )
    assert qa_res.exit_code == 0
    qa_data = json.loads(qa_res.output)
    assert Path(qa_data["snapshot_path"]).is_file()
