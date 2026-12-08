"""Unit tests for nVIS Rust/Tauri desktop launcher and Python sidecar runner."""

import json
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any
from unittest.mock import patch

from nvis.launcher import NVisDesktopLauncher
from nvis.sidecar import NVisSidecarRunner
from tests.test_schemas_and_inspector import create_synthetic_nifti1_bytes


def test_sidecar_runner_starts_and_preloads_scene(tmp_path: Path) -> None:
    """Verify NVisSidecarRunner binds ephemeral loopback port and loads scene.

    Parameters
    ------------
    tmp_path: Path
        Pytest temporary directory fixture.

    Returns
    --------
        None: NoneType object
            Asserts HTTP scene endpoint and splash page are served cleanly.
    """
    vol_file: Path = tmp_path / "sub-01_T1w.nii"
    vol_file.write_bytes(create_synthetic_nifti1_bytes(8, 8, 8))

    runner: NVisSidecarRunner = NVisSidecarRunner(
        workspace_dir=tmp_path,
        files=[vol_file],
        slice_type="axial",
        crosshair_mni=(-24.0, -2.0, -20.0),
        port=0,
    )
    url: str = runner.start_background()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        assert url.startswith("http://127.0.0.1:")
        with opener.open(f"{url}/splash.html") as resp:
            assert resp.status == 200
            assert b"nVIS" in resp.read()

        with opener.open(f"{url}/api/scene") as resp:
            scene: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
            assert scene["slice_type"] == "axial"
            assert scene["crosshair_mni"] == [-24.0, -2.0, -20.0]
            assert scene["volumes"][0]["artifact_uri"] == str(vol_file.resolve())
    finally:
        runner.stop()


def test_sidecar_stdout_handshake_and_stdin_eof_exit(tmp_path: Path) -> None:
    """Verify sidecar emits NVIS_READY handshake and exits on stdin EOF.

    Parameters
    ------------
    tmp_path: Path
        Pytest temporary directory fixture.

    Returns
    --------
        None: NoneType object
            Asserts subprocess prints NVIS_READY URL and terminates cleanly.
    """
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "nvis.sidecar",
            "--workspace",
            str(tmp_path),
            "--port",
            "0",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        assert proc.stdout is not None
        ready_line: str = proc.stdout.readline().strip()
        assert ready_line.startswith("NVIS_READY http://127.0.0.1:")
    finally:
        if proc.stdin is not None:
            proc.stdin.close()
        exit_code: int = proc.wait(timeout=5.0)
        assert exit_code == 0


def test_desktop_launcher_argument_forwarding(tmp_path: Path) -> None:
    """Verify NVisDesktopLauncher constructs exact CLI args for nvis-desktop.

    Parameters
    ------------
    tmp_path: Path
        Pytest temporary directory fixture.

    Returns
    --------
        None: NoneType object
            Asserts workspace, file, overlay, surface, and MNI forwarding.
    """
    f1: Path = tmp_path / "anat.nii.gz"
    ov: Path = tmp_path / "stat.dscalar.nii"
    sf: Path = tmp_path / "L.surf.gii"
    fake_bin: Path = tmp_path / "nvis-desktop"
    fake_bin.write_text("#!/bin/sh\n", encoding="utf-8")

    launcher: NVisDesktopLauncher = NVisDesktopLauncher(
        workspace_dir=tmp_path,
        files=[f1],
        overlays=[ov],
        surfaces=[sf],
        slice_type="render3d",
        crosshair_mni=(-24.0, -2.0, -20.0),
    )
    args: list[str] = launcher.build_desktop_args(fake_bin)
    assert args[0] == str(fake_bin)
    assert "--workspace" in args
    assert "--file" in args and str(f1.resolve()) in args
    assert "--overlay" in args and str(ov.resolve()) in args
    assert "--surface" in args and str(sf.resolve()) in args
    assert "--view" in args and "render3d" in args
    assert "--mni" in args and "-24.0" in args

    with (
        patch.object(launcher, "find_desktop_binary", return_value=fake_bin),
        patch("nvis.launcher.subprocess.run") as mock_run,
    ):
        ok: bool = launcher.launch_desktop()
        assert ok is True
        mock_run.assert_called_once()
