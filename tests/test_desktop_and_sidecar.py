"""Unit tests for nVIS Rust/Tauri desktop launcher and Python sidecar runner."""

import json
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from nvis.launcher import NVisDesktopLauncher, main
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


def test_nvis_command_only_opens_the_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify 'nvis' opens the window with files and rejects old subcommands.

    Parameters
    ------------
    tmp_path: Path
        Pytest temporary directory fixture.
    monkeypatch: pytest.MonkeyPatch
        Pytest attribute patching fixture.
    capsys: pytest.CaptureFixture[str]
        Pytest output capture fixture.

    Returns
    --------
        None: NoneType object
            Asserts forwarded arguments, exit codes, and the help message.
    """
    vol: Path = tmp_path / "anat.nii.gz"
    vol.write_bytes(b"x")
    fake_bin: Path = tmp_path / "nvis-desktop"
    monkeypatch.setattr(
        NVisDesktopLauncher, "find_desktop_binary", lambda self: fake_bin
    )

    with patch("nvis.launcher.subprocess.run") as mock_run:
        mock_run.return_value.returncode = 0
        for argv, forwarded in (
            ([], []),
            ([vol], ["--workspace", vol.parent.resolve(), "--file", vol.resolve()]),
        ):
            monkeypatch.setattr(sys, "argv", ["nvis", *map(str, argv)])
            with pytest.raises(SystemExit) as exc_info:
                main()
            assert exc_info.value.code == 0
            assert mock_run.call_args.args[0] == [str(fake_bin), *map(str, forwarded)]

        mock_run.reset_mock()
        monkeypatch.setattr(sys, "argv", ["nvis", "lookup"])
        with pytest.raises(SystemExit) as exc_info:
            main()
        assert exc_info.value.code == 2
        mock_run.assert_not_called()
    assert "nVIS is a desktop app" in capsys.readouterr().err
