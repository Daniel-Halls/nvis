"""Unit tests for file explorer, CIFTI surface pairing, SSH staging, and QA."""

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from nvis.file_explorer import LocalFileExplorer
from nvis.headless_qa import HeadlessQAGenerator
from nvis.range_server import ByteRangeHTTPServer
from tests.test_schemas_and_inspector import create_synthetic_nifti1_bytes


def test_file_explorer_classification_and_cifti_surface_pairing(
    tmp_path: Path,
) -> None:
    """Verify NIfTI/CIFTI/GIfTI/Tract classification and companion surface lookup.

    Parameters
    ------------
    tmp_path: Path
        Pytest temporary directory fixture.

    Returns
    --------
        None: NoneType object
            Asserts asset kinds and automatic L/R surface pairing for CIFTI.
    """
    explorer: LocalFileExplorer = LocalFileExplorer(default_dir=tmp_path)
    assert explorer.classify_file("sub-01_T1w.nii.gz") == "volume"
    assert explorer.classify_file("sub-01.dscalar.nii") == "cifti"
    assert explorer.classify_file("sub-01.dtseries.nii") == "cifti"
    assert explorer.classify_file("sub-01.dlabel.nii") == "cifti"
    assert explorer.classify_file("sub-01_hemi-L.func.gii") == "cifti"
    assert explorer.classify_file("sub-01_hemi-L.surf.gii") == "surface"
    assert explorer.classify_file("tracts.tck") == "tractography"
    assert explorer.classify_file("sub-01_qc.PNG") == "image"
    assert explorer.classify_file("readme.txt") == "other"

    left_surf: Path = tmp_path / "sub-01.L.midthickness.32k_fs_LR.surf.gii"
    right_surf: Path = tmp_path / "sub-01.R.midthickness.32k_fs_LR.surf.gii"
    cifti_file: Path = tmp_path / "sub-01.myelin.32k_fs_LR.dscalar.nii"
    left_func: Path = tmp_path / "sub-01.L.stat.func.gii"

    for p in (left_surf, right_surf, cifti_file, left_func):
        p.write_bytes(b"placeholder")

    bilateral_pairs: list[Path] = explorer.find_companion_surfaces(cifti_file)
    assert len(bilateral_pairs) == 2
    assert left_surf.resolve() in bilateral_pairs
    assert right_surf.resolve() in bilateral_pairs

    left_only_pairs: list[Path] = explorer.find_companion_surfaces(left_func)
    assert left_only_pairs == [left_surf.resolve()]

    listing: dict[str, Any] = explorer.list_directory(str(tmp_path))
    cifti_entry = next(
        e for e in listing["entries"] if e["name"] == cifti_file.name
    )
    assert cifti_entry["asset_kind"] == "cifti"
    assert cifti_entry["is_volume"] is True


def test_file_explorer_remote_ssh_staging(tmp_path: Path) -> None:
    """Verify remote SSH directory listing and volume staging cache behavior.

    Parameters
    ------------
    tmp_path: Path
        Pytest temporary directory fixture.

    Returns
    --------
        None: NoneType object
            Asserts mocked SSH listing and staging.
    """
    explorer: LocalFileExplorer = LocalFileExplorer(
        default_dir=tmp_path, cache_root=tmp_path / "cache"
    )
    remote_payload: dict[str, Any] = {
        "current_path": "/scratch/sub-01",
        "parent_path": "/scratch",
        "home_path": "/home/user",
        "workspace_path": "/scratch",
        "entries": [
            {
                "name": "sub-01.dscalar.nii",
                "path": "/scratch/sub-01/sub-01.dscalar.nii",
                "is_dir": False,
                "is_volume": True,
                "asset_kind": "cifti",
                "size_bytes": 2048,
                "size_formatted": "2.0 KB",
                "modified": "2026-12-08 12:00",
            }
        ],
    }

    class DummyProc:
        """Minimal CompletedProcess double for subprocess.run tests."""

        def __init__(self, code: int, out: str = "") -> None:
            """Initialize dummy process status and stdout.

            Parameters
            ------------
            code: int
                Exit code.
            out: str
                Stdout text. Defaults to ''.

            Returns
            --------
                None: NoneType object
                    Stores attributes.
            """
            self.returncode: int = code
            self.stdout: str = out
            self.stderr: str = ""

    with patch(
        "nvis.file_explorer.subprocess.run",
        return_value=DummyProc(0, json.dumps(remote_payload)),
    ):
        listing = explorer.list_directory("/scratch/sub-01", host="hpc-node")
        assert listing["host"] == "hpc-node"
        assert listing["entries"][0]["asset_kind"] == "cifti"

    def fake_cat(cmd: list[str], **kwargs: Any) -> DummyProc:
        """Write synthetic bytes into subprocess stdout file handle.

        Parameters
        ------------
        cmd: list[str]
            SSH command list.
        **kwargs: Any
            Subprocess keyword arguments.

        Returns
        --------
            DummyProc: DummyProc instance
                Simulated successful process.
        """
        out_f = kwargs.get("stdout")
        if out_f is not None:
            out_f.write(b"REMOTE_CIFTI_PAYLOAD")
        return DummyProc(0)

    with patch("nvis.file_explorer.subprocess.run", side_effect=fake_cat):
        staged: Path = explorer.stage_remote_volume(
            host="hpc-node", remote_path="/scratch/sub-01/sub-01.dscalar.nii"
        )
        assert staged.is_file()
        assert staged.read_bytes() == b"REMOTE_CIFTI_PAYLOAD"


def test_remote_listing_script_and_png_refetch(tmp_path: Path) -> None:
    """Verify the remote listing script finds PNGs and PNGs are never stale.

    Parameters
    ------------
    tmp_path: Path
        Pytest temporary directory fixture.

    Returns
    --------
        None: NoneType object
            Asserts PNG classification by the script that runs on the remote
            host, and that a regenerated remote PNG replaces the staged copy
            while volumes still come from cache.
    """
    remote_dir: Path = tmp_path / "remote"
    remote_dir.mkdir()
    (remote_dir / "qc.png").write_bytes(b"first")
    (remote_dir / "T1w.nii.gz").write_bytes(b"first")
    (remote_dir / "notes.txt").write_text("x", encoding="utf-8")

    explorer: LocalFileExplorer = LocalFileExplorer(
        default_dir=tmp_path, cache_root=tmp_path / "cache"
    )
    # Run the remote commands in a local shell, exactly as sshd would
    with patch(
        "nvis.file_explorer.SSHControlMasterPool.build_ssh_args",
        return_value=["sh", "-c"],
    ):
        listing = explorer.list_directory(str(remote_dir), host="hpc-node")
        kinds = {
            e["name"]: (e["asset_kind"], e["is_volume"])
            for e in listing["entries"]
        }
        assert kinds == {
            "qc.png": ("image", True),
            "T1w.nii.gz": ("volume", True),
            "notes.txt": ("other", False),
        }

        for name, expected in (("qc.png", b"second"), ("T1w.nii.gz", b"first")):
            remote_file: Path = remote_dir / name
            explorer.stage_remote_volume("hpc-node", str(remote_file))
            remote_file.write_bytes(b"second")
            staged: Path = explorer.stage_remote_volume(
                "hpc-node", str(remote_file)
            )
            assert staged.read_bytes() == expected


def test_range_server_and_headless_qa(tmp_path: Path) -> None:
    """Verify 206 Partial Content range serving and pure-Python QA PNG output.

    Parameters
    ------------
    tmp_path: Path
        Pytest temporary directory fixture.

    Returns
    --------
        None: NoneType object
            Asserts HTTP 206, 403 whitelist guard, and valid PNG generation.
    """
    allowed_dir: Path = tmp_path / "allowed"
    allowed_dir.mkdir()
    forbidden_dir: Path = tmp_path / "forbidden"
    forbidden_dir.mkdir()

    vol_file: Path = allowed_dir / "sub-01_T1w.nii"
    vol_bytes: bytes = create_synthetic_nifti1_bytes(16, 16, 16)
    vol_file.write_bytes(vol_bytes)
    secret_file: Path = forbidden_dir / "secret.dat"
    secret_file.write_text("secret", encoding="utf-8")

    server: ByteRangeHTTPServer = ByteRangeHTTPServer(
        host="127.0.0.1", port=0, allowed_roots=[allowed_dir]
    )
    server.start()
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        port: int = server.get_server_port()
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}{vol_file.resolve()}",
            headers={"Range": "bytes=0-15"},
        )
        with opener.open(req) as resp:
            assert resp.status == 206
            assert resp.read() == vol_bytes[:16]

        with pytest.raises(urllib.error.HTTPError) as exc_info:
            opener.open(f"http://127.0.0.1:{port}{secret_file.resolve()}")
        assert exc_info.value.code == 403
    finally:
        server.stop()

    qa_gen: HeadlessQAGenerator = HeadlessQAGenerator(output_dir=tmp_path / "qa")
    ortho = qa_gen.generate_orthographic_snapshot(vol_file)
    assert Path(ortho["snapshot_path"]).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")

    reg = qa_gen.generate_registration_overlay(vol_file, vol_file)
    assert Path(reg["snapshot_path"]).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
