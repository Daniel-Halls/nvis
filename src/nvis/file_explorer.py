"""Localhost and remote SSH filesystem explorer and surface pairing for nVIS.

Provides directory inspection, NIfTI/CIFTI/GIfTI/Tractography classification,
automatic local cortical surface pairing for CIFTI/GIfTI overlays, zero-daemon
remote SSH directory listing and staging, and platform-native file dialogs.
"""

import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from nvis.header_inspector import NeuroHeaderInspector
from nvis.ssh_pool import SSHControlMasterPool


class LocalFileExplorer:
    """Filesystem explorer for localhost and remote SSH hosts.

    Parameters
    ------------
    default_dir: Path | None
        Default workspace directory. Defaults to None (current working directory).
    cache_root: Path | None
        Local directory for staging remote neuroimaging assets. Defaults to None.

    Returns
    --------
        LocalFileExplorer: LocalFileExplorer instance
            Constructed explorer instance.
    """

    VOLUME_EXTENSIONS: tuple[str, ...] = (
        *NeuroHeaderInspector.CIFTI_SUFFIXES,
        *NeuroHeaderInspector.SURFACE_OVERLAY_SUFFIXES,
        *NeuroHeaderInspector.SURFACE_MESH_SUFFIXES,
        *NeuroHeaderInspector.TRACTOGRAPHY_SUFFIXES,
        *NeuroHeaderInspector.VOLUME_SUFFIXES,
        *NeuroHeaderInspector.IMAGE_SUFFIXES,
    )

    def __init__(
        self,
        default_dir: Path | None = None,
        cache_root: Path | None = None,
    ) -> None:
        """Initialize LocalFileExplorer with root and staging cache directories.

        Parameters
        ------------
        default_dir: Path | None
            Default base directory. Defaults to None.
        cache_root: Path | None
            Directory used for staging remote SSH files. Defaults to None.

        Returns
        --------
            None: NoneType object
                Initializes explorer state.
        """
        self._default_dir: Path = (
            default_dir.resolve() if default_dir else Path.cwd().resolve()
        )
        default_cache: Path = Path(tempfile.gettempdir()) / "nvis_viewer_cache"
        self._cache_root: Path = (
            cache_root.resolve() if cache_root else default_cache
        )
        self._inspector: NeuroHeaderInspector = NeuroHeaderInspector()

    def is_volume_file(self, filename: str) -> bool:
        """Determine whether a filename is an asset nVIS can open.

        Parameters
        ------------
        filename: str
            Filename or file path string.

        Returns
        --------
            bool: boolean object
                True if filename matches a known NIfTI, CIFTI, GIfTI, mesh,
                tractography, or PNG image extension.
        """
        asset_kind: str = self._inspector.classify_asset(filename)
        is_neuro: bool = asset_kind != "other"
        return is_neuro

    def classify_file(self, filename: str) -> str:
        """Classify a filename into an asset kind such as volume, cifti, or image.

        Parameters
        ------------
        filename: str
            Filename or file path string.

        Returns
        --------
            str: string object
                Asset category string.
        """
        kind: str = self._inspector.classify_asset(filename)
        return kind

    def format_file_size(self, size_bytes: int) -> str:
        """Format a byte count into a human-readable size string.

        Parameters
        ------------
        size_bytes: int
            Raw size in bytes.

        Returns
        --------
            str: string object
                Human-readable string (e.g. '12.4 MB', '450.0 KB').
        """
        if size_bytes < 1024:
            return f"{size_bytes} B"
        if size_bytes < 1024 * 1024:
            kb_val: float = size_bytes / 1024.0
            return f"{kb_val:.1f} KB"
        if size_bytes < 1024 * 1024 * 1024:
            mb_val: float = size_bytes / (1024.0 * 1024.0)
            return f"{mb_val:.1f} MB"
        gb_val: float = size_bytes / (1024.0 * 1024.0 * 1024.0)
        return f"{gb_val:.2f} GB"

    def find_companion_surfaces(self, overlay_path: Path | str) -> list[Path]:
        """Discover matching local cortical surface meshes for a CIFTI/GIfTI overlay.

        Searches the overlay's directory and common sibling directories (surf,
        anat, meshes, parent) for .surf.gii / .mz3 / FreeSurfer surface meshes,
        preferring midthickness, inflated, pial, and white surfaces matching
        the overlay's hemisphere.

        Parameters
        ------------
        overlay_path: Path | str
            Path to a CIFTI or GIfTI scalar/label overlay file.

        Returns
        --------
            list[Path]: list of Path objects
                Ordered list of best-matching companion surface paths.
        """
        target: Path = Path(overlay_path).resolve()
        if not target.parent.is_dir():
            empty: list[Path] = []
            return empty

        hemi: str | None = self._inspector.detect_hemisphere(target.name)
        search_dirs: list[Path] = [target.parent]
        for sub_name in ("surf", "anat", "meshes"):
            candidate_sub: Path = target.parent / sub_name
            if candidate_sub.is_dir():
                search_dirs.append(candidate_sub)
            parent_sub: Path = target.parent.parent / sub_name
            if parent_sub.is_dir() and parent_sub not in search_dirs:
                search_dirs.append(parent_sub)

        surface_candidates: list[Path] = []
        for s_dir in search_dirs:
            try:
                for item in s_dir.iterdir():
                    if not item.is_file() or item.resolve() == target:
                        continue
                    if self._inspector.classify_asset(item.name) == "surface":
                        surface_candidates.append(item.resolve())
            except OSError:
                continue

        if not surface_candidates:
            return []

        def surface_rank(surf_path: Path) -> tuple[int, int, str]:
            """Compute match priority score for a candidate surface mesh.

            Parameters
            ------------
            surf_path: Path
                Candidate surface file path.

            Returns
            --------
                tuple[int, int, str]: tuple object
                    Sort tuple prioritizing same directory, midthickness/inflated,
                    and filename order.
            """
            lower: str = surf_path.name.lower()
            dir_rank: int = 0 if surf_path.parent == target.parent else 1
            geom_rank: int = 5
            if "midthickness" in lower:
                geom_rank = 0
            elif "inflated" in lower:
                geom_rank = 1
            elif "pial" in lower:
                geom_rank = 2
            elif "white" in lower:
                geom_rank = 3
            elif lower.endswith(".surf.gii") or lower.endswith(".mz3"):
                geom_rank = 4
            return (dir_rank, geom_rank, lower)

        surface_candidates.sort(key=surface_rank)

        if hemi in ("L", "R"):
            matching_hemi: list[Path] = [
                p
                for p in surface_candidates
                if self._inspector.detect_hemisphere(p.name) == hemi
            ]
            if matching_hemi:
                return [matching_hemi[0]]
            return [surface_candidates[0]]

        left_surfs: list[Path] = [
            p
            for p in surface_candidates
            if self._inspector.detect_hemisphere(p.name) == "L"
        ]
        right_surfs: list[Path] = [
            p
            for p in surface_candidates
            if self._inspector.detect_hemisphere(p.name) == "R"
        ]
        paired: list[Path] = []
        if left_surfs:
            paired.append(left_surfs[0])
        if right_surfs:
            paired.append(right_surfs[0])
        if paired:
            return paired
        return [surface_candidates[0]]

    def get_available_hosts(self) -> dict[str, Any]:
        """Discover localhost and configured remote SSH hosts from ~/.ssh/config.

        Parameters
        ------------
        None

        Returns
        --------
            dict[str, Any]: dictionary object
                Dictionary with 'default_host' and 'hosts' list.
        """
        hosts: list[str] = ["localhost"]
        for ssh_host in self._parse_ssh_config_hosts():
            if ssh_host not in hosts:
                hosts.append(ssh_host)

        result: dict[str, Any] = {
            "default_host": "localhost",
            "hosts": hosts,
        }
        return result

    def _parse_ssh_config_hosts(self) -> list[str]:
        """Parse non-wildcard Host aliases from ~/.ssh/config.

        Parameters
        ------------
        None

        Returns
        --------
            list[str]: list of string objects
                Discovered SSH host aliases.
        """
        ssh_config: Path = Path.home() / ".ssh" / "config"
        discovered: list[str] = []
        try:
            if not ssh_config.is_file():
                return discovered
            content: str = ssh_config.read_text(encoding="utf-8")
            for raw_line in content.splitlines():
                line: str = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.lower().startswith("host "):
                    aliases: list[str] = line[5:].split()
                    for alias in aliases:
                        if (
                            "*" not in alias
                            and "?" not in alias
                            and "!" not in alias
                            and alias not in ("localhost", "127.0.0.1")
                            and alias not in discovered
                        ):
                            discovered.append(alias)
        except OSError:
            pass
        return discovered

    def get_directory_entries(self, target_dir: Path) -> list[dict[str, Any]]:
        """Scan a local directory and return sorted, classified file entries.

        Parameters
        ------------
        target_dir: Path
            Directory path to inspect.

        Returns
        --------
            list[dict[str, Any]]: list of dictionary objects
                Sorted list containing directory and neuroimaging file records.
        """
        entries: list[dict[str, Any]] = []
        try:
            with os.scandir(target_dir) as it:
                for item in it:
                    try:
                        is_dir: bool = item.is_dir(follow_symlinks=True)
                        asset_kind: str = "other"
                        is_vol: bool = False
                        hemisphere: str | None = None
                        size_bytes: int = 0
                        size_str: str = ""
                        mod_time: str = ""

                        if not is_dir:
                            asset_kind = self._inspector.classify_asset(
                                item.name
                            )
                            is_vol = asset_kind != "other"
                            hemisphere = self._inspector.detect_hemisphere(
                                item.name
                            )
                            stat_res = item.stat()
                            size_bytes = stat_res.st_size
                            size_str = self.format_file_size(size_bytes)
                            dt: datetime = datetime.fromtimestamp(
                                stat_res.st_mtime, tz=UTC
                            )
                            mod_time = dt.strftime("%Y-%m-%d %H:%M")

                        record: dict[str, Any] = {
                            "name": item.name,
                            "path": str(Path(item.path).resolve()),
                            "is_dir": is_dir,
                            "is_volume": is_vol,
                            "asset_kind": "directory" if is_dir else asset_kind,
                            "hemisphere": hemisphere,
                            "size_bytes": size_bytes,
                            "size_formatted": size_str,
                            "modified": mod_time,
                        }
                        entries.append(record)
                    except OSError:
                        continue
        except OSError:
            return []

        def sort_key(rec: dict[str, Any]) -> tuple[int, int, str]:
            """Compute sorting priority for directory records.

            Parameters
            ------------
            rec: dict[str, Any]
                Directory entry dictionary.

            Returns
            --------
                tuple[int, int, str]: tuple object
                    Rank sorting directories first, neuroimaging assets second,
                    and alphabetically by name.
            """
            dir_rank: int = 0 if rec["is_dir"] else 1
            vol_rank: int = 0 if rec["is_volume"] else 1
            name_lower: str = rec["name"].lower()
            return (dir_rank, vol_rank, name_lower)

        entries.sort(key=sort_key)
        return entries

    def list_directory(
        self, dir_path: str | None = None, host: str = "localhost"
    ) -> dict[str, Any]:
        """List contents of a local or remote SSH directory with asset tagging.

        Parameters
        ------------
        dir_path: str | None
            Directory path to list. Defaults to None.
        host: str
            Target host identifier ('localhost' or SSH alias).
            Defaults to 'localhost'.

        Returns
        --------
            dict[str, Any]: dictionary object
                Payload containing host, path metadata, and sorted entries.
        """
        clean_host: str = (host or "localhost").strip()
        if clean_host not in ("localhost", "127.0.0.1"):
            return self._list_remote_directory(
                host=clean_host, dir_path=dir_path
            )

        resolved: Path
        if not dir_path or not dir_path.strip():
            resolved = self._default_dir
        else:
            expanded_str: str = os.path.expanduser(dir_path.strip())
            resolved = Path(expanded_str).resolve()

        if not resolved.exists() or not resolved.is_dir():
            resolved = self._default_dir

        entries: list[dict[str, Any]] = self.get_directory_entries(resolved)
        parent_path: str | None = (
            str(resolved.parent) if resolved.parent != resolved else None
        )

        payload: dict[str, Any] = {
            "host": "localhost",
            "current_path": str(resolved),
            "parent_path": parent_path,
            "home_path": str(Path.home()),
            "workspace_path": str(self._default_dir),
            "entries": entries,
        }
        return payload

    def _build_remote_list_script(self, target_dir_str: str) -> str:
        """Build a self-contained Python one-liner for remote SSH directory listing.

        Parameters
        ------------
        target_dir_str: str
            Remote directory path string to inspect.

        Returns
        --------
            str: string object
                Python code string to run via python3 -c on the remote host.
        """
        cifti_json: str = json.dumps(
            list(
                NeuroHeaderInspector.CIFTI_SUFFIXES
                + NeuroHeaderInspector.SURFACE_OVERLAY_SUFFIXES
            )
        )
        surf_json: str = json.dumps(list(NeuroHeaderInspector.SURFACE_MESH_SUFFIXES))
        tract_json: str = json.dumps(list(NeuroHeaderInspector.TRACTOGRAPHY_SUFFIXES))
        vol_json: str = json.dumps(list(NeuroHeaderInspector.VOLUME_SUFFIXES))
        image_json: str = json.dumps(list(NeuroHeaderInspector.IMAGE_SUFFIXES))
        path_json: str = json.dumps(target_dir_str)
        script: str = (
            "import json, os\n"
            "from datetime import datetime, timezone\n"
            "from pathlib import Path\n"
            f"cifti_e = tuple({cifti_json})\n"
            f"surf_e = tuple({surf_json})\n"
            f"tract_e = tuple({tract_json})\n"
            f"vol_e = tuple({vol_json})\n"
            f"image_e = tuple({image_json})\n"
            f"req = {path_json}\n"
            "home = str(Path.home())\n"
            "cwd = str(Path.cwd())\n"
            "p = Path(os.path.expanduser(req)).resolve() if req else Path.home()\n"
            "if not p.exists() or not p.is_dir():\n"
            "    p = Path.home()\n"
            "def classify(n):\n"
            "    ln = n.lower()\n"
            "    if any(ln.endswith(x) for x in cifti_e): return 'cifti'\n"
            "    if any(ln.endswith(x) for x in tract_e): return 'tractography'\n"
            "    if any(ln.endswith(x) for x in surf_e): return 'surface'\n"
            "    if any(ln.endswith(x) for x in vol_e): return 'volume'\n"
            "    if any(ln.endswith(x) for x in image_e): return 'image'\n"
            "    return 'other'\n"
            "def fmt(b):\n"
            "    if b < 1024: return f'{b} B'\n"
            "    if b < 1048576: return f'{b/1024.0:.1f} KB'\n"
            "    if b < 1073741824: return f'{b/1048576.0:.1f} MB'\n"
            "    return f'{b/1073741824.0:.2f} GB'\n"
            "entries = []\n"
            "try:\n"
            "    for item in os.scandir(p):\n"
            "        try:\n"
            "            is_d = item.is_dir(follow_symlinks=True)\n"
            "            kind = 'directory' if is_d else classify(item.name)\n"
            "            is_v = (not is_d) and (kind != 'other')\n"
            "            sb, sf, mt = 0, '', ''\n"
            "            if not is_d:\n"
            "                st = item.stat()\n"
            "                sb = st.st_size\n"
            "                sf = fmt(sb)\n"
            "                dt = datetime.fromtimestamp(\n"
            "                    st.st_mtime, tz=timezone.utc\n"
            "                )\n"
            "                mt = dt.strftime('%Y-%m-%d %H:%M')\n"
            "            entries.append({\n"
            "                'name': item.name,\n"
            "                'path': str(Path(item.path).resolve()),\n"
            "                'is_dir': is_d,\n"
            "                'is_volume': is_v,\n"
            "                'asset_kind': kind,\n"
            "                'size_bytes': sb,\n"
            "                'size_formatted': sf,\n"
            "                'modified': mt,\n"
            "            })\n"
            "        except OSError:\n"
            "            continue\n"
            "except OSError:\n"
            "    pass\n"
            "entries.sort(key=lambda r: (\n"
            "    0 if r['is_dir'] else 1,\n"
            "    0 if r['is_volume'] else 1,\n"
            "    r['name'].lower()\n"
            "))\n"
            "parent = str(p.parent) if p.parent != p else None\n"
            "print(json.dumps({\n"
            "    'current_path': str(p),\n"
            "    'parent_path': parent,\n"
            "    'home_path': home,\n"
            "    'workspace_path': cwd,\n"
            "    'entries': entries,\n"
            "}))\n"
        )
        return script

    def _list_remote_directory(
        self, host: str, dir_path: str | None = None
    ) -> dict[str, Any]:
        """List directory contents on a remote host over multiplexed SSH.

        Parameters
        ------------
        host: str
            Remote SSH host alias or user@hostname.
        dir_path: str | None
            Remote directory path to inspect. Defaults to None (remote home).

        Returns
        --------
            dict[str, Any]: dictionary object
                Directory listing dictionary from the remote host.
        """
        target_str: str = (dir_path or "").strip()
        py_script: str = self._build_remote_list_script(target_str)
        remote_cmd: str = f"python3 -c {shlex.quote(py_script)}"

        pool: SSHControlMasterPool = SSHControlMasterPool()
        ssh_cmd: list[str] = [*pool.build_ssh_args(host), remote_cmd]

        try:
            proc = subprocess.run(
                ssh_cmd,
                capture_output=True,
                text=True,
                timeout=20,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data: dict[str, Any] = json.loads(proc.stdout.strip())
                data["host"] = host
                return data
            err_msg: str = (
                proc.stderr.strip() or f"SSH exited with code {proc.returncode}"
            )
        except Exception as exc:
            err_msg = str(exc)

        fallback: dict[str, Any] = {
            "host": host,
            "current_path": target_str or "~",
            "parent_path": None,
            "home_path": "~",
            "workspace_path": "~",
            "entries": [],
            "error": f"Remote SSH listing failed on '{host}': {err_msg}",
        }
        return fallback

    def stage_remote_volume(self, host: str, remote_path: str) -> Path:
        """Stage a file from a remote SSH host to local cache.

        Images are small and often regenerated in place (QC figures), so they
        are fetched on every open rather than reused from the cache.

        Parameters
        ------------
        host: str
            Remote SSH host alias or user@hostname.
        remote_path: str
            Absolute path to file on the remote host.

        Returns
        --------
            Path: Path object
                Local filesystem path to the staged file.
        """
        safe_host: str = re.sub(r"[^A-Za-z0-9._-]", "_", host)
        host_cache_dir: Path = self._cache_root / safe_host
        host_cache_dir.mkdir(parents=True, exist_ok=True)

        path_hash: str = hashlib.sha256(
            remote_path.encode("utf-8")
        ).hexdigest()[:12]
        base_name: str = os.path.basename(remote_path.rstrip("/"))
        if not base_name:
            base_name = "volume.nii.gz"

        staged_file: Path = host_cache_dir / f"{path_hash}_{base_name}"
        is_image: bool = self._inspector.classify_asset(base_name) == "image"
        if (
            not is_image
            and staged_file.is_file()
            and staged_file.stat().st_size > 0
        ):
            return staged_file

        pool: SSHControlMasterPool = SSHControlMasterPool()
        remote_cmd: str = f"cat {shlex.quote(remote_path)}"
        ssh_cmd: list[str] = [*pool.build_ssh_args(host), remote_cmd]

        tmp_target: Path = host_cache_dir / f".tmp_{path_hash}_{base_name}"
        with tmp_target.open("wb") as out_f:
            proc = subprocess.run(
                ssh_cmd,
                stdout=out_f,
                stderr=subprocess.PIPE,
                timeout=300,
            )

        if (
            proc.returncode != 0
            or not tmp_target.is_file()
            or tmp_target.stat().st_size == 0
        ):
            if tmp_target.exists():
                tmp_target.unlink()
            err_detail: str = proc.stderr.decode(
                "utf-8", errors="replace"
            ).strip()
            raise FileNotFoundError(
                f"Failed to fetch remote file '{remote_path}' from "
                f"'{host}': {err_detail or 'empty or missing file'}"
            )

        tmp_target.replace(staged_file)
        return staged_file

    def pick_file_dialog(self) -> dict[str, Any]:
        """Trigger native host OS file explorer to select a neuroimaging file.

        Parameters
        ------------
        None

        Returns
        --------
            dict[str, Any]: dictionary object
                Outcome containing status ('ok', 'canceled', 'unsupported')
                and path.
        """
        if sys.platform == "darwin":
            return self._pick_file_macos()
        if sys.platform.startswith("linux"):
            return self._pick_file_linux()
        if sys.platform in ("win32", "cygwin"):
            return self._pick_file_windows()
        return self._pick_file_tkinter()

    def _pick_file_macos(self) -> dict[str, Any]:
        """Open native macOS Finder file selection dialog using osascript.

        Parameters
        ------------
        None

        Returns
        --------
            dict[str, Any]: dictionary object
                Outcome containing status and selected POSIX path.
        """
        if not shutil.which("osascript"):
            return self._pick_file_tkinter()

        apple_script: str = (
            'POSIX path of (choose file with prompt '
            '"Select Neuroimaging File or PNG Image '
            '(.nii, .nii.gz, .dscalar.nii, .dtseries.nii, .gii, .mgz, .tck, '
            '.png)")'
        )
        try:
            res = subprocess.run(
                ["osascript", "-e", apple_script],
                capture_output=True,
                text=True,
                timeout=120,
            )
            if res.returncode == 0:
                selected_path: str = res.stdout.strip()
                if selected_path and Path(selected_path).is_file():
                    return {"status": "ok", "path": selected_path}
            stderr_lower: str = res.stderr.lower()
            if "user canceled" in stderr_lower or "(-128)" in stderr_lower:
                return {"status": "canceled"}
            tk_res: dict[str, Any] = self._pick_file_tkinter()
            if tk_res.get("status") == "ok":
                return tk_res
            err_msg: str = res.stderr.strip() or tk_res.get(
                "message", "macOS file picker failed"
            )
            return {"status": "unsupported", "message": err_msg}
        except subprocess.TimeoutExpired:
            return {"status": "canceled", "message": "Dialog timed out"}
        except Exception as err:
            return {
                "status": "unsupported",
                "message": f"macOS dialog error: {err}",
            }

    def _pick_file_linux(self) -> dict[str, Any]:
        """Open native Linux file selection dialog using zenity, kdialog, or tk.

        Parameters
        ------------
        None

        Returns
        --------
            dict[str, Any]: dictionary object
                Outcome containing status and selected path.
        """
        if shutil.which("zenity"):
            try:
                cmd = [
                    "zenity",
                    "--file-selection",
                    "--title=Select Neuroimaging File",
                    (
                        "--file-filter=Neuroimaging Files | "
                        "*.nii *.nii.gz *.gii *.mz3 *.mgh *.mgz *.dcm *.tck *.trk "
                        "*.png"
                    ),
                    "--file-filter=All Files | *",
                ]
                res = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=120
                )
                if res.returncode == 0:
                    selected_path = res.stdout.strip()
                    if selected_path and Path(selected_path).is_file():
                        return {"status": "ok", "path": selected_path}
                return {"status": "canceled"}
            except Exception:
                pass

        if shutil.which("kdialog"):
            try:
                cmd = [
                    "kdialog",
                    "--getopenfilename",
                    str(self._default_dir),
                    "*.nii *.nii.gz *.gii *.mz3 *.mgz *.tck *.png|Neuroimaging Files",
                ]
                res = subprocess.run(
                    cmd, capture_output=True, text=True, timeout=120
                )
                if res.returncode == 0:
                    selected_path = res.stdout.strip()
                    if selected_path and Path(selected_path).is_file():
                        return {"status": "ok", "path": selected_path}
                return {"status": "canceled"}
            except Exception:
                pass

        return self._pick_file_tkinter()

    def _pick_file_windows(self) -> dict[str, Any]:
        """Open native Windows file selection dialog via Tkinter.

        Parameters
        ------------
        None

        Returns
        --------
            dict[str, Any]: dictionary object
                Outcome containing status and selected path.
        """
        return self._pick_file_tkinter()

    def _pick_file_tkinter(self) -> dict[str, Any]:
        """Fallback file selection dialog using Tkinter.

        Parameters
        ------------
        None

        Returns
        --------
            dict[str, Any]: dictionary object
                Outcome containing status and selected path.
        """
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            selected_path: str = filedialog.askopenfilename(
                title="Select Neuroimaging File",
                initialdir=str(self._default_dir),
                filetypes=[
                    (
                        "Neuroimaging Files",
                        "*.nii;*.nii.gz;*.gii;*.mz3;*.mgh;*.mgz;*.dcm;"
                        "*.tck;*.trk;*.png",
                    ),
                    ("All Files", "*.*"),
                ],
            )
            root.destroy()
            if selected_path and Path(selected_path).is_file():
                return {"status": "ok", "path": selected_path}
            return {"status": "canceled"}
        except Exception as err:
            return {
                "status": "unsupported",
                "message": f"GUI file dialog unavailable: {err}",
            }


__all__: list[str] = ["LocalFileExplorer"]
