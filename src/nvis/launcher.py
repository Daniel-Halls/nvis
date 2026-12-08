"""Standalone desktop application launcher and lifecycle controller for nVIS.

Launches the native Rust/Tauri v2 desktop shell (`nvis-desktop`), building it
on demand if Cargo is installed, with an optional `--web` browser fallback.
"""

import contextlib
import shutil
import subprocess
import sys
import time
import uuid
import webbrowser
from collections.abc import Sequence
from pathlib import Path

from nvis.schemas import NiiVueLayerSpec, NiiVueSceneSpec
from nvis.server import NVisServer


class NVisDesktopLauncher:
    """Orchestrates native Rust/Tauri GUI execution and web fallback for nVIS.

    Parameters
    ------------
    workspace_dir: Path | None
        Default workspace root directory. Defaults to Path.cwd().
    files: Sequence[Path | str] | None
        Primary neuroimaging files to open. Defaults to None.
    overlays: Sequence[Path | str] | None
        Additional overlays to load. Defaults to None.
    surfaces: Sequence[Path | str] | None
        Explicit cortical surface meshes. Defaults to None.
    compare_pair: tuple[Path, Path] | None
        Optional (fixed, moving) volume pair for comparison mode.
    slice_type: str
        Initial viewer layout mode. Defaults to 'multiplanar'.
    crosshair_mni: tuple[float, float, float]
        Initial MNI crosshair coordinates. Defaults to (0.0, 0.0, 0.0).
    host: str
        HTTP bind host for web fallback mode. Defaults to '127.0.0.1'.
    port: int
        Preferred HTTP port for web fallback mode. Defaults to 8421.
    open_browser: bool
        Whether to auto-open system browser in web mode. Defaults to True.

    Returns
    --------
        NVisDesktopLauncher: NVisDesktopLauncher instance
            Constructed desktop launcher controller.
    """

    def __init__(
        self,
        workspace_dir: Path | None = None,
        files: Sequence[Path | str] | None = None,
        overlays: Sequence[Path | str] | None = None,
        surfaces: Sequence[Path | str] | None = None,
        compare_pair: tuple[Path, Path] | None = None,
        slice_type: str = "multiplanar",
        crosshair_mni: tuple[float, float, float] = (0.0, 0.0, 0.0),
        host: str = "127.0.0.1",
        port: int = 8421,
        open_browser: bool = True,
    ) -> None:
        """Initialize desktop launcher state and target scene options.

        Parameters
        ------------
        workspace_dir: Path | None
            Workspace directory path. Defaults to None.
        files: Sequence[Path | str] | None
            Primary files to display. Defaults to None.
        overlays: Sequence[Path | str] | None
            Overlay files. Defaults to None.
        surfaces: Sequence[Path | str] | None
            Explicit cortical surfaces. Defaults to None.
        compare_pair: tuple[Path, Path] | None
            Optional (fixed, moving) comparison pair. Defaults to None.
        slice_type: str
            Initial slice mode. Defaults to 'multiplanar'.
        crosshair_mni: tuple[float, float, float]
            Initial MNI crosshair coordinates. Defaults to (0.0, 0.0, 0.0).
        host: str
            Web mode host address. Defaults to '127.0.0.1'.
        port: int
            Web mode preferred TCP port. Defaults to 8421.
        open_browser: bool
            Auto-open browser flag in web mode. Defaults to True.

        Returns
        --------
            None: NoneType object
                Initializes launcher attributes.
        """
        self._workspace_dir: Path = (
            workspace_dir.resolve() if workspace_dir else Path.cwd().resolve()
        )
        self._files: list[Path] = [Path(f).resolve() for f in (files or [])]
        self._overlays: list[Path] = [
            Path(o).resolve() for o in (overlays or [])
        ]
        self._surfaces: list[Path] = [
            Path(s).resolve() for s in (surfaces or [])
        ]
        self._compare_pair: tuple[Path, Path] | None = (
            (compare_pair[0].resolve(), compare_pair[1].resolve())
            if compare_pair is not None
            else None
        )
        self._slice_type: str = slice_type
        self._crosshair_mni: tuple[float, float, float] = crosshair_mni
        self._host: str = host
        self._port: int = port
        self._open_browser: bool = open_browser
        self._server: NVisServer | None = None

    def get_repo_root(self) -> Path:
        """Resolve the nVIS repository root containing src-tauri.

        Parameters
        ------------
        None

        Returns
        --------
            Path: Path object
                Resolved repository root directory.
        """
        root: Path = Path(__file__).resolve().parent.parent.parent
        return root

    def find_desktop_binary(self) -> Path | None:
        """Locate a compiled nvis-desktop Rust/Tauri executable if present.

        Parameters
        ------------
        None

        Returns
        --------
            Path | None: Path object or None
                Path to the compiled desktop executable, or None if not built.
        """
        repo_root: Path = self.get_repo_root()
        bin_name: str = (
            "nvis-desktop.exe" if sys.platform == "win32" else "nvis-desktop"
        )
        candidates: list[Path] = [
            repo_root / "src-tauri" / "target" / "release" / bin_name,
            repo_root / "src-tauri" / "target" / "debug" / bin_name,
            Path.home() / ".local" / "bin" / bin_name,
        ]
        for candidate in candidates:
            if candidate.is_file():
                return candidate

        which_bin: str | None = shutil.which("nvis-desktop")
        if which_bin:
            return Path(which_bin)
        return None

    def build_desktop_args(self, binary_path: Path) -> list[str]:
        """Build command-line arguments forwarded to nvis-desktop and its sidecar.

        Parameters
        ------------
        binary_path: Path
            Executable path for the compiled Rust Tauri desktop shell.

        Returns
        --------
            list[str]: list of string arguments
                Complete argv list to spawn the desktop process.
        """
        cmd: list[str] = [
            str(binary_path),
            "--workspace",
            str(self._workspace_dir),
            "--view",
            self._slice_type,
        ]
        for f_path in self._files:
            cmd.extend(["--file", str(f_path)])
        for ov_path in self._overlays:
            cmd.extend(["--overlay", str(ov_path)])
        for surf_path in self._surfaces:
            cmd.extend(["--surface", str(surf_path)])
        if self._compare_pair is not None:
            cmd.extend(
                [
                    "--compare",
                    str(self._compare_pair[0]),
                    str(self._compare_pair[1]),
                ]
            )
        if self._crosshair_mni != (0.0, 0.0, 0.0):
            cmd.extend(
                [
                    "--mni",
                    str(self._crosshair_mni[0]),
                    str(self._crosshair_mni[1]),
                    str(self._crosshair_mni[2]),
                ]
            )
        return cmd

    def _build_desktop_on_demand(self) -> Path | None:
        """Compile the Rust Tauri desktop binary via cargo if source is present.

        Parameters
        ------------
        None

        Returns
        --------
            Path | None: Path object or None
                Path to the compiled binary if build succeeds, else None.
        """
        repo_root: Path = self.get_repo_root()
        cargo_toml: Path = repo_root / "src-tauri" / "Cargo.toml"
        cargo_bin: str | None = shutil.which("cargo")
        if not cargo_toml.is_file() or not cargo_bin:
            return None

        subprocess.run(
            [cargo_bin, "build", "--manifest-path", str(cargo_toml)],
            cwd=repo_root,
            check=True,
        )
        return self.find_desktop_binary()

    def launch_desktop(self) -> bool:
        """Spawn the native standalone Rust/Tauri desktop GUI window.

        Parameters
        ------------
        None

        Returns
        --------
            bool: boolean object
                True if native desktop GUI launched and exited cleanly,
                False if unavailable.
        """
        target_bin: Path | None = self.find_desktop_binary()
        if target_bin is None:
            with contextlib.suppress(Exception):
                target_bin = self._build_desktop_on_demand()

        if target_bin is None or not target_bin.is_file():
            return False

        desktop_args: list[str] = self.build_desktop_args(target_bin)
        subprocess.run(desktop_args, cwd=self._workspace_dir, check=True)
        return True

    def launch_browser(self) -> str:
        """Start loopback server and open nVIS in the system web browser.

        Parameters
        ------------
        None

        Returns
        --------
            str: string object
                Active HTTP URL served during the session.
        """
        server: NVisServer = NVisServer(
            host=self._host,
            port=self._port,
            workspace_dir=self._workspace_dir,
        )
        if self._compare_pair is not None:
            fixed_p, moving_p = self._compare_pair
            comp_scene: NiiVueSceneSpec = NiiVueSceneSpec(
                scene_id=f"scene_{uuid.uuid4().hex[:8]}",
                title=f"nVIS Compare: {fixed_p.name} vs {moving_p.name}",
                volumes=[
                    NiiVueLayerSpec(
                        artifact_uri=str(fixed_p),
                        name=fixed_p.name,
                        colormap="gray",
                        opacity=1.0,
                    ),
                    NiiVueLayerSpec(
                        artifact_uri=str(moving_p),
                        name=moving_p.name,
                        colormap="red",
                        opacity=0.5,
                    ),
                ],
                slice_type="multiplanar",
            )
            server.push_scene(comp_scene)
        elif self._files or self._overlays or self._surfaces:
            server.build_scene_from_paths(
                paths=self._files,
                overlays=self._overlays,
                surfaces=self._surfaces,
                slice_type=self._slice_type,
                crosshair_mni=self._crosshair_mni,
            )

        self._server = server
        url: str = server.start()
        sys.stdout.write(
            f"nVIS running in web mode at {url} (press Ctrl+C to stop)\n"
        )
        sys.stdout.flush()

        if self._open_browser:
            with contextlib.suppress(Exception):
                webbrowser.open(url)

        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()
        return url

    def launch(self, web: bool = False) -> None:
        """Launch standalone Rust/Tauri GUI by default, or browser if web=True.

        Parameters
        ------------
        web: bool
            Force web browser mode instead of native desktop GUI.
            Defaults to False.

        Returns
        --------
            None: NoneType object
                Runs interactive session until window closes or Ctrl+C.
        """
        if not web:
            try:
                launched: bool = self.launch_desktop()
                if launched:
                    return
            except Exception as err:
                sys.stderr.write(
                    f"[nVIS] Desktop launch error ({err}); "
                    "falling back to web browser...\n"
                )
        self.launch_browser()

    def stop(self) -> None:
        """Stop the local HTTP server if active in browser mode.

        Parameters
        ------------
        None

        Returns
        --------
            None: NoneType object
                Cleans up server instance.
        """
        if self._server is not None:
            with contextlib.suppress(Exception):
                self._server.stop()
            self._server = None


__all__: list[str] = ["NVisDesktopLauncher"]
