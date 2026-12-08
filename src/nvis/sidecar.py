"""Desktop sidecar process entrypoint for the nVIS Rust/Tauri v2 application.

Binds an ephemeral loopback HTTP server, pre-loads any requested NIfTI, CIFTI,
GIfTI, or tractography scene, emits the `NVIS_READY <url>` handshake line on
stdout for the Rust Tauri supervisor, and monitors parent process survival.
"""

import argparse
import contextlib
import os
import sys
import threading
import time
import uuid
from pathlib import Path

from nvis.schemas import NiiVueLayerSpec, NiiVueSceneSpec
from nvis.server import NVisServer


class NVisSidecarRunner:
    """Encapsulates sidecar HTTP server lifecycle and parent-PID watchdog.

    Parameters
    ------------
    workspace_dir: Path
        Default workspace directory for the file explorer.
    files: list[Path] | None
        Primary neuroimaging files to pre-load. Defaults to None.
    overlays: list[Path] | None
        Optional overlay files to layer onto the scene. Defaults to None.
    surfaces: list[Path] | None
        Optional explicit cortical surface meshes. Defaults to None.
    compare_pair: tuple[Path, Path] | None
        Optional (fixed, moving) volume pair for comparison mode.
    slice_type: str
        Initial viewer layout mode. Defaults to 'multiplanar'.
    crosshair_mni: tuple[float, float, float]
        Initial MNI crosshair coordinates. Defaults to (0.0, 0.0, 0.0).
    port: int
        TCP port (0 for ephemeral auto-assignment). Defaults to 0.

    Returns
    --------
        NVisSidecarRunner: NVisSidecarRunner instance
            Constructed sidecar runner.
    """

    def __init__(
        self,
        workspace_dir: Path,
        files: list[Path] | None = None,
        overlays: list[Path] | None = None,
        surfaces: list[Path] | None = None,
        compare_pair: tuple[Path, Path] | None = None,
        slice_type: str = "multiplanar",
        crosshair_mni: tuple[float, float, float] = (0.0, 0.0, 0.0),
        port: int = 0,
    ) -> None:
        """Initialize sidecar configuration and watchdog primitives.

        Parameters
        ------------
        workspace_dir: Path
            Workspace directory path.
        files: list[Path] | None
            Primary files to pre-load. Defaults to None.
        overlays: list[Path] | None
            Overlay files to pre-load. Defaults to None.
        surfaces: list[Path] | None
            Surface meshes to pre-load. Defaults to None.
        compare_pair: tuple[Path, Path] | None
            Optional (fixed, moving) pair. Defaults to None.
        slice_type: str
            Initial slice mode. Defaults to 'multiplanar'.
        crosshair_mni: tuple[float, float, float]
            Initial crosshair MNI coordinates. Defaults to (0.0, 0.0, 0.0).
        port: int
            Bind port (0 for ephemeral). Defaults to 0.

        Returns
        --------
            None: NoneType object
                Initializes runner state.
        """
        self._workspace_dir: Path = workspace_dir.resolve()
        self._files: list[Path] = list(files or [])
        self._overlays: list[Path] = list(overlays or [])
        self._surfaces: list[Path] = list(surfaces or [])
        self._compare_pair: tuple[Path, Path] | None = compare_pair
        self._slice_type: str = slice_type
        self._crosshair_mni: tuple[float, float, float] = crosshair_mni
        self._port: int = port
        self._server: NVisServer | None = None
        self._shutdown_event: threading.Event = threading.Event()
        self._parent_pid: int = os.getppid()
        self._bound_url: str = ""

    @property
    def bound_url(self) -> str:
        """Return the active loopback URL bound by the sidecar server.

        Parameters
        ------------
        None

        Returns
        --------
            str: string object
                Active HTTP URL string.
        """
        url: str = self._bound_url
        return url

    def _configure_initial_scene(self, server: NVisServer) -> None:
        """Pre-populate the sidecar server scene from CLI arguments.

        Parameters
        ------------
        server: NVisServer
            Active nVIS server instance.

        Returns
        --------
            None: NoneType object
                Pushes initial declarative scene when files are provided.
        """
        if self._compare_pair is not None:
            fixed_p: Path = self._compare_pair[0].resolve()
            moving_p: Path = self._compare_pair[1].resolve()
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
            return

        if self._files or self._overlays or self._surfaces:
            server.build_scene_from_paths(
                paths=self._files,
                overlays=self._overlays,
                surfaces=self._surfaces,
                slice_type=self._slice_type,
                crosshair_mni=self._crosshair_mni,
            )

    def start_background(self) -> str:
        """Start the sidecar HTTP server without blocking.

        Parameters
        ------------
        None

        Returns
        --------
            str: string object
                Bound loopback HTTP URL.
        """
        server: NVisServer = NVisServer(
            host="127.0.0.1",
            port=self._port,
            workspace_dir=self._workspace_dir,
        )
        self._configure_initial_scene(server)
        self._bound_url = server.start()
        self._server = server
        return self._bound_url

    def run(self) -> int:
        """Start server, emit Tauri handshake URL, and block until shutdown.

        Parameters
        ------------
        None

        Returns
        --------
            int: integer object
                Process exit status code (0).
        """
        url: str = self.start_background()
        sys.stdout.write(f"NVIS_READY {url}\n")
        sys.stdout.flush()

        self._start_watchdog()
        try:
            self._shutdown_event.wait()
        except KeyboardInterrupt:
            pass
        finally:
            self.stop()
        return 0

    def _start_watchdog(self) -> None:
        """Spawn daemon threads monitoring stdin EOF and parent PID survival.

        Parameters
        ------------
        None

        Returns
        --------
            None: NoneType object
                Starts background watchdog threads.
        """
        watchdog_thread: threading.Thread = threading.Thread(
            target=self._watchdog_loop,
            name="nvis-sidecar-watchdog",
            daemon=True,
        )
        watchdog_thread.start()

    def _watchdog_loop(self) -> None:
        """Watch stdin EOF and parent PID changes to prevent orphan processes.

        Parameters
        ------------
        None

        Returns
        --------
            None: NoneType object
                Sets shutdown event when supervisor exits.
        """

        def _stdin_reader() -> None:
            """Read stdin until EOF and trigger sidecar shutdown.

            Parameters
            ------------
            None

            Returns
            --------
                None: NoneType object
                    Signals shutdown upon stdin closure.
            """
            try:
                while not self._shutdown_event.is_set():
                    line: str = sys.stdin.readline()
                    if not line:
                        self._shutdown_event.set()
                        break
            except Exception:
                self._shutdown_event.set()

        stdin_thread: threading.Thread = threading.Thread(
            target=_stdin_reader,
            name="nvis-stdin-reader",
            daemon=True,
        )
        stdin_thread.start()

        while not self._shutdown_event.is_set():
            time.sleep(1.0)
            try:
                if os.getppid() != self._parent_pid:
                    self._shutdown_event.set()
                    break
            except OSError:
                self._shutdown_event.set()
                break

    def stop(self) -> None:
        """Shut down the sidecar HTTP server cleanly.

        Parameters
        ------------
        None

        Returns
        --------
            None: NoneType object
                Stops server and signals watchdog threads.
        """
        self._shutdown_event.set()
        if self._server is not None:
            with contextlib.suppress(Exception):
                self._server.stop()
            self._server = None


def main() -> None:
    """Parse CLI arguments and run the nVIS desktop sidecar process.

    Parameters
    ------------
    None

    Returns
    --------
        None: NoneType object
            Runs sidecar loop and exits with status code.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="nVIS Desktop Sidecar HTTP Process"
    )
    parser.add_argument(
        "--workspace",
        "-w",
        type=Path,
        default=Path.cwd(),
        help="Default workspace directory for file browsing",
    )
    parser.add_argument(
        "--file",
        "-f",
        dest="files",
        action="append",
        type=Path,
        default=[],
        help="Primary neuroimaging file(s) to load",
    )
    parser.add_argument(
        "--overlay",
        "-o",
        dest="overlays",
        action="append",
        type=Path,
        default=[],
        help="Additional overlay file(s) to load",
    )
    parser.add_argument(
        "--surface",
        "-s",
        dest="surfaces",
        action="append",
        type=Path,
        default=[],
        help="Explicit cortical surface mesh file(s)",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        type=Path,
        default=None,
        metavar=("FIXED", "MOVING"),
        help="Reference and moving volumes for registration comparison",
    )
    parser.add_argument(
        "--view",
        type=str,
        default="multiplanar",
        help="Initial slice mode",
    )
    parser.add_argument(
        "--mni",
        nargs=3,
        type=float,
        default=None,
        metavar=("X", "Y", "Z"),
        help="Initial MNI crosshair coordinates",
    )
    parser.add_argument(
        "--port",
        "-p",
        type=int,
        default=0,
        help="HTTP port (0 for ephemeral auto-assignment)",
    )
    args = parser.parse_args()

    compare_pair: tuple[Path, Path] | None = (
        (args.compare[0], args.compare[1])
        if args.compare is not None and len(args.compare) == 2
        else None
    )
    mni_coords: tuple[float, float, float] = (
        (float(args.mni[0]), float(args.mni[1]), float(args.mni[2]))
        if args.mni is not None and len(args.mni) == 3
        else (0.0, 0.0, 0.0)
    )

    runner: NVisSidecarRunner = NVisSidecarRunner(
        workspace_dir=args.workspace,
        files=args.files,
        overlays=args.overlays,
        surfaces=args.surfaces,
        compare_pair=compare_pair,
        slice_type=args.view,
        crosshair_mni=mni_coords,
        port=args.port,
    )
    exit_code: int = runner.run()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()

__all__: list[str] = ["NVisSidecarRunner", "main"]
