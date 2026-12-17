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
from pathlib import Path

from nvis.server import NVisServer


class NVisSidecarRunner:
    """Encapsulates sidecar HTTP server lifecycle and parent-PID watchdog.

    Parameters
    ------------
    workspace_dir: Path
        Default workspace directory for the file explorer.
    files: list[Path] | None
        Primary neuroimaging files to pre-load. Defaults to None.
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
        port: int = 0,
    ) -> None:
        """Initialize sidecar configuration and watchdog primitives.

        Parameters
        ------------
        workspace_dir: Path
            Workspace directory path.
        files: list[Path] | None
            Primary files to pre-load. Defaults to None.
        port: int
            Bind port (0 for ephemeral). Defaults to 0.

        Returns
        --------
            None: NoneType object
                Initializes runner state.
        """
        self._workspace_dir: Path = workspace_dir.resolve()
        self._files: list[Path] = list(files or [])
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
        if self._files:
            server.build_scene_from_paths(paths=self._files)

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
        "--port",
        "-p",
        type=int,
        default=0,
        help="HTTP port (0 for ephemeral auto-assignment)",
    )
    args = parser.parse_args()

    workspace: Path = args.workspace
    if workspace == Path(workspace.anchor):
        # Launched from the desktop rather than a project folder
        workspace = Path.home()

    runner: NVisSidecarRunner = NVisSidecarRunner(
        workspace_dir=workspace, files=args.files, port=args.port
    )
    exit_code: int = runner.run()
    sys.exit(exit_code)


if __name__ == "__main__":
    main()

__all__: list[str] = ["NVisSidecarRunner", "main"]
