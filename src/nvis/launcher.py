"""Opens the nVIS desktop window.

Finds the native Rust/Tauri v2 shell (`nvis-desktop`), building it on demand if
Cargo is installed, and starts it with any files to show. nVIS has no other
command-line functions: everything else is in the window.
"""

import shutil
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path


class NVisDesktopLauncher:
    """Finds and runs the native nVIS desktop window.

    Parameters
    ------------
    files: Sequence[Path | str] | None
        Files to open in the window. Defaults to None.

    Returns
    --------
        NVisDesktopLauncher: NVisDesktopLauncher instance
            Constructed desktop launcher.
    """

    def __init__(self, files: Sequence[Path | str] | None = None) -> None:
        """Initialize launcher with the files to open.

        Parameters
        ------------
        files: Sequence[Path | str] | None
            Files to display. Defaults to None.

        Returns
        --------
            None: NoneType object
                Initializes launcher attributes.
        """
        self._files: list[Path] = [Path(f).resolve() for f in (files or [])]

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
        """Build the arguments that nvis-desktop forwards to its sidecar.

        Parameters
        ------------
        binary_path: Path
            Executable path for the compiled Rust Tauri desktop shell.

        Returns
        --------
            list[str]: list of string arguments
                Complete argv list to spawn the desktop process.
        """
        cmd: list[str] = [str(binary_path)]
        if self._files:
            cmd.extend(["--workspace", str(self._files[0].parent)])
        for f_path in self._files:
            cmd.extend(["--file", str(f_path)])
        return cmd

    def _build_desktop_on_demand(self) -> Path | None:
        """Compile the Rust Tauri desktop binary via cargo if source is present.

        Parameters
        ------------
        None

        Returns
        --------
            Path | None: Path object or None
                Path to the compiled binary, or None if it cannot be built here.
        """
        repo_root: Path = self.get_repo_root()
        cargo_toml: Path = repo_root / "src-tauri" / "Cargo.toml"
        cargo_bin: str | None = shutil.which("cargo")
        if not cargo_toml.is_file() or not cargo_bin:
            return None

        subprocess.run(
            [cargo_bin, "build", "--release", "--manifest-path", str(cargo_toml)],
            cwd=repo_root,
            check=True,
        )
        return self.find_desktop_binary()

    def launch(self) -> int:
        """Open the desktop window and wait for it to close.

        Parameters
        ------------
        None

        Returns
        --------
            int: integer object
                Exit status: the window's own, or 1 if it could not be opened.
        """
        try:
            target_bin: Path | None = (
                self.find_desktop_binary() or self._build_desktop_on_demand()
            )
        except subprocess.CalledProcessError:
            target_bin = None
        if target_bin is None:
            sys.stderr.write(
                "The nVIS desktop app is not built. "
                "Run 'make install' in the nVIS folder.\n"
            )
            return 1
        return subprocess.run(
            self.build_desktop_args(target_bin), check=False
        ).returncode


def main() -> None:
    """Open the nVIS window, with any files given as arguments.

    Parameters
    ------------
    None

    Returns
    --------
        None: NoneType object
            Exits with the window's status, or 2 if a file does not exist.
    """
    files: list[str] = sys.argv[1:]
    missing: list[str] = [f for f in files if not Path(f).is_file()]
    if missing:
        sys.stderr.write(
            f"No such file: {', '.join(missing)}\n"
            "nVIS is a desktop app: run 'nvis' to open it, "
            "or 'nvis FILE...' to open files in it.\n"
        )
        sys.exit(2)
    sys.exit(NVisDesktopLauncher(files=files).launch())


__all__: list[str] = ["NVisDesktopLauncher", "main"]
