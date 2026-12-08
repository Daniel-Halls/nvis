"""Automated build and packaging script for the standalone nVIS desktop app.

Compiles the Rust/Tauri v2 native desktop shell (`nvis-desktop`) and optionally
freezes the Python sidecar with PyInstaller for self-contained `.app` / binary
distribution.
"""

import argparse
import platform
import subprocess
import sys
from pathlib import Path


class NVisDesktopBuilder:
    """Orchestrates Rust/Tauri compilation and optional PyInstaller freezing.

    Parameters
    ------------
    repo_root: Path | None
        Repository root directory. Defaults to auto-discovery.

    Returns
    --------
        NVisDesktopBuilder: NVisDesktopBuilder instance
            Constructed builder instance.
    """

    def __init__(self, repo_root: Path | None = None) -> None:
        """Initialize desktop builder paths.

        Parameters
        ------------
        repo_root: Path | None
            Repository root path. Defaults to None.

        Returns
        --------
            None: NoneType object
                Initializes directory paths.
        """
        self.repo_root: Path = (
            repo_root.resolve()
            if repo_root is not None
            else Path(__file__).resolve().parent.parent
        )
        self.src_tauri_dir: Path = self.repo_root / "src-tauri"
        self.binaries_dir: Path = self.src_tauri_dir / "binaries"

    def get_host_target_triple(self) -> str:
        """Determine Rust host target triple via rustc -vV.

        Parameters
        ------------
        None

        Returns
        --------
            str: string object
                Target triple string (e.g. 'aarch64-apple-darwin').
        """
        try:
            res: subprocess.CompletedProcess[str] = subprocess.run(
                ["rustc", "-vV"],
                capture_output=True,
                text=True,
                check=True,
            )
            for line in res.stdout.splitlines():
                if line.startswith("host:"):
                    return line.split(":", 1)[1].strip()
        except Exception:
            pass

        machine: str = platform.machine().lower()
        system: str = platform.system().lower()
        if system == "darwin":
            arch: str = "aarch64" if machine in ("arm64", "aarch64") else "x86_64"
            return f"{arch}-apple-darwin"
        if system == "linux":
            arch = "aarch64" if machine in ("arm64", "aarch64") else "x86_64"
            return f"{arch}-unknown-linux-gnu"
        if system == "windows":
            return "x86_64-pc-windows-msvc"
        return "aarch64-apple-darwin"

    def freeze_python_sidecar(self, target_triple: str) -> Path:
        """Freeze Python sidecar into src-tauri/binaries using PyInstaller.

        Parameters
        ------------
        target_triple: str
            Host target triple string.

        Returns
        --------
            Path: Path object
                Path to generated sidecar binary.
        """
        self.binaries_dir.mkdir(parents=True, exist_ok=True)
        binary_name: str = f"nvis-engine-{target_triple}"
        output_bin: Path = self.binaries_dir / binary_name
        sidecar_entry: Path = self.repo_root / "src" / "nvis" / "sidecar.py"
        cmd: list[str] = [
            "uv",
            "run",
            "pyinstaller",
            "--noconfirm",
            "--clean",
            "--onefile",
            "--name",
            binary_name,
            "--distpath",
            str(self.binaries_dir),
            str(sidecar_entry),
        ]
        subprocess.run(cmd, cwd=self.repo_root, check=True)
        return output_bin

    def build_desktop_binary(self, release: bool = True) -> int:
        """Build the Rust/Tauri native nvis-desktop binary with Cargo.

        Parameters
        ------------
        release: bool
            Build optimized release binary if True, debug binary if False.
            Defaults to True.

        Returns
        --------
            int: integer object
                Cargo process return code.
        """
        cargo_cmd: list[str] = [
            "cargo",
            "build",
            "--manifest-path",
            str(self.src_tauri_dir / "Cargo.toml"),
        ]
        if release:
            cargo_cmd.append("--release")

        res = subprocess.run(cargo_cmd, cwd=self.repo_root, check=False)
        return int(res.returncode)


def main() -> None:
    """Parse build flags and execute nVIS desktop build.

    Parameters
    ------------
    None

    Returns
    --------
        None: NoneType object
            Builds desktop binary and exits.
    """
    parser: argparse.ArgumentParser = argparse.ArgumentParser(
        description="nVIS Native Desktop Application Builder"
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Compile debug build instead of release.",
    )
    parser.add_argument(
        "--freeze-sidecar",
        action="store_true",
        help="Also freeze Python sidecar via PyInstaller.",
    )
    args = parser.parse_args()

    builder: NVisDesktopBuilder = NVisDesktopBuilder()
    if args.freeze_sidecar:
        triple: str = builder.get_host_target_triple()
        builder.freeze_python_sidecar(triple)

    code: int = builder.build_desktop_binary(release=not args.dev)
    sys.exit(code)


if __name__ == "__main__":
    main()
