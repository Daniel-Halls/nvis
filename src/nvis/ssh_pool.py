"""Persistent multiplexed SSH ControlMaster connection pool for nVIS.

Manages persistent OpenSSH ControlMaster sockets, remote command execution,
and low-latency port tunnels for zero-daemon remote neuroimaging browsing.
"""

import asyncio
import contextlib
from pathlib import Path


class SSHControlMasterPool:
    """Manages persistent OpenSSH ControlMaster sockets and command arguments.

    Parameters
    ------------
    control_dir: Path | None
        Directory where SSH control sockets are stored. Defaults to ~/.ssh.

    Returns
    --------
        SSHControlMasterPool: SSHControlMasterPool instance
            Constructed SSH connection pool manager.
    """

    DEFAULT_CONTROL_PERSIST: str = "4h"

    def __init__(self, control_dir: Path | None = None) -> None:
        """Initialize SSH connection pool manager.

        Parameters
        ------------
        control_dir: Path | None
            Directory storing multiplexed control sockets. Defaults to ~/.ssh.

        Returns
        --------
            None: NoneType object
                Initializes control socket directory.
        """
        self._control_dir: Path = (
            control_dir if control_dir is not None else Path.home() / ".ssh"
        )
        with contextlib.suppress(OSError):
            self._control_dir.mkdir(parents=True, exist_ok=True)

    def get_control_path_pattern(self) -> str:
        """Return the ControlPath option pattern for OpenSSH.

        Parameters
        ------------
        None

        Returns
        --------
            str: string object
                Control socket path pattern using compact SHA1 hash (%C).
        """
        pattern: str = str(self._control_dir / "nvis_mux_%C")
        return pattern

    def build_ssh_args(self, host: str) -> list[str]:
        """Construct standard OpenSSH arguments for multiplexed connection.

        Parameters
        ------------
        host: str
            Target SSH host alias or user@hostname.

        Returns
        --------
            list[str]: list object
                Base argument list for ssh invocation with low-latency flags.
        """
        args: list[str] = [
            "ssh",
            "-o",
            "ControlMaster=auto",
            "-o",
            f"ControlPath={self.get_control_path_pattern()}",
            "-o",
            f"ControlPersist={self.DEFAULT_CONTROL_PERSIST}",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "GSSAPIAuthentication=no",
            "-o",
            "ForwardX11=no",
            "-o",
            "ForwardAgent=no",
            "-o",
            "Compression=no",
            "-o",
            "IPQoS=lowdelay",
            "-o",
            "Ciphers=aes128-gcm@openssh.com,chacha20-poly1305@openssh.com",
            "-o",
            "ServerAliveInterval=30",
            "-o",
            "ServerAliveCountMax=3",
            host,
        ]
        return args

    def build_tunnel_args(
        self, host: str, local_port: int, remote_port: int
    ) -> list[str]:
        """Construct SSH port forwarding arguments for remote range streaming.

        Parameters
        ------------
        host: str
            Target SSH host alias.
        local_port: int
            Local port to listen on.
        remote_port: int
            Remote port to forward to on localhost.

        Returns
        --------
            list[str]: list object
                Command line arguments for establishing a background tunnel.
        """
        tunnel_spec: str = f"{local_port}:localhost:{remote_port}"
        args: list[str] = [
            "ssh",
            "-N",
            "-L",
            tunnel_spec,
            "-o",
            "ControlMaster=auto",
            "-o",
            f"ControlPath={self.get_control_path_pattern()}",
            "-o",
            f"ControlPersist={self.DEFAULT_CONTROL_PERSIST}",
            "-o",
            "BatchMode=yes",
            "-o",
            "GSSAPIAuthentication=no",
            "-o",
            "IPQoS=lowdelay",
            host,
        ]
        return args

    async def _cleanup_process(
        self, proc: asyncio.subprocess.Process | None
    ) -> None:
        """Terminate and reap an asyncio subprocess safely if still alive.

        Parameters
        ------------
        proc: asyncio.subprocess.Process | None
            Subprocess handle to clean up.

        Returns
        --------
            None: NoneType object
                Ensures subprocess termination without leaking handles.
        """
        if proc is None:
            return
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError, OSError):
                proc.kill()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(proc.wait(), timeout=2.0)

    async def run_command_bytes(
        self,
        host: str,
        command: list[str] | str,
        timeout_seconds: float = 60.0,
    ) -> tuple[int, bytes, bytes]:
        """Execute a command on a remote host over SSH and return raw bytes.

        Parameters
        ------------
        host: str
            Target SSH host alias.
        command: list[str] | str
            Command and arguments to execute remotely.
        timeout_seconds: float
            Execution timeout in seconds. Defaults to 60.0.

        Returns
        --------
            tuple[int, bytes, bytes]: tuple object
                Tuple of (exit_code, stdout_bytes, stderr_bytes).
        """
        base_ssh: list[str] = self.build_ssh_args(host)
        cmd_str: str = (
            " ".join(command) if isinstance(command, list) else command
        )
        full_cmd: list[str] = [*base_ssh, cmd_str]

        process: asyncio.subprocess.Process | None = None
        try:
            process = await asyncio.create_subprocess_exec(
                *full_cmd,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                process.communicate(), timeout=timeout_seconds
            )
            code: int = (
                process.returncode if process.returncode is not None else 0
            )
            return (code, stdout_bytes, stderr_bytes)
        except TimeoutError:
            err_msg: bytes = (
                f"SSH command timed out after {timeout_seconds}s".encode()
            )
            return (-2, b"", err_msg)
        except Exception as exc:
            err_msg = f"SSH execution failed: {exc}".encode()
            return (-1, b"", err_msg)
        finally:
            await self._cleanup_process(process)

    async def run_command(
        self,
        host: str,
        command: list[str] | str,
        timeout_seconds: float = 60.0,
    ) -> tuple[int, str, str]:
        """Execute a command on a remote host over SSH and return text output.

        Parameters
        ------------
        host: str
            Target SSH host alias.
        command: list[str] | str
            Command string or argument list.
        timeout_seconds: float
            Execution timeout in seconds. Defaults to 60.0.

        Returns
        --------
            tuple[int, str, str]: tuple object
                Tuple of (exit_code, stdout_str, stderr_str).
        """
        code, stdout_bytes, stderr_bytes = await self.run_command_bytes(
            host, command, timeout_seconds=timeout_seconds
        )
        out_str: str = stdout_bytes.decode("utf-8", errors="replace")
        err_str: str = stderr_bytes.decode("utf-8", errors="replace")
        return (code, out_str, err_str)


__all__: list[str] = ["SSHControlMasterPool"]
