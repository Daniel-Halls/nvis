"""Threaded HTTP server and REST API bridge for the nVIS WebGL2 platform.

Serves the nVIS single-page visualization platform, manages declarative
NiiVueSceneSpec state (volumes, surfaces, CIFTI/GIfTI overlays, tractography),
lists local and remote SSH directories, inspects file headers, performs offline
FSL atlas and Neurosynth coordinate lookups, and streams files with HTTP Range.
"""

import json
import mimetypes
import os
import re
import socket
import tempfile
import threading
import uuid
from collections.abc import Sequence
from datetime import datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from socketserver import ThreadingMixIn
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from nvis.file_explorer import LocalFileExplorer
from nvis.fsl_atlas import FSLAtlasClient, query_fsl_coordinates
from nvis.header_inspector import NeuroHeaderInspector
from nvis.mcp_server import NVisMCPServer
from nvis.neurosynth import query_neurosynth_coordinates
from nvis.schemas import (
    NeuroHeaderInfo,
    NiiVueLayerSpec,
    NiiVueSceneSpec,
    SceneImageSpec,
    SurfaceOverlaySpec,
)
from nvis.themes import ThemeRegistry


def find_available_port(
    host: str = "127.0.0.1", start_port: int = 8421, max_attempts: int = 50
) -> int:
    """Find the first open TCP port beginning at start_port.

    Parameters
    ------------
    host: str
        Target binding host address. Defaults to '127.0.0.1'.
    start_port: int
        Port number to test first. Defaults to 8421.
    max_attempts: int
        Maximum consecutive ports to test. Defaults to 50.

    Returns
    --------
        int: integer port number
            Available TCP port for binding.
    """
    for candidate in range(start_port, start_port + max_attempts):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host, candidate))
                return candidate
            except OSError:
                continue
    return start_port


class NVisHTTPServer(ThreadingMixIn, HTTPServer):
    """Threaded HTTP server carrying active scene and workspace state for nVIS.

    Parameters
    ------------
    server_address: tuple[str, int]
        Host IP and port tuple.
    RequestHandlerClass: type[BaseHTTPRequestHandler]
        Handler class constructing per-request responses.

    Returns
    --------
        NVisHTTPServer: NVisHTTPServer instance
            Server instance with typed scene and state attributes.
    """

    daemon_threads: bool = True
    allow_reuse_address: bool = True
    active_scene: NiiVueSceneSpec | None = None
    latest_selection: dict[str, Any] | None = None
    workspace_dir: Path | None = None
    restrict_to_allowed_roots: bool = False
    allowed_roots: list[Path] = []
    atlas_db_path: Path | None = None
    mcp: NVisMCPServer | None = None
    snapshot_dir: Path | None = None


class NVisBridgeHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the nVIS SPA, REST APIs, and byte-range streams.

    Parameters
    ------------
    request: Any
        Underlying socket connection request.
    client_address: tuple[str, int]
        Tuple of client IP address and port.
    server: HTTPServer
        Parent HTTP server instance.

    Returns
    --------
        NVisBridgeHandler: NVisBridgeHandler instance
            Constructed handler instance.
    """

    server_version: str = "nVIS/0.1"
    server: NVisHTTPServer

    def handle_get(self) -> None:
        """Route incoming GET requests for SPA assets, APIs, or file streams.

        Parameters
        ------------
        None

        Returns
        --------
            None: NoneType object
                Dispatches and writes HTTP response.
        """
        parsed_url = urlparse(self.path)
        path: str = parsed_url.path

        if path in ("/", "/index.html"):
            self._serve_static_file("index.html")
        elif path == "/splash.html":
            self._serve_static_file("splash.html")
        elif path.startswith("/css/") or path.startswith("/js/"):
            self._serve_static_file(path.lstrip("/"))
        elif path == "/api/scene":
            self._serve_scene_spec()
        elif path == "/api/scene/selection":
            self._serve_selection()
        elif path == "/api/hosts":
            self._serve_hosts()
        elif path == "/api/themes":
            self._serve_themes()
        elif path == "/api/header":
            query_params = parse_qs(parsed_url.query)
            uri_list = query_params.get("uri", [])
            self._serve_header_info(uri_list[0] if uri_list else "")
        elif path.startswith("/api/file"):
            target_uri: str = self._extract_file_uri(path, parsed_url.query)
            self._serve_file_stream(target_uri, send_body=True)
        elif path == "/api/fs/list":
            query_params = parse_qs(parsed_url.query)
            path_list = query_params.get("path", [])
            host_list = query_params.get("host", [])
            req_path: str | None = path_list[0] if path_list else None
            req_host: str = host_list[0] if host_list else "localhost"
            self._serve_fs_list(req_path, req_host)
        elif path == "/api/neurosynth":
            query_params = parse_qs(parsed_url.query)
            x_val = query_params.get("x", ["0.0"])[0]
            y_val = query_params.get("y", ["0.0"])[0]
            z_val = query_params.get("z", ["0.0"])[0]
            radius_val = query_params.get("radius", ["6"])[0]
            top_val = query_params.get("top", ["10"])[0]
            min_prob_val = query_params.get("min_prob", ["5.0"])[0]
            atlas_val = query_params.get("atlas", [])
            self._serve_neurosynth(
                x_val,
                y_val,
                z_val,
                radius_val,
                top_val,
                min_prob_val,
                atlas_val if atlas_val else None,
            )
        elif path == "/api/fsl-atlas":
            query_params = parse_qs(parsed_url.query)
            x_val = query_params.get("x", ["0.0"])[0]
            y_val = query_params.get("y", ["0.0"])[0]
            z_val = query_params.get("z", ["0.0"])[0]
            min_prob_val = query_params.get("min_prob", ["5.0"])[0]
            atlas_val = query_params.get("atlas", [])
            self._serve_fsl_atlas(
                x_val,
                y_val,
                z_val,
                min_prob_val,
                atlas_val if atlas_val else None,
            )
        elif path == "/api/fsl-atlas/search":
            query_params = parse_qs(parsed_url.query)
            q_val = query_params.get("q", [""])[0]
            atlas_val = query_params.get("atlas", [])
            self._serve_fsl_search(q_val, atlas_val if atlas_val else None)
        elif path == "/api/fsl-atlas/list":
            self._serve_fsl_atlas_list()
        elif path == "/mcp":
            self.send_error(405, "MCP requests must use POST")
        else:
            self.send_error(404, "Not Found")

    def handle_post(self) -> None:
        """Route incoming POST requests for scene updates or file opening.

        Parameters
        ------------
        None

        Returns
        --------
            None: NoneType object
                Processes JSON payload and sends HTTP response.
        """
        parsed_url = urlparse(self.path)
        if parsed_url.path == "/api/scene":
            self._handle_post_scene()
        elif parsed_url.path == "/api/scene/selection":
            self._handle_post_selection()
        elif parsed_url.path == "/api/open-dialog":
            self._handle_open_dialog()
        elif parsed_url.path == "/api/fs/open":
            self._handle_fs_open()
        elif parsed_url.path == "/api/snapshot":
            name_list = parse_qs(parsed_url.query).get("name", [])
            self._handle_snapshot(name_list[0] if name_list else "view")
        elif parsed_url.path == "/mcp":
            self._handle_mcp()
        else:
            self.send_error(404, "Not Found")

    def handle_head(self) -> None:
        """Handle incoming HTTP HEAD requests for byte-range volume checks.

        Parameters
        ------------
        None

        Returns
        --------
            None: NoneType object
                Sends HTTP headers without body.
        """
        parsed_url = urlparse(self.path)
        path: str = parsed_url.path
        if path.startswith("/api/file"):
            target_uri: str = self._extract_file_uri(path, parsed_url.query)
            self._serve_file_stream(target_uri, send_body=False)
        elif path in ("/", "/index.html"):
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
        else:
            self.send_error(404, "Not Found")

    def handle_options(self) -> None:
        """Handle CORS pre-flight requests from browser clients.

        Parameters
        ------------
        None

        Returns
        --------
            None: NoneType object
                Sends CORS pre-flight headers.
        """
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", self._get_cors_origin())
        self.send_header(
            "Access-Control-Allow-Methods", "GET, POST, HEAD, OPTIONS"
        )
        self.send_header(
            "Access-Control-Allow-Headers",
            "Range, Content-Type, Accept, Origin",
        )
        self.end_headers()

    do_GET = handle_get
    do_POST = handle_post
    do_HEAD = handle_head
    do_OPTIONS = handle_options

    def _get_cors_origin(self) -> str:
        """Determine permitted CORS origin matching localhost or 127.0.0.1.

        Parameters
        ------------
        None

        Returns
        --------
            str: string object
                Permitted Origin string.
        """
        origin_hdr: str | None = self.headers.get("Origin")
        if origin_hdr and re.match(
            r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$", origin_hdr
        ):
            return origin_hdr
        return "http://127.0.0.1"

    def _is_local_request(self) -> bool:
        """Check that a request was addressed to, and sent by, this machine.

        Guards endpoints that act on the user's behalf against web pages, which
        can reach loopback ports through the browser or DNS rebinding.

        Parameters
        ------------
        None

        Returns
        --------
            bool: boolean object
                True if Host is loopback and any Origin is loopback too.
        """
        host_name: str = self.headers.get("Host", "").rsplit(":", 1)[0]
        origin_hdr: str | None = self.headers.get("Origin")
        return host_name in ("localhost", "127.0.0.1") and (
            origin_hdr is None or origin_hdr == self._get_cors_origin()
        )

    def _handle_mcp(self) -> None:
        """Answer one MCP JSON-RPC message over the streamable HTTP transport.

        Parameters
        ------------
        None

        Returns
        --------
            None: NoneType object
                Sends a JSON-RPC response, or 202 for notifications.
        """
        if not self._is_local_request() or self.server.mcp is None:
            self.send_error(403, "MCP is only available to local clients")
            return
        try:
            content_len: int = int(self.headers.get("Content-Length", 0))
            message: Any = json.loads(self.rfile.read(content_len))
            if not isinstance(message, dict):
                raise ValueError("expected a single JSON-RPC object")
        except ValueError as err:
            self._send_json(
                {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {err}"},
                },
                status_code=400,
            )
            return

        response: dict[str, Any] | None = self.server.mcp.handle_request(message)
        if response is None:
            self.send_response(202)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        self._send_json(response)

    def _handle_snapshot(self, name: str) -> None:
        """Save a PNG of the current view, posted by the app, to Downloads.

        Parameters
        ------------
        name: str
            Descriptive name used to build the filename.

        Returns
        --------
            None: NoneType object
                Sends JSON with the saved file path.
        """
        if not self._is_local_request():
            self.send_error(403, "Snapshots can only be saved by the app")
            return
        content_len: int = int(self.headers.get("Content-Length", 0))
        png_bytes: bytes = self.rfile.read(content_len)
        if not png_bytes.startswith(NeuroHeaderInspector.PNG_SIGNATURE):
            self.send_error(400, "Snapshot is not a PNG image")
            return

        downloads: Path = Path.home() / "Downloads"
        out_dir: Path = self.server.snapshot_dir or (
            downloads if downloads.is_dir() else Path.home()
        )
        stem: str = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "view"
        stamp: str = datetime.now().strftime("%Y%m%d-%H%M%S-%f")[:-3]
        out_path: Path = out_dir / f"nvis_{stem[:120]}_{stamp}.png"
        try:
            out_path.write_bytes(png_bytes)
        except OSError as err:
            self.send_error(500, f"Could not save image: {err.strerror}")
            return
        self._send_json({"status": "ok", "path": str(out_path)})

    def _send_json(self, payload: Any, status_code: int = 200) -> None:
        """Serialize a Python object as JSON and write HTTP response.

        Parameters
        ------------
        payload: Any
            JSON-serializable Python object.
        status_code: int
            HTTP status code. Defaults to 200.

        Returns
        --------
            None: NoneType object
                Writes JSON response bytes.
        """
        payload_bytes: bytes = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Access-Control-Allow-Origin", self._get_cors_origin())
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload_bytes)))
        self.end_headers()
        self.wfile.write(payload_bytes)

    def _make_explorer(self) -> LocalFileExplorer:
        """Instantiate LocalFileExplorer anchored to active workspace when set.

        Parameters
        ------------
        None

        Returns
        --------
            LocalFileExplorer: LocalFileExplorer instance
                Configured filesystem explorer.
        """
        ws_dir: Path | None = getattr(self.server, "workspace_dir", None)
        explorer: LocalFileExplorer = LocalFileExplorer(default_dir=ws_dir)
        return explorer

    def _extract_file_uri(self, path: str, query: str) -> str:
        """Extract decoded target file URI or path from an /api/file request.

        Parameters
        ------------
        path: str
            Parsed HTTP request path component.
        query: str
            Parsed HTTP query string component.

        Returns
        --------
            str: string object
                Decoded URI or path string requested for streaming.
        """
        query_params: dict[str, list[str]] = parse_qs(query)
        uri_list: list[str] = query_params.get("uri", [])
        target_uri: str = uri_list[0] if uri_list else ""
        if not target_uri and len(path) > len("/api/file/"):
            target_uri = unquote(path[len("/api/file/") :])
        return target_uri

    def is_path_permitted(self, file_path: Path) -> bool:
        """Verify resolved path is safe to read or browse on localhost.

        Parameters
        ------------
        file_path: Path
            Resolved absolute path to verify.

        Returns
        --------
            bool: boolean object
                True if path avoids sensitive system directories and passes
                any strict allowed-root policy.
        """
        try:
            resolved_target: Path = file_path.resolve()
            forbidden_roots: list[Path] = [
                Path.home() / ".ssh",
                Path.home() / ".aws",
                Path.home() / ".gnupg",
                Path("/etc"),
                Path("/private/etc"),
                Path("/var/root"),
                Path("/System"),
            ]
            for f_root in forbidden_roots:
                try:
                    res_f: Path = f_root.resolve()
                    if (
                        resolved_target == res_f
                        or res_f in resolved_target.parents
                    ):
                        return False
                except Exception:
                    pass

            if not getattr(self.server, "restrict_to_allowed_roots", False):
                return True

            allowed: list[Path] = getattr(self.server, "allowed_roots", [])
            if not allowed:
                allowed = [
                    Path.cwd(),
                    Path.home(),
                    Path(tempfile.gettempdir()),
                ]
            for root in allowed:
                resolved_root: Path = root.resolve()
                if (
                    resolved_target == resolved_root
                    or resolved_root in resolved_target.parents
                ):
                    return True
        except Exception:
            return False
        return False

    def _serve_static_file(self, relative_path: str) -> None:
        """Serve a static asset from the nvis/static directory.

        Parameters
        ------------
        relative_path: str
            Relative file path inside nvis/static.

        Returns
        --------
            None: NoneType object
                Sends static file bytes or 404.
        """
        static_root: Path = (Path(__file__).resolve().parent / "static").resolve()
        target: Path = (static_root / relative_path).resolve()
        if not target.is_file() or not target.is_relative_to(static_root):
            self.send_error(404, "Static asset not found")
            return

        mime_type, _ = mimetypes.guess_type(str(target))
        content: bytes = target.read_bytes()
        is_text: bool = bool(
            mime_type
            and mime_type.startswith(("text/", "application/javascript"))
        )
        content_type: str = (
            f"{mime_type}; charset=utf-8"
            if is_text
            else (mime_type or "application/octet-stream")
        )
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _serve_scene_spec(self) -> None:
        """Return the currently active declarative scene specification as JSON.

        Parameters
        ------------
        None

        Returns
        --------
            None: NoneType object
                Sends JSON scene response.
        """
        scene: NiiVueSceneSpec | None = getattr(
            self.server, "active_scene", None
        )
        if scene is None:
            self._send_json({})
            return
        self._send_json(scene.model_dump())

    def _handle_post_scene(self) -> None:
        """Update active scene specification from JSON POST body.

        Parameters
        ------------
        None

        Returns
        --------
            None: NoneType object
                Validates and stores scene specification.
        """
        try:
            content_len: int = int(self.headers.get("Content-Length", 0))
            body: bytes = self.rfile.read(content_len)
            payload: dict[str, Any] = json.loads(body.decode("utf-8"))
            scene_spec: NiiVueSceneSpec = NiiVueSceneSpec.model_validate(
                payload
            )
            self.server.active_scene = scene_spec
            self._send_json({"status": "ok", "scene_id": scene_spec.scene_id})
        except Exception as err:
            self.send_error(400, f"Invalid scene specification: {err}")

    def _handle_post_selection(self) -> None:
        """Record latest clicked 3D MNI coordinate selection from frontend.

        Parameters
        ------------
        None

        Returns
        --------
            None: NoneType object
                Stores selection payload and acknowledges receipt.
        """
        try:
            content_len: int = int(self.headers.get("Content-Length", 0))
            body: bytes = self.rfile.read(content_len)
            payload: dict[str, Any] = json.loads(body.decode("utf-8"))
            self.server.latest_selection = payload
            self._send_json({"status": "ok", "recorded": True})
        except Exception as err:
            self.send_error(400, f"Invalid selection payload: {err}")

    def _serve_selection(self) -> None:
        """Return the most recently clicked 3D coordinate selection.

        Parameters
        ------------
        None

        Returns
        --------
            None: NoneType object
                Sends JSON selection response.
        """
        sel: dict[str, Any] | None = getattr(
            self.server, "latest_selection", None
        )
        self._send_json(sel or {})

    def _serve_hosts(self) -> None:
        """Serve JSON list of available local and remote SSH hosts.

        Parameters
        ------------
        None

        Returns
        --------
            None: NoneType object
                Sends JSON host list response.
        """
        explorer: LocalFileExplorer = self._make_explorer()
        self._send_json(explorer.get_available_hosts())

    def _serve_themes(self) -> None:
        """Serve built-in nVIS UI theme definitions as JSON.

        Parameters
        ------------
        None

        Returns
        --------
            None: NoneType object
                Sends JSON theme catalog.
        """
        registry: ThemeRegistry = ThemeRegistry()
        self._send_json({"themes": registry.list_themes()})

    def _serve_header_info(self, uri: str) -> None:
        """Inspect and return parsed NIfTI/CIFTI/GIfTI header metadata.

        Parameters
        ------------
        uri: str
            Local path or file:// URI of the file to inspect.

        Returns
        --------
            None: NoneType object
                Sends JSON NeuroHeaderInfo response.
        """
        if not uri:
            self.send_error(400, "Missing uri parameter")
            return

        clean_path: str = uri
        if clean_path.startswith("file://"):
            clean_path = unquote(urlparse(clean_path).path)
        target: Path = Path(clean_path).resolve()

        if not self.is_path_permitted(target):
            self.send_error(403, f"Access denied: {clean_path}")
            return
        if not target.is_file():
            self.send_error(404, f"File not found: {clean_path}")
            return

        inspector: NeuroHeaderInspector = NeuroHeaderInspector()
        header_info: NeuroHeaderInfo = inspector.inspect_file(target)
        self._send_json(header_info.model_dump())

    def _serve_neurosynth(
        self,
        x_str: str,
        y_str: str,
        z_str: str,
        radius_str: str = "6",
        top_str: str = "10",
        min_prob_str: str = "5.0",
        atlas_filter: list[str] | None = None,
    ) -> None:
        """Serve combined Neurosynth functional terms and offline FSL anatomy.

        Parameters
        ------------
        x_str: str
            MNI X coordinate string.
        y_str: str
            MNI Y coordinate string.
        z_str: str
            MNI Z coordinate string.
        radius_str: str
            Sphere radius string. Defaults to "6".
        top_str: str
            Top associations count string. Defaults to "10".
        min_prob_str: str
            FSL minimum probability threshold string. Defaults to "5.0".
        atlas_filter: list[str] | None
            Optional atlas filter list. Defaults to None.

        Returns
        --------
            None: NoneType object
                Sends combined JSON response.
        """
        try:
            x_val: float = float(x_str)
            y_val: float = float(y_str)
            z_val: float = float(z_str)
            rad_val: int = int(radius_str)
            top_val: int = int(top_str)
            min_p: float = float(min_prob_str)
        except (ValueError, TypeError):
            self.send_error(400, "Invalid coordinate, radius, or top parameter.")
            return

        db_path: Path | None = getattr(self.server, "atlas_db_path", None)
        ns_result = query_neurosynth_coordinates(
            x=x_val, y=y_val, z=z_val, radius=rad_val, top_n=top_val
        )
        fsl_result = query_fsl_coordinates(
            x=x_val,
            y=y_val,
            z=z_val,
            atlas_filter=atlas_filter,
            min_prob=min_p,
            db_path=db_path,
        )

        payload_dict: dict[str, Any] = ns_result.to_dict()
        payload_dict["fsl_anatomy"] = fsl_result.to_dict()
        self._send_json(payload_dict)

    def _serve_fsl_atlas(
        self,
        x_str: str,
        y_str: str,
        z_str: str,
        min_prob_str: str = "5.0",
        atlas_filter: list[str] | None = None,
    ) -> None:
        """Serve offline FSL anatomical region hits for an MNI coordinate.

        Parameters
        ------------
        x_str: str
            MNI X coordinate string.
        y_str: str
            MNI Y coordinate string.
        z_str: str
            MNI Z coordinate string.
        min_prob_str: str
            Minimum probability threshold string. Defaults to "5.0".
        atlas_filter: list[str] | None
            Optional list of atlas keys. Defaults to None.

        Returns
        --------
            None: NoneType object
                Sends JSON FSL atlas lookup response.
        """
        try:
            x_val: float = float(x_str)
            y_val: float = float(y_str)
            z_val: float = float(z_str)
            min_p: float = float(min_prob_str)
        except (ValueError, TypeError):
            self.send_error(400, "Invalid coordinate or probability parameter.")
            return

        db_path: Path | None = getattr(self.server, "atlas_db_path", None)
        result = query_fsl_coordinates(
            x=x_val,
            y=y_val,
            z=z_val,
            atlas_filter=atlas_filter,
            min_prob=min_p,
            db_path=db_path,
        )
        self._send_json(result.to_dict())

    def _serve_fsl_search(
        self, query_str: str, atlas_filter: list[str] | None = None
    ) -> None:
        """Serve reverse anatomical region search results across 20 FSL atlases.

        Parameters
        ------------
        query_str: str
            Substring query for anatomical region or tract name.
        atlas_filter: list[str] | None
            Optional atlas keys filter. Defaults to None.

        Returns
        --------
            None: NoneType object
                Sends JSON list of matching regions with MNI centers of gravity.
        """
        db_path: Path | None = getattr(self.server, "atlas_db_path", None)
        client: FSLAtlasClient = FSLAtlasClient(db_path=db_path)
        matches = client.search_regions(
            query=query_str, atlas_filter=atlas_filter
        )
        self._send_json(
            {
                "query": query_str,
                "count": len(matches),
                "results": [m.to_dict() for m in matches],
            }
        )

    def _serve_fsl_atlas_list(self) -> None:
        """Serve the catalog of bundled offline FSL atlases.

        Parameters
        ------------
        None

        Returns
        --------
            None: NoneType object
                Sends JSON atlas catalog.
        """
        db_path: Path | None = getattr(self.server, "atlas_db_path", None)
        client: FSLAtlasClient = FSLAtlasClient(db_path=db_path)
        atlases = client.list_atlases()
        self._send_json(
            {
                "available": client.is_available(),
                "count": len(atlases),
                "atlases": atlases,
            }
        )

    def _serve_fs_list(
        self, dir_path: str | None, host: str = "localhost"
    ) -> None:
        """Serve JSON listing of local or remote directory contents.

        Parameters
        ------------
        dir_path: str | None
            Directory path to inspect. Defaults to None.
        host: str
            Target host identifier. Defaults to 'localhost'.

        Returns
        --------
            None: NoneType object
                Sends JSON directory listing response.
        """
        if host in ("localhost", "127.0.0.1") and dir_path:
            target_dir: Path = Path(dir_path).resolve()
            if not self.is_path_permitted(target_dir):
                self.send_error(403, f"Access denied: {dir_path}")
                return

        explorer: LocalFileExplorer = self._make_explorer()
        listing: dict[str, Any] = explorer.list_directory(
            dir_path=dir_path, host=host
        )
        self._send_json(listing)

    def _handle_open_dialog(self) -> None:
        """Trigger native host OS file explorer and activate selected file.

        Parameters
        ------------
        None

        Returns
        --------
            None: NoneType object
                Sends JSON response with selection outcome and scene metadata.
        """
        mode: str = "replace"
        reference: dict[str, str] | None = None
        try:
            content_len: int = int(self.headers.get("Content-Length", 0))
            if content_len > 0:
                body: bytes = self.rfile.read(content_len)
                req_data: dict[str, Any] = json.loads(body.decode("utf-8"))
                mode = str(req_data.get("mode", "replace"))
                reference = req_data.get("reference")
        except Exception:
            mode = "replace"

        explorer: LocalFileExplorer = self._make_explorer()
        outcome: dict[str, Any] = explorer.pick_file_dialog()
        status: str = outcome.get("status", "canceled")
        if status == "ok":
            selected_path: str = outcome["path"]
            try:
                resp_data: dict[str, Any] = self._build_open_response(
                    local_path=Path(selected_path).resolve(),
                    host="localhost",
                    display_name=Path(selected_path).name,
                    mode=mode,
                    reference=reference,
                )
            except ValueError as err:
                self.send_error(400, str(err))
                return
            self._send_json(resp_data)
            return
        self._send_json(outcome)

    def _handle_fs_open(self) -> None:
        """Open a volume, surface, CIFTI, or tractography file and update scene.

        Parameters
        ------------
        None

        Returns
        --------
            None: NoneType object
                Sends JSON response with asset metadata and updated scene.
        """
        try:
            content_len: int = int(self.headers.get("Content-Length", 0))
            body: bytes = self.rfile.read(content_len)
            payload: dict[str, Any] = json.loads(body.decode("utf-8"))
            target_path_str: str = payload.get("path", "")
            req_host: str = (payload.get("host") or "localhost").strip()
            mode: str = str(payload.get("mode") or "replace").strip().lower()
            surface_path_str: str | None = payload.get("surface_path")
            reference: dict[str, str] | None = payload.get("reference")

            if req_host in ("localhost", "127.0.0.1"):
                target_path: Path = Path(target_path_str).resolve()
                if not self.is_path_permitted(target_path):
                    self.send_error(403, f"Access denied: {target_path_str}")
                    return
                if not target_path.is_file():
                    self.send_error(404, f"File not found: {target_path_str}")
                    return

                resp_data: dict[str, Any] = self._build_open_response(
                    local_path=target_path,
                    host="localhost",
                    display_name=target_path.name,
                    mode=mode,
                    surface_path=(
                        Path(surface_path_str).resolve()
                        if surface_path_str
                        else None
                    ),
                    reference=reference,
                )
            else:
                explorer: LocalFileExplorer = self._make_explorer()
                try:
                    staged_path: Path = explorer.stage_remote_volume(
                        host=req_host, remote_path=target_path_str
                    )
                except FileNotFoundError as fnf_err:
                    self.send_error(404, str(fnf_err))
                    return

                display_name: str = (
                    os.path.basename(target_path_str.rstrip("/"))
                    or staged_path.name
                )
                resp_data = self._build_open_response(
                    local_path=staged_path,
                    host=req_host,
                    display_name=display_name,
                    mode=mode,
                    remote_path=target_path_str,
                    reference=reference,
                )

            self._send_json(resp_data)
        except Exception as err:
            self.send_error(400, f"Failed to open file: {err}")

    def _build_open_response(
        self,
        local_path: Path,
        host: str,
        display_name: str,
        mode: str = "replace",
        surface_path: Path | None = None,
        remote_path: str | None = None,
        reference: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Construct scene update and metadata payload for an opened asset.

        Parameters
        ------------
        local_path: Path
            Resolved local path (direct or staged from SSH).
        host: str
            Source host label.
        display_name: str
            Human-readable display filename.
        mode: str
            'replace' to create a fresh scene, 'overlay' to layer onto active, or
            'compare' to overlay onto reference. Defaults to 'replace'.
        surface_path: Path | None
            Optional explicit cortical surface mesh for CIFTI/GIfTI overlays.
        remote_path: str | None
            Original remote path when staged over SSH.
        reference: dict[str, str] | None
            Reference volume ('artifact_uri', 'name') for 'compare' mode.

        Returns
        --------
            dict[str, Any]: dictionary object
                Open response containing status, asset_kind, companion_surfaces,
                header info, and updated scene manifest.
        """
        inspector: NeuroHeaderInspector = NeuroHeaderInspector()
        header_info: NeuroHeaderInfo = inspector.inspect_file(local_path)
        asset_kind: str = header_info.asset_kind
        explorer: LocalFileExplorer = self._make_explorer()

        companion_surfaces: list[str] = []
        if asset_kind == "cifti":
            if surface_path is not None and surface_path.is_file():
                companion_surfaces = [str(surface_path)]
            elif host in ("localhost", "127.0.0.1"):
                companion_surfaces = [
                    str(p) for p in explorer.find_companion_surfaces(local_path)
                ]

        scene: NiiVueSceneSpec
        if mode == "compare":
            scene = self._create_compare_scene(
                local_path, asset_kind, display_name, reference
            )
        else:
            scene = self._create_or_update_scene(
                file_path=local_path,
                asset_kind=asset_kind,
                host=host,
                display_name=display_name,
                mode=mode,
                companion_surfaces=companion_surfaces,
            )
        self.server.active_scene = scene

        resp: dict[str, Any] = {
            "status": "ok",
            "host": host,
            "path": str(local_path),
            "title": display_name,
            "asset_kind": asset_kind,
            "mode": mode,
            "companion_surfaces": companion_surfaces,
            "header": header_info.model_dump(),
            "scene": scene.model_dump(),
        }
        if remote_path is not None:
            resp["remote_path"] = remote_path
        return resp

    def _create_compare_scene(
        self,
        moving_path: Path,
        asset_kind: str,
        display_name: str,
        reference: dict[str, str] | None,
    ) -> NiiVueSceneSpec:
        """Overlay a moving volume in red on a grey reference volume.

        Parameters
        ------------
        moving_path: Path
            Resolved local path of the moving volume.
        asset_kind: str
            Asset kind of the moving file.
        display_name: str
            Display filename of the moving volume.
        reference: dict[str, str] | None
            Reference volume with 'artifact_uri' and 'name'.

        Returns
        --------
            NiiVueSceneSpec: NiiVueSceneSpec instance
                Two-volume comparison scene.
        """
        if not reference or not reference.get("artifact_uri"):
            raise ValueError("Open a reference volume before comparing")
        if asset_kind != "volume":
            raise ValueError(f"{display_name} is not a volume")
        ref_uri: str = reference["artifact_uri"]
        ref_name: str = reference.get("name") or Path(ref_uri).name
        scene: NiiVueSceneSpec = NiiVueSceneSpec(
            scene_id=f"scene_{uuid.uuid4().hex[:8]}",
            title=f"nVIS Compare: {ref_name} vs {display_name}",
            volumes=[
                NiiVueLayerSpec(artifact_uri=ref_uri, name=ref_name),
                NiiVueLayerSpec(
                    artifact_uri=str(moving_path),
                    name=display_name,
                    colormap="red",
                    opacity=0.5,
                ),
            ],
        )
        return scene

    def _create_or_update_scene(
        self,
        file_path: Path,
        asset_kind: str,
        host: str,
        display_name: str,
        mode: str,
        companion_surfaces: list[str],
    ) -> NiiVueSceneSpec:
        """Create a new NiiVueSceneSpec or append an overlay to the active one.

        Parameters
        ------------
        file_path: Path
            Resolved local asset path.
        asset_kind: str
            Asset kind ('volume', 'surface', 'cifti', 'tractography', 'image',
            'other').
        host: str
            Source host label.
        display_name: str
            Display filename.
        mode: str
            'replace' or 'overlay'.
        companion_surfaces: list[str]
            Optional discovered companion surface mesh paths for CIFTI overlays.

        Returns
        --------
            NiiVueSceneSpec: NiiVueSceneSpec instance
                Updated declarative scene manifest.
        """
        existing: NiiVueSceneSpec | None = (
            self.server.active_scene if mode == "overlay" else None
        )
        volumes: list[NiiVueLayerSpec] = (
            list(existing.volumes) if existing else []
        )
        meshes: list[NiiVueLayerSpec] = (
            list(existing.meshes) if existing else []
        )
        tracts: list[str] = (
            list(existing.tractography_uris) if existing else []
        )
        images: list[SceneImageSpec] = list(existing.images) if existing else []
        slice_type = existing.slice_type if existing else "multiplanar"

        if asset_kind == "surface":
            meshes.append(
                NiiVueLayerSpec(
                    artifact_uri=str(file_path),
                    name=display_name,
                    colormap="gray",
                    opacity=1.0,
                )
            )
            if not volumes:
                slice_type = "render3d"
        elif asset_kind == "cifti":
            overlay_spec: SurfaceOverlaySpec = SurfaceOverlaySpec(
                artifact_uri=str(file_path),
                name=display_name,
                colormap="warm",
                opacity=1.0,
            )
            if meshes:
                for idx, mesh_layer in enumerate(meshes):
                    updated_layers = [*mesh_layer.layers, overlay_spec]
                    meshes[idx] = mesh_layer.model_copy(
                        update={"layers": updated_layers}
                    )
            elif companion_surfaces:
                for surf_str in companion_surfaces:
                    meshes.append(
                        NiiVueLayerSpec(
                            artifact_uri=surf_str,
                            name=Path(surf_str).name,
                            colormap="gray",
                            opacity=1.0,
                            layers=[overlay_spec],
                        )
                    )
            else:
                meshes.append(
                    NiiVueLayerSpec(
                        artifact_uri=str(file_path),
                        name=display_name,
                        colormap="warm",
                        opacity=1.0,
                    )
                )
            if not volumes:
                slice_type = "render3d"
        elif asset_kind == "tractography":
            tracts.append(str(file_path))
            if not volumes:
                slice_type = "render3d"
        elif asset_kind == "image":
            images.append(
                SceneImageSpec(artifact_uri=str(file_path), name=display_name)
            )
        else:
            is_overlay_vol: bool = len(volumes) > 0
            volumes.append(
                NiiVueLayerSpec(
                    artifact_uri=str(file_path),
                    name=display_name,
                    colormap="warm" if is_overlay_vol else "gray",
                    opacity=0.65 if is_overlay_vol else 1.0,
                )
            )

        title_str: str = (
            f"nVIS: {display_name}"
            if host in ("localhost", "127.0.0.1")
            else f"nVIS [{host}]: {display_name}"
        )
        if existing and mode == "overlay":
            title_str = f"{existing.title} + {display_name}"

        scene: NiiVueSceneSpec = NiiVueSceneSpec(
            scene_id=f"scene_{uuid.uuid4().hex[:8]}",
            title=title_str,
            volumes=volumes,
            meshes=meshes,
            tractography_uris=tracts,
            images=images,
            slice_type=slice_type,
        )
        return scene

    def _serve_file_stream(self, uri: str, send_body: bool = True) -> None:
        """Stream local or staged neuroimaging file bytes with Range support.

        Parameters
        ------------
        uri: str
            Raw URI or local file path string.
        send_body: bool
            Whether to write binary file payload after headers.
            Defaults to True.

        Returns
        --------
            None: NoneType object
                Sends binary stream with 200 or 206 Partial Content headers.
        """
        clean_path_str: str = uri
        if clean_path_str.startswith("file://"):
            clean_path_str = unquote(urlparse(clean_path_str).path)
        elif "%" in clean_path_str and not Path(clean_path_str).exists():
            clean_path_str = unquote(clean_path_str)

        local_file: Path = Path(clean_path_str).resolve()
        if not self.is_path_permitted(local_file):
            self.send_error(403, f"Access denied: {clean_path_str}")
            return

        if not local_file.is_file():
            self.send_error(404, f"File not found: {uri}")
            return

        try:
            total_size: int = local_file.stat().st_size
        except OSError:
            self.send_error(500, "Unable to stat file")
            return

        mime_type: str = (
            "image/png"
            if local_file.suffix.lower() == ".png"
            else "application/octet-stream"
        )
        cors_origin: str = self._get_cors_origin()
        range_hdr: str | None = self.headers.get("Range")

        if range_hdr:
            match = re.match(r"^bytes=(\d*)-(\d*)$", range_hdr.strip())
            if not match:
                self.send_response(416, "Range Not Satisfiable")
                self.send_header("Access-Control-Allow-Origin", cors_origin)
                self.send_header("Content-Range", f"bytes */{total_size}")
                self.end_headers()
                return

            s_str, e_str = match.groups()
            if not s_str and not e_str:
                self.send_response(416, "Range Not Satisfiable")
                self.send_header("Access-Control-Allow-Origin", cors_origin)
                self.send_header("Content-Range", f"bytes */{total_size}")
                self.end_headers()
                return

            if not s_str:
                suffix_len: int = int(e_str)
                start: int = max(0, total_size - suffix_len)
                end: int = total_size - 1
            else:
                start = int(s_str)
                end = (
                    min(int(e_str), total_size - 1) if e_str else total_size - 1
                )

            if start >= total_size or start > end:
                self.send_response(416, "Range Not Satisfiable")
                self.send_header("Access-Control-Allow-Origin", cors_origin)
                self.send_header("Content-Range", f"bytes */{total_size}")
                self.end_headers()
                return

            length: int = end - start + 1
            self.send_response(206, "Partial Content")
            self.send_header("Access-Control-Allow-Origin", cors_origin)
            self.send_header(
                "Access-Control-Expose-Headers",
                "Content-Range, Content-Length, Accept-Ranges",
            )
            self.send_header("Content-Type", mime_type)
            self.send_header(
                "Content-Range", f"bytes {start}-{end}/{total_size}"
            )
            self.send_header("Content-Length", str(length))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

            if not send_body:
                return

            with local_file.open("rb") as f:
                f.seek(start)
                left: int = length
                while left > 0:
                    chunk: bytes = f.read(min(65536, left))
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        break
                    left -= len(chunk)
        else:
            self.send_response(200, "OK")
            self.send_header("Access-Control-Allow-Origin", cors_origin)
            self.send_header(
                "Access-Control-Expose-Headers",
                "Content-Range, Content-Length, Accept-Ranges",
            )
            self.send_header("Content-Type", mime_type)
            self.send_header("Content-Length", str(total_size))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

            if not send_body:
                return

            with local_file.open("rb") as f:
                while True:
                    chunk = f.read(65536)
                    if not chunk:
                        break
                    try:
                        self.wfile.write(chunk)
                    except (BrokenPipeError, ConnectionResetError):
                        break

    def log_message(self, format: str, *args: Any) -> None:
        """Suppress standard access logging to stderr.

        Parameters
        ------------
        format: str
            Log format string.
        *args: Any
            Log arguments.

        Returns
        --------
            None: NoneType object
                No-op suppression.
        """
        pass


class NVisServer:
    """Lifecycle controller for the nVIS WebGL2 visualization server.

    Parameters
    ------------
    host: str
        Binding host address. Defaults to '127.0.0.1'.
    port: int
        Binding port number (0 for ephemeral). Defaults to 8421.
    workspace_dir: Path | None
        Default directory for the file explorer. Defaults to Path.cwd().
    atlas_db_path: Path | None
        Optional explicit path to fsl_atlases.db. Defaults to None.

    Returns
    --------
        NVisServer: NVisServer instance
            Constructed server controller.
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8421,
        workspace_dir: Path | None = None,
        atlas_db_path: Path | None = None,
    ) -> None:
        """Initialize nVIS server controller state.

        Parameters
        ------------
        host: str
            Binding host address. Defaults to '127.0.0.1'.
        port: int
            Binding port number. Defaults to 8421.
        workspace_dir: Path | None
            Default explorer directory. Defaults to None.
        atlas_db_path: Path | None
            Optional atlas SQLite path. Defaults to None.

        Returns
        --------
            None: NoneType object
                Initializes server configuration.
        """
        self._host: str = host
        self._port: int = port
        self._workspace_dir: Path = (
            workspace_dir.resolve() if workspace_dir else Path.cwd().resolve()
        )
        self._atlas_db_path: Path | None = atlas_db_path
        self._server: NVisHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._is_running: bool = False
        self._active_scene: NiiVueSceneSpec | None = None

    def start(self) -> str:
        """Start the nVIS HTTP server on a background daemon thread.

        Parameters
        ------------
        None

        Returns
        --------
            str: string object
                Active HTTP URL for the running nVIS server.
        """
        if self._is_running:
            return self.get_url()

        bind_port: int = (
            self._port
            if self._port == 0
            else find_available_port(self._host, self._port)
        )
        server = NVisHTTPServer((self._host, bind_port), NVisBridgeHandler)
        server.active_scene = self._active_scene
        server.workspace_dir = self._workspace_dir
        server.atlas_db_path = self._atlas_db_path
        server.mcp = NVisMCPServer(viewer=self, db_path=self._atlas_db_path)
        self._server = server
        self._port = int(server.server_address[1])
        self._is_running = True

        thread = threading.Thread(
            target=self._server.serve_forever, daemon=True
        )
        self._thread = thread
        thread.start()
        return self.get_url()

    def stop(self) -> None:
        """Stop the nVIS HTTP server cleanly.

        Parameters
        ------------
        None

        Returns
        --------
            None: NoneType object
                Shuts down HTTP server and joins background thread.
        """
        if not self._is_running or self._server is None:
            return

        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._is_running = False

    def is_running(self) -> bool:
        """Check whether the nVIS server is currently running.

        Parameters
        ------------
        None

        Returns
        --------
            bool: boolean object
                True if server is active.
        """
        running: bool = self._is_running
        return running

    @property
    def server(self) -> NVisHTTPServer | None:
        """Retrieve the underlying NVisHTTPServer instance.

        Parameters
        ------------
        None

        Returns
        --------
            NVisHTTPServer | None: server instance or None
                Active HTTP server instance.
        """
        srv: NVisHTTPServer | None = self._server
        return srv

    @property
    def latest_selection(self) -> dict[str, Any] | None:
        """Return the most recently clicked 3D MNI coordinate selection.

        Parameters
        ------------
        None

        Returns
        --------
            dict[str, Any] | None: dictionary or None
                Latest coordinate selection payload.
        """
        if self._server is not None:
            return getattr(self._server, "latest_selection", None)
        return None

    def get_url(self) -> str:
        """Retrieve the canonical browser URL for the active server.

        Parameters
        ------------
        None

        Returns
        --------
            str: string object
                URL string, e.g. 'http://127.0.0.1:8421'.
        """
        url_str: str = f"http://{self._host}:{self._port}"
        return url_str

    def push_scene(self, scene: NiiVueSceneSpec) -> bool:
        """Update the active declarative scene manifest.

        Parameters
        ------------
        scene: NiiVueSceneSpec
            Declarative scene specification model.

        Returns
        --------
            bool: boolean object
                True when scene is updated.
        """
        self._active_scene = scene
        if self._server is not None:
            self._server.active_scene = scene
        return True

    def get_scene(self) -> NiiVueSceneSpec | None:
        """Retrieve the currently active scene specification.

        Parameters
        ------------
        None

        Returns
        --------
            NiiVueSceneSpec | None: NiiVueSceneSpec or None
                Current scene manifest.
        """
        if self._server is not None and self._server.active_scene is not None:
            return self._server.active_scene
        return self._active_scene

    def build_scene_from_paths(
        self,
        paths: Sequence[Path | str],
        overlays: Sequence[Path | str] | None = None,
        surfaces: Sequence[Path | str] | None = None,
        slice_type: str = "multiplanar",
        crosshair_mni: tuple[float, float, float] = (0.0, 0.0, 0.0),
    ) -> NiiVueSceneSpec:
        """Construct and push a scene from one or more neuroimaging file paths.

        Automatically classifies NIfTI volumes, GIfTI/MZ3 surfaces, CIFTI
        scalar/time-series/label overlays, and tractography streamlines, and
        pairs CIFTI/GIfTI overlays onto explicit or companion surfaces.

        Parameters
        ------------
        paths: Sequence[Path | str]
            Primary file paths to load.
        overlays: Sequence[Path | str] | None
            Additional volumetric or surface overlay paths. Defaults to None.
        surfaces: Sequence[Path | str] | None
            Explicit cortical surface mesh paths. Defaults to None.
        slice_type: str
            Initial slice layout mode. Defaults to 'multiplanar'.
        crosshair_mni: tuple[float, float, float]
            Initial MNI crosshair coordinates. Defaults to (0.0, 0.0, 0.0).

        Returns
        --------
            NiiVueSceneSpec: NiiVueSceneSpec instance
                Constructed and pushed scene specification.
        """
        inspector: NeuroHeaderInspector = NeuroHeaderInspector()
        explorer: LocalFileExplorer = LocalFileExplorer(
            default_dir=self._workspace_dir
        )

        volumes: list[NiiVueLayerSpec] = []
        meshes: list[NiiVueLayerSpec] = []
        pending_cifti: list[Path] = []
        tracts: list[str] = []
        images: list[SceneImageSpec] = []
        all_names: list[str] = []

        for surf_item in surfaces or []:
            sp: Path = Path(surf_item).resolve()
            all_names.append(sp.name)
            meshes.append(
                NiiVueLayerSpec(
                    artifact_uri=str(sp),
                    name=sp.name,
                    colormap="gray",
                    opacity=1.0,
                )
            )

        for raw_item in paths:
            p: Path = Path(raw_item).resolve()
            kind: str = inspector.classify_asset(p.name)
            all_names.append(p.name)
            if kind == "surface":
                meshes.append(
                    NiiVueLayerSpec(
                        artifact_uri=str(p),
                        name=p.name,
                        colormap="gray",
                        opacity=1.0,
                    )
                )
            elif kind == "cifti":
                pending_cifti.append(p)
            elif kind == "tractography":
                tracts.append(str(p))
            elif kind == "image":
                images.append(SceneImageSpec(artifact_uri=str(p), name=p.name))
            else:
                is_extra: bool = len(volumes) > 0
                volumes.append(
                    NiiVueLayerSpec(
                        artifact_uri=str(p),
                        name=p.name,
                        colormap="warm" if is_extra else "gray",
                        opacity=0.65 if is_extra else 1.0,
                    )
                )

        for ov_item in overlays or []:
            ov_p: Path = Path(ov_item).resolve()
            ov_kind: str = inspector.classify_asset(ov_p.name)
            all_names.append(ov_p.name)
            if ov_kind == "cifti":
                pending_cifti.append(ov_p)
            elif ov_kind == "surface":
                meshes.append(
                    NiiVueLayerSpec(
                        artifact_uri=str(ov_p),
                        name=ov_p.name,
                        colormap="gray",
                        opacity=1.0,
                    )
                )
            elif ov_kind == "tractography":
                tracts.append(str(ov_p))
            elif ov_kind == "image":
                images.append(
                    SceneImageSpec(artifact_uri=str(ov_p), name=ov_p.name)
                )
            else:
                volumes.append(
                    NiiVueLayerSpec(
                        artifact_uri=str(ov_p),
                        name=ov_p.name,
                        colormap="warm",
                        opacity=0.65,
                    )
                )

        if pending_cifti:
            if not meshes:
                companions: list[Path] = explorer.find_companion_surfaces(
                    pending_cifti[0]
                )
                for comp in companions:
                    meshes.append(
                        NiiVueLayerSpec(
                            artifact_uri=str(comp),
                            name=comp.name,
                            colormap="gray",
                            opacity=1.0,
                        )
                    )
            overlay_specs: list[SurfaceOverlaySpec] = [
                SurfaceOverlaySpec(
                    artifact_uri=str(cp),
                    name=cp.name,
                    colormap="warm",
                    opacity=1.0,
                )
                for cp in pending_cifti
            ]
            if meshes:
                for idx, mesh_layer in enumerate(meshes):
                    meshes[idx] = mesh_layer.model_copy(
                        update={"layers": [*mesh_layer.layers, *overlay_specs]}
                    )
            else:
                for cp in pending_cifti:
                    meshes.append(
                        NiiVueLayerSpec(
                            artifact_uri=str(cp),
                            name=cp.name,
                            colormap="warm",
                            opacity=1.0,
                        )
                    )

        resolved_slice: Any = slice_type
        if not volumes and (meshes or tracts) and slice_type == "multiplanar":
            resolved_slice = "render3d"

        title_text: str = (
            f"nVIS: {' + '.join(all_names[:3])}" if all_names else "nVIS Studio"
        )
        scene: NiiVueSceneSpec = NiiVueSceneSpec(
            scene_id=f"scene_{uuid.uuid4().hex[:8]}",
            title=title_text,
            volumes=volumes,
            meshes=meshes,
            tractography_uris=tracts,
            images=images,
            crosshair_mni=crosshair_mni,
            slice_type=resolved_slice,
        )
        self.push_scene(scene)
        return scene


__all__: list[str] = [
    "NVisBridgeHandler",
    "NVisHTTPServer",
    "NVisServer",
    "find_available_port",
]
