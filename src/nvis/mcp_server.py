"""Model Context Protocol (MCP) tools served by the running nVIS app.

Exposes offline 20-atlas FSL MNI152 coordinate decoding, reverse brain region
search, Neurosynth functional lookup, file header inspection, and control of the
open viewer. The app's HTTP server answers MCP messages at ``/mcp``.
"""

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from nvis.fsl_atlas import FSLAtlasClient, FSLCoordinateResult
from nvis.header_inspector import NeuroHeaderInspector
from nvis.neurosynth import query_neurosynth_coordinates

if TYPE_CHECKING:
    from nvis.server import NVisServer


class NVisMCPServer:
    """MCP JSON-RPC 2.0 request handler for nVIS lookup and viewer tools.

    Parameters
    ------------
    viewer: NVisServer
        Running app server whose scene and selection the tools act on.
    db_path: Path | None
        Optional explicit path to fsl_atlases.db. Defaults to auto-discovery.

    Returns
    --------
        NVisMCPServer: NVisMCPServer instance
            Constructed MCP server instance.
    """

    PROTOCOL_VERSIONS: tuple[str, ...] = (
        "2025-06-18",
        "2025-03-26",
        "2024-11-05",
    )
    SERVER_NAME: str = "nvis"
    SERVER_VERSION: str = "0.1.0"

    def __init__(
        self, viewer: "NVisServer", db_path: Path | None = None
    ) -> None:
        """Initialize MCP server with atlas client and header inspector.

        Parameters
        ------------
        viewer: NVisServer
            Running app server the viewer tools act on.
        db_path: Path | None
            Optional override path to fsl_atlases.db. Defaults to None.

        Returns
        --------
            None: NoneType object
                Initializes internal clients.
        """
        self._viewer: NVisServer = viewer
        self._atlas_client: FSLAtlasClient = FSLAtlasClient(db_path=db_path)
        self._inspector: NeuroHeaderInspector = NeuroHeaderInspector()

    def get_tool_definitions(self) -> list[dict[str, Any]]:
        """Declare JSON schemas for all tools exposed by the nVIS MCP server.

        Parameters
        ------------
        None

        Returns
        --------
            list[dict[str, Any]]: list object
                MCP tools/list tool definitions.
        """
        tools: list[dict[str, Any]] = [
            {
                "name": "query_mni_coordinate",
                "description": (
                    "Resolve 3D MNI152 coordinates (x, y, z in mm) to brain "
                    "regions and probabilities across 20 offline FSL atlases "
                    "(Harvard-Oxford, Juelich, Cerebellum, Talairach, "
                    "JHU/XTRACT tracts) plus optional Neurosynth functional "
                    "associations."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "x": {
                            "type": "number",
                            "description": "MNI X in mm (left: -, right: +)",
                        },
                        "y": {
                            "type": "number",
                            "description": "MNI Y in mm (post: -, ant: +)",
                        },
                        "z": {
                            "type": "number",
                            "description": "MNI Z in mm (inf: -, sup: +)",
                        },
                        "atlases": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional atlas key filter list",
                        },
                        "min_probability": {
                            "type": "number",
                            "default": 5.0,
                            "description": "Minimum probability (1-100)",
                        },
                        "include_neurosynth": {
                            "type": "boolean",
                            "default": True,
                            "description": "Include Neurosynth functional terms",
                        },
                    },
                    "required": ["x", "y", "z"],
                },
            },
            {
                "name": "search_fsl_brain_region",
                "description": (
                    "Reverse anatomical lookup across 20 offline FSL atlases "
                    "by structure or tract name to get exact MNI152 centers "
                    "of gravity."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Structure or tract name substring",
                        },
                        "atlas": {
                            "type": "string",
                            "description": "Optional parent atlas key filter",
                        },
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "list_fsl_atlases",
                "description": (
                    "List all 20 bundled human FSL atlases with full names, "
                    "types, and label counts."
                ),
                "inputSchema": {"type": "object", "properties": {}},
            },
            {
                "name": "inspect_neuroimaging_header",
                "description": (
                    "Inspect a local NIfTI-1, NIfTI-2, CIFTI-2, or GIfTI file "
                    "header to return dimensions, voxel spacing, datatype, "
                    "orientation, TR, brain structures, and map names."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "path": {
                            "type": "string",
                            "description": "Local filesystem path to file",
                        }
                    },
                    "required": ["path"],
                },
            },
            {
                "name": "push_viewer_scene",
                "description": (
                    "Push NIfTI, CIFTI, GIfTI, tractography, or PNG files to "
                    "the open nVIS window."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "files": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Primary file paths to display",
                        },
                        "overlays": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional overlay paths",
                        },
                        "surfaces": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "Optional cortical surface paths",
                        },
                        "slice_type": {
                            "type": "string",
                            "default": "multiplanar",
                            "description": (
                                "multiplanar, axial, coronal, sagittal, "
                                "render3d, or mosaic"
                            ),
                        },
                        "crosshair_mni": {
                            "type": "array",
                            "items": {"type": "number"},
                            "description": "Optional [x, y, z] MNI crosshair",
                        },
                    },
                    "required": ["files"],
                },
            },
            {
                "name": "get_viewer_selection",
                "description": (
                    "Read the most recently clicked 3D MNI coordinate "
                    "selection from the open nVIS window."
                ),
                "inputSchema": {"type": "object", "properties": {}},
            },
        ]
        return tools

    def call_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
        """Execute a declared MCP tool with the provided arguments.

        Parameters
        ------------
        tool_name: str
            Name of the tool to invoke.
        arguments: dict[str, Any]
            Tool arguments dictionary.

        Returns
        --------
            Any: object
                JSON-serializable tool output.
        """
        if tool_name == "query_mni_coordinate":
            return self._tool_query_mni(arguments)
        if tool_name == "search_fsl_brain_region":
            return self._tool_search_region(arguments)
        if tool_name == "list_fsl_atlases":
            return self._atlas_client.list_atlases()
        if tool_name == "inspect_neuroimaging_header":
            target_path: Path = Path(str(arguments["path"])).resolve()
            if not target_path.is_file():
                raise FileNotFoundError(f"File not found: {target_path}")
            return self._inspector.inspect_file(target_path).model_dump()
        if tool_name == "push_viewer_scene":
            return self._tool_push_scene(arguments)
        if tool_name == "get_viewer_selection":
            return self._viewer.latest_selection or {}
        raise ValueError(f"Unknown nVIS MCP tool: '{tool_name}'")

    def _tool_query_mni(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Execute query_mni_coordinate tool.

        Parameters
        ------------
        arguments: dict[str, Any]
            Coordinates and optional atlas/Neurosynth parameters.

        Returns
        --------
            dict[str, Any]: dictionary object
                Combined FSL anatomy and optional Neurosynth results.
        """
        x: float = float(arguments["x"])
        y: float = float(arguments["y"])
        z: float = float(arguments["z"])
        atlas_filter: list[str] | None = arguments.get("atlases")
        min_prob: float = float(arguments.get("min_probability", 5.0))
        include_ns: bool = bool(arguments.get("include_neurosynth", True))

        fsl_res: FSLCoordinateResult = self._atlas_client.query_coordinate(
            x=x, y=y, z=z, atlas_filter=atlas_filter, min_prob=min_prob
        )
        payload: dict[str, Any] = {
            "x": x,
            "y": y,
            "z": z,
            "fsl_anatomy": fsl_res.to_dict(),
            "summary": fsl_res.to_summary_text(),
        }
        if include_ns:
            ns_res = query_neurosynth_coordinates(x=x, y=y, z=z)
            payload["neurosynth"] = ns_res.to_dict()
        return payload

    def _tool_search_region(
        self, arguments: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """Execute search_fsl_brain_region tool.

        Parameters
        ------------
        arguments: dict[str, Any]
            Query string and optional atlas key.

        Returns
        --------
            list[dict[str, Any]]: list object
                Matching regions with MNI centers of gravity.
        """
        query_str: str = str(arguments["query"])
        atlas_arg: str | None = arguments.get("atlas")
        atlas_filter: list[str] | None = [atlas_arg] if atlas_arg else None
        matches = self._atlas_client.search_regions(
            query=query_str, atlas_filter=atlas_filter
        )
        return [m.to_dict() for m in matches]

    def _tool_push_scene(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Show files in the open nVIS window.

        Parameters
        ------------
        arguments: dict[str, Any]
            Files, overlays, surfaces, slice_type, and crosshair.

        Returns
        --------
            dict[str, Any]: dictionary object
                Pushed scene confirmation and scene payload.
        """
        files: list[str] = [str(f) for f in arguments.get("files", [])]
        overlays: list[str] = [str(f) for f in arguments.get("overlays", [])]
        surfaces: list[str] = [str(f) for f in arguments.get("surfaces", [])]
        for item in (*files, *overlays, *surfaces):
            if not Path(item).is_file():
                raise FileNotFoundError(f"File not found: {item}")
        raw_mni = arguments.get("crosshair_mni", [0.0, 0.0, 0.0])
        scene = self._viewer.build_scene_from_paths(
            paths=files,
            overlays=overlays,
            surfaces=surfaces,
            slice_type=str(arguments.get("slice_type", "multiplanar")),
            crosshair_mni=(
                float(raw_mni[0]),
                float(raw_mni[1]),
                float(raw_mni[2]),
            ),
        )
        return {"status": "ok", "scene": scene.model_dump()}

    def handle_request(
        self, request_dict: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Process an incoming MCP JSON-RPC 2.0 request.

        Parameters
        ------------
        request_dict: dict[str, Any]
            Parsed JSON-RPC request dictionary.

        Returns
        --------
            dict[str, Any] | None: dictionary or None
                JSON-RPC response dictionary or None for notifications.
        """
        req_id: Any = request_dict.get("id")
        method: str = str(request_dict.get("method", ""))
        params: dict[str, Any] = request_dict.get("params", {})

        if "id" not in request_dict:
            return None

        if method == "initialize":
            requested: str = str(params.get("protocolVersion", ""))
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": (
                        requested
                        if requested in self.PROTOCOL_VERSIONS
                        else self.PROTOCOL_VERSIONS[0]
                    ),
                    "capabilities": {"tools": {}},
                    "serverInfo": {
                        "name": self.SERVER_NAME,
                        "version": self.SERVER_VERSION,
                    },
                },
            }

        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}

        if method == "tools/list":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {"tools": self.get_tool_definitions()},
            }

        if method == "tools/call":
            tool_name: str = str(params.get("name", ""))
            tool_args: dict[str, Any] = params.get("arguments", {})
            try:
                raw_out: Any = self.call_tool(tool_name, tool_args)
                text_content: str = (
                    json.dumps(raw_out, indent=2)
                    if isinstance(raw_out, (dict, list))
                    else str(raw_out)
                )
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": text_content}]
                    },
                }
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Error: {exc}"}],
                        "isError": True,
                    },
                }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {
                "code": -32601,
                "message": f"Method '{method}' not found",
            },
        }


__all__: list[str] = ["NVisMCPServer"]
