"""Command-line interface for the nVIS neuroimaging visualization platform.

Provides interactive WebGL2 visualization for NIfTI, CIFTI, GIfTI, and
tractography files, registration comparison, offline 20-atlas FSL MNI lookup,
reverse brain region search, Neurosynth functional decoding, header inspection,
headless QA snapshots, remote byte-range serving, and MCP server execution.
"""

import contextlib
import json
import time
import uuid
import webbrowser
from pathlib import Path
from typing import Annotated, Any

import typer
from rich.console import Console
from rich.markdown import Markdown

from nvis.fsl_atlas import (
    FSLAtlasClient,
    FSLCoordinateResult,
    FSLRegionSearchResult,
)
from nvis.header_inspector import NeuroHeaderInspector
from nvis.headless_qa import HeadlessQAGenerator
from nvis.mcp_server import NVisMCPServer
from nvis.neurosynth import NeurosynthResult, query_neurosynth_coordinates
from nvis.range_server import ByteRangeHTTPServer
from nvis.schemas import NeuroHeaderInfo, NiiVueLayerSpec, NiiVueSceneSpec
from nvis.server import NVisServer


class NVisCLI:
    """Encapsulates Typer CLI commands and execution dispatch for nVIS.

    Parameters
    ------------
    None

    Returns
    --------
        NVisCLI: NVisCLI instance
            Constructed CLI application wrapper.
    """

    VERSION: str = "0.1.0"

    def __init__(self) -> None:
        """Initialize Typer application and register all subcommands.

        Parameters
        ------------
        None

        Returns
        --------
            None: NoneType object
                Binds CLI callbacks and subcommands.
        """
        self.console: Console = Console()
        self.cli_app: typer.Typer = typer.Typer(
            name="nvis",
            help=(
                "nVIS: Interactive WebGL2 NIfTI, CIFTI, and GIfTI "
                "Visualization & Atlas Lookup Platform"
            ),
            add_completion=False,
        )
        self.cli_app.callback(invoke_without_command=True)(self.main)
        self.cli_app.command(
            name="view",
            help="Launch interactive WebGL2 viewer with optional neuroimaging files.",
        )(self.view_cmd)
        self.cli_app.command(
            name="compare",
            help="Compare reference (fixed) and moving volumes as an overlay.",
        )(self.compare_cmd)
        self.cli_app.command(
            name="lookup",
            help=(
                "Decode MNI (x, y, z) coordinates via 20 offline "
                "FSL atlases + Neurosynth."
            ),
        )(self.lookup_cmd)
        self.cli_app.command(
            name="search",
            help="Reverse anatomical search across 20 FSL atlases for MNI coordinates.",
        )(self.search_cmd)
        self.cli_app.command(
            name="atlases",
            help="List all bundled offline human FSL atlases.",
        )(self.atlases_cmd)
        self.cli_app.command(
            name="inspect",
            help="Inspect NIfTI-1/2, CIFTI-2, or GIfTI header metadata.",
        )(self.inspect_cmd)
        self.cli_app.command(
            name="qa",
            help="Generate headless orthographic or registration overlay PNG snapshot.",
        )(self.qa_cmd)
        self.cli_app.command(
            name="range-server",
            help="Run lightweight byte-range HTTP server for remote SSH streaming.",
        )(self.range_server_cmd)
        self.cli_app.command(
            name="mcp",
            help="Run nVIS Model Context Protocol (MCP) stdio server.",
        )(self.mcp_cmd)

    def _serve_blocking(
        self,
        server: NVisServer,
        open_browser: bool,
    ) -> None:
        """Start nVIS server, optionally open browser, and block until Ctrl+C.

        Parameters
        ------------
        server: NVisServer
            Configured server instance.
        open_browser: bool
            Whether to launch the default web browser.

        Returns
        --------
            None: NoneType object
                Runs server until keyboard interrupt.
        """
        url: str = server.start()
        self.console.print(
            f"[bold cyan]nVIS[/bold cyan] running at [bold green]{url}[/bold green] "
            "(press Ctrl+C to stop)"
        )
        if open_browser:
            with contextlib.suppress(Exception):
                webbrowser.open(url)
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            server.stop()

    def main(
        self,
        ctx: typer.Context,
        version: Annotated[
            bool,
            typer.Option(
                "--version",
                "-v",
                help="Show nVIS version and exit.",
            ),
        ] = False,
        port: Annotated[
            int,
            typer.Option("--port", "-p", help="HTTP server port."),
        ] = 8421,
        host: Annotated[
            str,
            typer.Option("--host", help="Bind host address."),
        ] = "127.0.0.1",
        no_open: Annotated[
            bool,
            typer.Option("--no-open", help="Start server without opening browser."),
        ] = False,
    ) -> None:
        """Default callback launching nVIS WebGL2 visualizer when invoked bare.

        Parameters
        ------------
        ctx: typer.Context
            Typer execution context.
        version: bool
            Print version and exit. Defaults to False.
        port: int
            Preferred HTTP server port. Defaults to 8421.
        host: str
            Bind host address. Defaults to '127.0.0.1'.
        no_open: bool
            Suppress automatic browser launch. Defaults to False.

        Returns
        --------
            None: NoneType object
                Launches viewer or delegates to invoked subcommand.
        """
        if version:
            self.console.print(f"nvis version {self.VERSION}")
            return
        if ctx.invoked_subcommand is not None:
            return
        server: NVisServer = NVisServer(
            host=host, port=port, workspace_dir=Path.cwd()
        )
        self._serve_blocking(server, open_browser=not no_open)

    def view_cmd(
        self,
        files: Annotated[
            list[Path] | None,
            typer.Argument(
                help="NIfTI, CIFTI, GIfTI, or tractography file(s) to open."
            ),
        ] = None,
        overlay: Annotated[
            list[Path] | None,
            typer.Option(
                "--overlay",
                "-o",
                help="Additional volume or CIFTI/GIfTI overlay file(s).",
            ),
        ] = None,
        surface: Annotated[
            list[Path] | None,
            typer.Option(
                "--surface",
                "-s",
                help="Explicit cortical surface mesh (.surf.gii, .mz3) for CIFTI.",
            ),
        ] = None,
        slice_type: Annotated[
            str,
            typer.Option(
                "--view",
                help=(
                    "Initial view: multiplanar, axial, coronal, "
                    "sagittal, render3d, or mosaic."
                ),
            ),
        ] = "multiplanar",
        mni: Annotated[
            tuple[float, float, float] | None,
            typer.Option(
                "--mni",
                help="Initial MNI crosshair coordinates (X Y Z).",
            ),
        ] = None,
        port: Annotated[
            int,
            typer.Option("--port", "-p", help="HTTP server port."),
        ] = 8421,
        host: Annotated[
            str,
            typer.Option("--host", help="Bind host address."),
        ] = "127.0.0.1",
        no_open: Annotated[
            bool,
            typer.Option("--no-open", help="Do not automatically open browser."),
        ] = False,
    ) -> None:
        """Launch nVIS WebGL2 visualizer pre-loaded with specified files.

        Parameters
        ------------
        files: list[Path] | None
            Primary files to display.
        overlay: list[Path] | None
            Optional overlay files.
        surface: list[Path] | None
            Optional cortical surface meshes.
        slice_type: str
            Initial slice layout mode.
        mni: tuple[float, float, float] | None
            Initial MNI coordinates.
        port: int
            Server port.
        host: str
            Server bind host.
        no_open: bool
            Suppress opening browser.

        Returns
        --------
            None: NoneType object
                Starts viewer server and loads requested scene.
        """
        file_list: list[Path | str] = list(files or [])
        overlay_list: list[Path | str] = list(overlay or [])
        surface_list: list[Path | str] = list(surface or [])
        ws_dir: Path = (
            Path(file_list[0]).resolve().parent if file_list else Path.cwd()
        )
        server: NVisServer = NVisServer(
            host=host, port=port, workspace_dir=ws_dir
        )
        if file_list or overlay_list or surface_list:
            server.build_scene_from_paths(
                paths=file_list,
                overlays=overlay_list,
                surfaces=surface_list,
                slice_type=slice_type,
                crosshair_mni=mni if mni is not None else (0.0, 0.0, 0.0),
            )
        self._serve_blocking(server, open_browser=not no_open)

    def compare_cmd(
        self,
        fixed: Annotated[Path, typer.Argument(help="Reference (fixed) volume.")],
        moving: Annotated[
            Path, typer.Argument(help="Registered/moving overlay volume.")
        ],
        port: Annotated[int, typer.Option("--port", "-p")] = 8421,
        no_open: Annotated[bool, typer.Option("--no-open")] = False,
    ) -> None:
        """Launch nVIS comparing fixed reference and moving overlay volumes.

        Parameters
        ------------
        fixed: Path
            Reference volume path.
        moving: Path
            Moving volume path rendered as red 50% opacity overlay.
        port: int
            Server port. Defaults to 8421.
        no_open: bool
            Suppress opening browser. Defaults to False.

        Returns
        --------
            None: NoneType object
                Starts comparison visualization server.
        """
        fixed_p: Path = fixed.resolve()
        moving_p: Path = moving.resolve()
        server: NVisServer = NVisServer(
            host="127.0.0.1", port=port, workspace_dir=fixed_p.parent
        )
        scene: NiiVueSceneSpec = NiiVueSceneSpec(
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
        server.push_scene(scene)
        self._serve_blocking(server, open_browser=not no_open)

    def lookup_cmd(
        self,
        x: Annotated[float, typer.Argument(help="MNI X coordinate in mm.")],
        y: Annotated[float, typer.Argument(help="MNI Y coordinate in mm.")],
        z: Annotated[float, typer.Argument(help="MNI Z coordinate in mm.")],
        min_prob: Annotated[
            float,
            typer.Option("--min-prob", "-p", help="Min FSL probability (%)."),
        ] = 5.0,
        atlas: Annotated[
            list[str] | None,
            typer.Option("--atlas", "-a", help="Filter by FSL atlas key(s)."),
        ] = None,
        radius: Annotated[
            int,
            typer.Option("--radius", "-r", help="Neurosynth sphere radius (mm)."),
        ] = 6,
        top: Annotated[
            int,
            typer.Option("--top", "-n", help="Top Neurosynth terms count."),
        ] = 10,
        no_neurosynth: Annotated[
            bool,
            typer.Option(
                "--no-neurosynth", help="Skip Neurosynth and query offline FSL only."
            ),
        ] = False,
        as_json: Annotated[
            bool,
            typer.Option("--json", help="Emit structured JSON output."),
        ] = False,
    ) -> None:
        """Decode MNI152 coordinates across 20 offline FSL atlases + Neurosynth.

        Parameters
        ------------
        x: float
            MNI X coordinate in mm.
        y: float
            MNI Y coordinate in mm.
        z: float
            MNI Z coordinate in mm.
        min_prob: float
            Minimum probability threshold. Defaults to 5.0.
        atlas: list[str] | None
            Optional atlas filter list.
        radius: int
            Neurosynth sphere radius. Defaults to 6.
        top: int
            Top Neurosynth terms count. Defaults to 10.
        no_neurosynth: bool
            Skip Neurosynth query. Defaults to False.
        as_json: bool
            Print JSON output. Defaults to False.

        Returns
        --------
            None: NoneType object
                Prints formatted anatomical and functional lookup output.
        """
        client: FSLAtlasClient = FSLAtlasClient()
        fsl_res: FSLCoordinateResult = client.query_coordinate(
            x=x, y=y, z=z, atlas_filter=atlas, min_prob=min_prob
        )
        ns_res: NeurosynthResult | None = (
            None
            if no_neurosynth
            else query_neurosynth_coordinates(
                x=x, y=y, z=z, radius=radius, top_n=top
            )
        )

        if as_json:
            payload: dict[str, Any] = {
                "x": x,
                "y": y,
                "z": z,
                "fsl_anatomy": fsl_res.to_dict(),
            }
            if ns_res is not None:
                payload["neurosynth"] = ns_res.to_dict()
            self.console.print_json(json.dumps(payload))
            return

        md_parts: list[str] = [fsl_res.format_markdown()]
        if ns_res is not None:
            md_parts.append(ns_res.format_markdown())
        self.console.print(Markdown("\n\n".join(md_parts)))

    def search_cmd(
        self,
        query: Annotated[
            str, typer.Argument(help="Anatomical region or tract substring.")
        ],
        atlas: Annotated[
            list[str] | None,
            typer.Option("--atlas", "-a", help="Optional atlas key filter(s)."),
        ] = None,
        as_json: Annotated[
            bool, typer.Option("--json", help="Emit JSON output.")
        ] = False,
    ) -> None:
        """Reverse search FSL atlases by structure name to get MNI coordinates.

        Parameters
        ------------
        query: str
            Brain region or tract name substring.
        atlas: list[str] | None
            Optional atlas filter keys.
        as_json: bool
            Emit JSON output. Defaults to False.

        Returns
        --------
            None: NoneType object
                Prints matching regions and their MNI centers of gravity.
        """
        client: FSLAtlasClient = FSLAtlasClient()
        matches: list[FSLRegionSearchResult] = client.search_regions(
            query=query, atlas_filter=atlas
        )
        if as_json:
            self.console.print_json(
                json.dumps([m.to_dict() for m in matches])
            )
            return

        lines: list[str] = [
            f"### FSL Atlas Search: '{query}' ({len(matches)} matches)",
            "",
            "| Atlas | Region / Tract | MNI CoG (X, Y, Z) |",
            "| :--- | :--- | :---: |",
        ]
        for m in matches:
            cog: str = f"[{m.cog_mni[0]:.1f}, {m.cog_mni[1]:.1f}, {m.cog_mni[2]:.1f}]"
            lines.append(f"| **{m.atlas_name}** | {m.region_name} | `{cog}` |")
        if not matches:
            lines.append("| *(No matching regions found)* | -- | -- |")
        self.console.print(Markdown("\n".join(lines)))

    def atlases_cmd(
        self,
        as_json: Annotated[
            bool, typer.Option("--json", help="Emit JSON output.")
        ] = False,
    ) -> None:
        """List all bundled offline human FSL atlases.

        Parameters
        ------------
        as_json: bool
            Emit JSON output. Defaults to False.

        Returns
        --------
            None: NoneType object
                Prints catalog of bundled FSL atlases.
        """
        client: FSLAtlasClient = FSLAtlasClient()
        catalog: list[dict[str, Any]] = client.list_atlases()
        if as_json:
            self.console.print_json(json.dumps(catalog))
            return

        lines: list[str] = [
            f"### Bundled Offline FSL Atlases ({len(catalog)})",
            "",
            "| Key | Name | Type | Regions |",
            "| :--- | :--- | :---: | :---: |",
        ]
        for item in catalog:
            lines.append(
                f"| `{item['atlas_key']}` | {item['full_name']} | "
                f"{item['atlas_type']} | {item['num_labels']} |"
            )
        self.console.print(Markdown("\n".join(lines)))

    def inspect_cmd(
        self,
        file_path: Annotated[
            Path, typer.Argument(help="NIfTI, CIFTI, or GIfTI file to inspect.")
        ],
        as_json: Annotated[
            bool, typer.Option("--json", help="Emit JSON output.")
        ] = False,
    ) -> None:
        """Inspect and print header metadata for a neuroimaging file.

        Parameters
        ------------
        file_path: Path
            Target neuroimaging file path.
        as_json: bool
            Emit JSON output. Defaults to False.

        Returns
        --------
            None: NoneType object
                Prints header metadata.
        """
        resolved: Path = file_path.resolve()
        if not resolved.is_file():
            self.console.print(f"[red]Error:[/red] File not found: {resolved}")
            raise typer.Exit(code=1)
        inspector: NeuroHeaderInspector = NeuroHeaderInspector()
        info: NeuroHeaderInfo = inspector.inspect_file(resolved)
        if as_json:
            self.console.print_json(json.dumps(info.model_dump()))
            return

        lines: list[str] = [
            f"### Header Inspection: `{info.filename}`",
            "",
            "| Field | Value |",
            "| :--- | :--- |",
            f"| Format | `{info.file_format}` |",
            f"| Asset Kind | `{info.asset_kind}` |",
            f"| Shape | `{info.shape}` |",
            f"| Voxel Sizes (mm) | `{info.voxel_sizes_mm}` |",
            f"| Datatype | `{info.datatype}` |",
            f"| Orientation | `{info.orientation or '--'}` |",
            f"| TR (s) | `{info.tr_seconds or '--'}` |",
            f"| Hemisphere | `{info.hemisphere or '--'}` |",
        ]
        if info.cifti_subtype:
            lines.append(f"| CIFTI Subtype | `{info.cifti_subtype}` |")
        if info.brain_structures:
            lines.append(
                f"| Brain Structures | `{', '.join(info.brain_structures[:8])}` |"
            )
        if info.map_names:
            lines.append(
                f"| Map Names | `{', '.join(info.map_names[:8])}` |"
            )
        self.console.print(Markdown("\n".join(lines)))

    def qa_cmd(
        self,
        volume: Annotated[Path, typer.Argument(help="Target NIfTI volume.")],
        moving: Annotated[
            Path | None,
            typer.Option(
                "--moving",
                "-m",
                help="Optional moving volume for registration contour overlay.",
            ),
        ] = None,
        output_dir: Annotated[
            Path | None,
            typer.Option("--out-dir", "-o", help="Output directory for PNG."),
        ] = None,
    ) -> None:
        """Generate headless PNG orthographic or registration overlay QA image.

        Parameters
        ------------
        volume: Path
            Input NIfTI volume (or fixed reference when --moving is supplied).
        moving: Path | None
            Optional moving volume for contour overlay.
        output_dir: Path | None
            Output directory for PNG file. Defaults to current directory.

        Returns
        --------
            None: NoneType object
                Writes PNG and prints JSON summary.
        """
        gen: HeadlessQAGenerator = HeadlessQAGenerator(output_dir=output_dir)
        if moving is not None:
            report: dict[str, Any] = gen.generate_registration_overlay(
                fixed_path=volume, moving_path=moving
            )
        else:
            report = gen.generate_orthographic_snapshot(nifti_path=volume)
        self.console.print_json(json.dumps(report))

    def range_server_cmd(
        self,
        port: Annotated[int, typer.Option("--port", "-p")] = 8422,
        root: Annotated[
            list[Path] | None,
            typer.Option("--root", "-r", help="Allowed root directory(ies)."),
        ] = None,
    ) -> None:
        """Run lightweight byte-range HTTP server daemon for remote streaming.

        Parameters
        ------------
        port: int
            Listening TCP port on 127.0.0.1. Defaults to 8422.
        root: list[Path] | None
            Optional allowed root directories.

        Returns
        --------
            None: NoneType object
                Runs range server until interrupted.
        """
        self.console.print(
            f"[bold cyan]nVIS Range Server[/bold cyan] listening on "
            f"http://127.0.0.1:{port}"
        )
        srv: ByteRangeHTTPServer = ByteRangeHTTPServer(
            host="127.0.0.1", port=port, allowed_roots=root
        )
        with contextlib.suppress(KeyboardInterrupt):
            srv.run_forever()

    def mcp_cmd(self) -> None:
        """Run the nVIS stdio Model Context Protocol (MCP) server.

        Parameters
        ------------
        None

        Returns
        --------
            None: NoneType object
                Executes JSON-RPC stdio server loop.
        """
        mcp_srv: NVisMCPServer = NVisMCPServer()
        mcp_srv.run()

    def run(self) -> None:
        """Invoke the Typer CLI application.

        Parameters
        ------------
        None

        Returns
        --------
            None: NoneType object
                Dispatches CLI arguments.
        """
        self.cli_app()


def app() -> None:
    """Entrypoint callable registered as the 'nvis' console script.

    Parameters
    ------------
    None

    Returns
    --------
        None: NoneType object
            Executes nVIS CLI.
    """
    runner: NVisCLI = NVisCLI()
    runner.run()


__all__: list[str] = ["NVisCLI", "app"]
