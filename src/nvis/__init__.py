"""nVIS: Interactive WebGL2 NIfTI, CIFTI, and GIfTI visualization platform.

Provides a standalone local/remote neuroimaging visualization workstation,
offline 20-atlas FSL MNI152 coordinate & region lookup, Neurosynth functional
decoding, pure-Python header inspection, headless QA snapshots, and an MCP
server for modern AI harnesses.
"""

from nvis.file_explorer import LocalFileExplorer
from nvis.fsl_atlas import (
    FSLAtlasClient,
    FSLAtlasHit,
    FSLCoordinateResult,
    FSLRegionSearchResult,
    query_fsl_coordinates,
    search_fsl_regions,
)
from nvis.header_inspector import NeuroHeaderInspector
from nvis.headless_qa import HeadlessQAGenerator, PurePNGWriter
from nvis.launcher import NVisDesktopLauncher
from nvis.mcp_server import NVisMCPServer
from nvis.neurosynth import (
    NeurosynthAssociation,
    NeurosynthClient,
    NeurosynthResult,
    query_neurosynth_coordinates,
)
from nvis.range_server import ByteRangeHTTPHandler, ByteRangeHTTPServer
from nvis.schemas import (
    NeuroHeaderInfo,
    NiiVueLayerSpec,
    NiiVueSceneSpec,
    SceneImageSpec,
    SurfaceOverlaySpec,
)
from nvis.server import (
    NVisBridgeHandler,
    NVisHTTPServer,
    NVisServer,
    find_available_port,
)
from nvis.sidecar import NVisSidecarRunner
from nvis.ssh_pool import SSHControlMasterPool
from nvis.themes import ThemeRegistry

__version__: str = "0.1.0"

__all__: list[str] = [
    "ByteRangeHTTPHandler",
    "ByteRangeHTTPServer",
    "FSLAtlasClient",
    "FSLAtlasHit",
    "FSLCoordinateResult",
    "FSLRegionSearchResult",
    "HeadlessQAGenerator",
    "LocalFileExplorer",
    "NVisBridgeHandler",
    "NVisDesktopLauncher",
    "NVisHTTPServer",
    "NVisMCPServer",
    "NVisServer",
    "NVisSidecarRunner",
    "NeuroHeaderInfo",
    "NeuroHeaderInspector",
    "NeurosynthAssociation",
    "NeurosynthClient",
    "NeurosynthResult",
    "NiiVueLayerSpec",
    "NiiVueSceneSpec",
    "PurePNGWriter",
    "SSHControlMasterPool",
    "SceneImageSpec",
    "SurfaceOverlaySpec",
    "ThemeRegistry",
    "__version__",
    "find_available_port",
    "query_fsl_coordinates",
    "query_neurosynth_coordinates",
    "search_fsl_regions",
]
