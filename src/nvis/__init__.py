"""nVIS: desktop app for viewing NIfTI, CIFTI, GIfTI, tractography, and PNG files.

Everything happens in the app window: local and SSH file browsing, volume
comparison, offline 20-atlas FSL MNI152 coordinate & region lookup, Neurosynth
decoding, header inspection, and a local MCP endpoint for AI assistants.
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
from nvis.launcher import NVisDesktopLauncher
from nvis.mcp_server import NVisMCPServer
from nvis.neurosynth import (
    NeurosynthAssociation,
    NeurosynthClient,
    NeurosynthResult,
    query_neurosynth_coordinates,
)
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
    "FSLAtlasClient",
    "FSLAtlasHit",
    "FSLCoordinateResult",
    "FSLRegionSearchResult",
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
