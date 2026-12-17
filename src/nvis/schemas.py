"""Declarative visualization schemas and metadata models for nVIS.

Defines canonical Pydantic v2 models for NiiVue scenes, volumetric layers,
surface meshes, CIFTI/GIfTI scalar overlays, tractography streams, and
parsed neuroimaging file headers.
"""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SurfaceOverlaySpec(BaseModel):
    """Specification of a CIFTI or GIfTI scalar/label overlay on a surface mesh.

    Parameters
    ------------
    artifact_uri: str
        File path or URL to the CIFTI (.dscalar.nii, .dtseries.nii,
        .dlabel.nii) or GIfTI (.func.gii, .shape.gii, .label.gii) overlay.
    name: str | None
        Optional display label for the overlay. Defaults to None.
    colormap: str
        Colormap name for positive values. Defaults to "warm".
    colormap_negative: str | None
        Optional colormap name for negative values. Defaults to None.
    opacity: float
        Overlay opacity between 0.0 and 1.0. Defaults to 1.0.
    cal_min: float | None
        Minimum display intensity threshold. Defaults to None.
    cal_max: float | None
        Maximum display intensity threshold. Defaults to None.
    frame_4d: int
        Active frame index for multi-map or time-series overlays. Defaults to 0.
    visible: bool
        Whether the overlay is visible. Defaults to True.

    Returns
    --------
        SurfaceOverlaySpec: SurfaceOverlaySpec instance
            Validated surface overlay model.
    """

    model_config = ConfigDict(extra="forbid")

    artifact_uri: str = Field(
        ...,
        description="File path or URL for the CIFTI or GIfTI overlay",
    )
    name: str | None = Field(
        default=None,
        description="Optional display label for the overlay",
    )
    colormap: str = Field(
        default="warm",
        description="Colormap name for overlay values",
    )
    colormap_negative: str | None = Field(
        default=None,
        description="Optional colormap name for negative overlay values",
    )
    opacity: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Overlay opacity between 0.0 and 1.0",
    )
    cal_min: float | None = Field(
        default=None,
        description="Minimum calibration display threshold",
    )
    cal_max: float | None = Field(
        default=None,
        description="Maximum calibration display threshold",
    )
    frame_4d: int = Field(
        default=0,
        ge=0,
        description="Active 4D frame or map index",
    )
    visible: bool = Field(
        default=True,
        description="Whether overlay layer is visible",
    )

    @model_validator(mode="after")
    def validate_calibration_range(self) -> "SurfaceOverlaySpec":
        """Validate calibration minimum does not exceed calibration maximum.

        Parameters
        ------------
        None

        Returns
        --------
            SurfaceOverlaySpec: SurfaceOverlaySpec instance
                Validated overlay specification.
        """
        if (
            self.cal_min is not None
            and self.cal_max is not None
            and self.cal_min > self.cal_max
        ):
            raise ValueError(
                f"cal_min ({self.cal_min}) cannot exceed "
                f"cal_max ({self.cal_max})"
            )
        return self


class NiiVueLayerSpec(BaseModel):
    """Specification of a volume or surface mesh layer in nVIS.

    Parameters
    ------------
    artifact_uri: str
        Local path, staged path, or HTTP URL pointing to the volume or mesh.
    name: str | None
        Optional display filename override. Defaults to None.
    colormap: str
        Colormap name (e.g. gray, warm, cool, viridis, jet). Defaults to "gray".
    colormap_negative: str | None
        Optional negative colormap for bidirectional stat maps. Defaults to None.
    opacity: float
        Layer opacity between 0.0 and 1.0. Defaults to 1.0.
    cal_min: float | None
        Minimum intensity calibration display threshold. Defaults to None.
    cal_max: float | None
        Maximum intensity calibration display threshold. Defaults to None.
    frame_4d: int
        Active 4D frame index for time-series volumes. Defaults to 0.
    visible: bool
        Whether this layer is currently visible. Defaults to True.
    shader: str | None
        Optional surface shader name (e.g. Phong, Matcap, Outline, Rim).
        Defaults to None.
    layers: list[SurfaceOverlaySpec]
        Optional list of CIFTI/GIfTI overlays attached to a surface mesh.
        Defaults to empty list.

    Returns
    --------
        NiiVueLayerSpec: NiiVueLayerSpec instance
            Constructed layer specification model.
    """

    model_config = ConfigDict(extra="forbid")

    artifact_uri: str = Field(
        ...,
        description="Local path or URL for the volume or surface",
    )
    name: str | None = Field(
        default=None,
        description="Optional display name override",
    )
    colormap: str = Field(
        default="gray",
        description="Colormap name, e.g. gray, warm, cool, viridis",
    )
    colormap_negative: str | None = Field(
        default=None,
        description="Optional negative colormap name for stat overlays",
    )
    opacity: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="Layer opacity between 0.0 and 1.0",
    )
    cal_min: float | None = Field(
        default=None,
        description="Minimum calibration display threshold",
    )
    cal_max: float | None = Field(
        default=None,
        description="Maximum calibration display threshold",
    )
    frame_4d: int = Field(
        default=0,
        ge=0,
        description="Active 4D volume frame index",
    )
    visible: bool = Field(
        default=True,
        description="Whether layer is visible",
    )
    shader: str | None = Field(
        default=None,
        description="Optional mesh shader name",
    )
    layers: list[SurfaceOverlaySpec] = Field(
        default_factory=list,
        description="Optional CIFTI/GIfTI overlays attached to this mesh",
    )

    @model_validator(mode="after")
    def validate_calibration_range(self) -> "NiiVueLayerSpec":
        """Validate calibration min is less than or equal to calibration max.

        Parameters
        ------------
        None

        Returns
        --------
            NiiVueLayerSpec: NiiVueLayerSpec instance
                Validated layer specification instance.
        """
        if (
            self.cal_min is not None
            and self.cal_max is not None
            and self.cal_min > self.cal_max
        ):
            raise ValueError(
                f"cal_min ({self.cal_min}) cannot exceed "
                f"cal_max ({self.cal_max})"
            )
        return self


class SceneImageSpec(BaseModel):
    """Specification of a 2D image (PNG) shown alongside a scene.

    Parameters
    ------------
    artifact_uri: str
        Local path, staged path, or HTTP URL pointing to the image.
    name: str | None
        Optional display filename override. Defaults to None.

    Returns
    --------
        SceneImageSpec: SceneImageSpec instance
            Constructed image specification model.
    """

    model_config = ConfigDict(extra="forbid")

    artifact_uri: str = Field(..., description="Local path or URL for the image")
    name: str | None = Field(
        default=None,
        description="Optional display name override",
    )


class NiiVueSceneSpec(BaseModel):
    """Declarative scene manifest rendered by the nVIS WebGL2 visualizer.

    Parameters
    ------------
    scene_id: str
        Unique scene identifier.
    title: str
        Human-readable scene title.
    volumes: list[NiiVueLayerSpec]
        Ordered list of volumetric layers to load. Defaults to empty list.
    meshes: list[NiiVueLayerSpec]
        Surface mesh layers (with optional CIFTI/GIfTI overlays).
        Defaults to empty list.
    tractography_uris: list[str]
        List of streamline tractography URIs. Defaults to empty list.
    images: list[SceneImageSpec]
        2D images (PNG) shown in the image viewer. Defaults to empty list.
    crosshair_mni: tuple[float, float, float]
        Initial crosshair coordinates in MNI space (x, y, z).
        Defaults to (0.0, 0.0, 0.0).
    slice_type: Literal["multiplanar", "axial", "coronal", "sagittal",
                        "render3d", "mosaic"]
        Viewer display layout mode. Defaults to "multiplanar".
    radiological: bool
        Whether to use radiological left-right convention. Defaults to False.
    colorbar: bool
        Whether to display intensity colorbars. Defaults to True.
    interpolation: Literal["linear", "nearest"]
        Slice resampling interpolation mode. Defaults to "linear".

    Returns
    --------
        NiiVueSceneSpec: NiiVueSceneSpec instance
            Constructed declarative scene specification.
    """

    model_config = ConfigDict(extra="forbid")

    scene_id: str = Field(
        ...,
        description="Unique scene identifier",
    )
    title: str = Field(
        ...,
        description="Human-readable scene title",
    )
    volumes: list[NiiVueLayerSpec] = Field(
        default_factory=list,
        description="Ordered list of volume layers",
    )
    meshes: list[NiiVueLayerSpec] = Field(
        default_factory=list,
        description="Surface mesh layers and attached CIFTI/GIfTI overlays",
    )
    tractography_uris: list[str] = Field(
        default_factory=list,
        description="Tractography streamline URIs",
    )
    images: list[SceneImageSpec] = Field(
        default_factory=list,
        description="2D images (PNG) shown in the image viewer",
    )
    crosshair_mni: tuple[float, float, float] = Field(
        default=(0.0, 0.0, 0.0),
        description="Initial crosshair MNI coordinates (x, y, z)",
    )
    slice_type: Literal[
        "multiplanar",
        "axial",
        "coronal",
        "sagittal",
        "render3d",
        "mosaic",
    ] = Field(
        default="multiplanar",
        description="Viewer display layout mode",
    )
    radiological: bool = Field(
        default=False,
        description="Radiological display convention toggle",
    )
    colorbar: bool = Field(
        default=True,
        description="Colorbar visibility toggle",
    )
    interpolation: Literal["linear", "nearest"] = Field(
        default="linear",
        description="Slice interpolation mode (linear or nearest)",
    )


class NeuroHeaderInfo(BaseModel):
    """Structured header metadata for NIfTI, CIFTI, GIfTI, and mesh files.

    Parameters
    ------------
    path: str
        Resolved filesystem path of the inspected file.
    filename: str
        File basename.
    file_format: str
        Detected format (NIfTI-1, NIfTI-2, CIFTI-2, GIfTI, Mesh, Tractography).
    asset_kind: Literal["volume", "surface", "cifti", "tractography", "image", "other"]
        High-level visualization classification.
    size_bytes: int
        File size in bytes.
    shape: list[int]
        Array or matrix dimensions when available. Defaults to empty list.
    voxel_sizes_mm: list[float]
        Voxel dimensions in millimeters when available. Defaults to empty list.
    datatype: str
        Numeric datatype string (e.g. float32, int16). Defaults to "unknown".
    orientation: str | None
        3-letter orientation code (e.g. RAS, LAS) when derivable.
    tr_seconds: float | None
        Repetition time in seconds for 4D fMRI/CIFTI series.
    cifti_subtype: str | None
        CIFTI subtype (dscalar, dtseries, dlabel, pscalar, ptseries, dconn).
    brain_structures: list[str]
        Brain structures encoded in CIFTI XML or GIfTI metadata.
    map_names: list[str]
        Named scalar maps or parcel labels when present in CIFTI/GIfTI XML.
    hemisphere: str | None
        Detected hemisphere ('L', 'R', 'both', or None).
    vertex_count: int | None
        Surface vertex count for GIfTI meshes/overlays.
    triangle_count: int | None
        Surface triangle count for GIfTI meshes.

    Returns
    --------
        NeuroHeaderInfo: NeuroHeaderInfo instance
            Parsed neuroimaging header metadata model.
    """

    model_config = ConfigDict(extra="forbid")

    path: str = Field(..., description="Resolved file path")
    filename: str = Field(..., description="Filename")
    file_format: str = Field(..., description="Detected neuroimaging format")
    asset_kind: Literal[
        "volume", "surface", "cifti", "tractography", "image", "other"
    ] = Field(..., description="Asset visualization category")
    size_bytes: int = Field(..., ge=0, description="File size in bytes")
    shape: list[int] = Field(
        default_factory=list, description="Volume or matrix dimensions"
    )
    voxel_sizes_mm: list[float] = Field(
        default_factory=list, description="Voxel zooms in mm"
    )
    datatype: str = Field(default="unknown", description="Numeric datatype")
    orientation: str | None = Field(
        default=None, description="3-letter orientation code"
    )
    tr_seconds: float | None = Field(
        default=None, description="Repetition time in seconds"
    )
    cifti_subtype: str | None = Field(
        default=None, description="CIFTI-2 file subtype"
    )
    brain_structures: list[str] = Field(
        default_factory=list, description="Encoded brain structures"
    )
    map_names: list[str] = Field(
        default_factory=list, description="Named scalar maps in CIFTI/GIfTI"
    )
    hemisphere: str | None = Field(
        default=None, description="Detected hemisphere (L, R, or both)"
    )
    vertex_count: int | None = Field(
        default=None, description="Vertex count for surface meshes"
    )
    triangle_count: int | None = Field(
        default=None, description="Triangle count for surface meshes"
    )


__all__: list[str] = [
    "NeuroHeaderInfo",
    "NiiVueLayerSpec",
    "NiiVueSceneSpec",
    "SceneImageSpec",
    "SurfaceOverlaySpec",
]
