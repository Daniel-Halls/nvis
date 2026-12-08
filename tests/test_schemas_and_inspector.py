"""Unit tests for nVIS declarative schemas and pure-Python header inspector."""

import struct
from pathlib import Path

import pytest

from nvis.header_inspector import NeuroHeaderInspector
from nvis.schemas import (
    NeuroHeaderInfo,
    NiiVueLayerSpec,
    NiiVueSceneSpec,
    SurfaceOverlaySpec,
)


def create_synthetic_nifti1_bytes(
    dim_x: int = 16,
    dim_y: int = 16,
    dim_z: int = 16,
    dim_t: int = 1,
) -> bytes:
    """Create a valid minimal NIfTI-1 binary file payload for testing.

    Parameters
    ------------
    dim_x: int
        Volume X dimension. Defaults to 16.
    dim_y: int
        Volume Y dimension. Defaults to 16.
    dim_z: int
        Volume Z dimension. Defaults to 16.
    dim_t: int
        Optional 4th dimension length. Defaults to 1.

    Returns
    --------
        bytes: bytes object
            Complete NIfTI-1 binary payload with header and int16 voxels.
    """
    hdr: bytearray = bytearray(352)
    struct.pack_into("<i", hdr, 0, 348)
    ndim: int = 4 if dim_t > 1 else 3
    struct.pack_into("<8h", hdr, 40, ndim, dim_x, dim_y, dim_z, dim_t, 1, 1, 1)
    struct.pack_into("<h", hdr, 70, 4)  # int16
    struct.pack_into("<8f", hdr, 76, 1.0, 2.0, 2.0, 2.0, 0.8, 0.0, 0.0, 0.0)
    struct.pack_into("<f", hdr, 108, 352.0)
    struct.pack_into("<h", hdr, 254, 1)  # sform_code
    struct.pack_into("<4f", hdr, 280, 2.0, 0.0, 0.0, -90.0)
    struct.pack_into("<4f", hdr, 296, 0.0, 2.0, 0.0, -126.0)
    struct.pack_into("<4f", hdr, 312, 0.0, 0.0, 2.0, -72.0)
    hdr[344:348] = b"n+1\x00"

    total_voxels: int = dim_x * dim_y * dim_z * dim_t
    voxels: bytes = struct.pack(
        f"<{total_voxels}h",
        *[(i % 100) for i in range(total_voxels)],
    )
    return bytes(hdr) + voxels


def create_synthetic_cifti2_bytes() -> bytes:
    """Create a minimal synthetic CIFTI-2 binary header with XML extension.

    Parameters
    ------------
    None

    Returns
    --------
        bytes: bytes object
            Valid NIfTI-2 header followed by a CIFTI-2 XML block.
    """
    hdr: bytearray = bytearray(544)
    struct.pack_into("<i", hdr, 0, 540)
    hdr[4:12] = b"n+2\x00\r\n\x1a\n"
    struct.pack_into("<h", hdr, 12, 16)  # float32
    struct.pack_into("<8q", hdr, 16, 6, 1, 1, 1, 1, 2, 64984, 1)
    xml_block: bytes = (
        b'<CIFTI Version="2">'
        b'<Matrix>'
        b'<MatrixIndicesMap AppliesToMatrixDimension="0" '
        b'IndicesMapToDataType="CIFTI_INDEX_TYPE_SCALARS" SeriesStep="0.72">'
        b'<NamedMap><MapName>MyelinMap</MapName></NamedMap>'
        b'<NamedMap><MapName>SulcDepth</MapName></NamedMap>'
        b'</MatrixIndicesMap>'
        b'<MatrixIndicesMap AppliesToMatrixDimension="1" '
        b'IndicesMapToDataType="CIFTI_INDEX_TYPE_BRAIN_MODELS">'
        b'<BrainModel BrainStructure="CIFTI_STRUCTURE_CORTEX_LEFT"/>'
        b'<BrainModel BrainStructure="CIFTI_STRUCTURE_CORTEX_RIGHT"/>'
        b'</MatrixIndicesMap>'
        b'</Matrix>'
        b'</CIFTI>'
    )
    return bytes(hdr) + xml_block


def test_scene_and_layer_schema_validation() -> None:
    """Verify NiiVueSceneSpec accepts volumes, meshes, and CIFTI overlays.

    Parameters
    ------------
    None

    Returns
    --------
        None: NoneType object
            Asserts schema validation and calibration bounds checks.
    """
    overlay: SurfaceOverlaySpec = SurfaceOverlaySpec(
        artifact_uri="/data/sub-01.dscalar.nii",
        colormap="warm",
        opacity=0.8,
        cal_min=1.0,
        cal_max=5.0,
    )
    mesh: NiiVueLayerSpec = NiiVueLayerSpec(
        artifact_uri="/data/sub-01.L.midthickness.surf.gii",
        layers=[overlay],
    )
    scene: NiiVueSceneSpec = NiiVueSceneSpec(
        scene_id="scene_cifti",
        title="CIFTI Test",
        meshes=[mesh],
        slice_type="render3d",
    )
    assert len(scene.meshes) == 1
    assert scene.meshes[0].layers[0].artifact_uri == "/data/sub-01.dscalar.nii"

    with pytest.raises(ValueError, match="cal_min"):
        NiiVueLayerSpec(artifact_uri="/a.nii.gz", cal_min=10.0, cal_max=2.0)


def test_header_inspector_nifti_cifti_and_gifti(tmp_path: Path) -> None:
    """Verify pure-Python inspection of NIfTI-1, CIFTI-2, and GIfTI headers.

    Parameters
    ------------
    tmp_path: Path
        Pytest temporary directory fixture.

    Returns
    --------
        None: NoneType object
            Asserts extracted dimensions, orientation, structures, and vertices.
    """
    inspector: NeuroHeaderInspector = NeuroHeaderInspector()

    nii_file: Path = tmp_path / "sub-01_task-rest_bold.nii"
    nii_file.write_bytes(create_synthetic_nifti1_bytes(10, 12, 14, 5))
    nii_info: NeuroHeaderInfo = inspector.inspect_file(nii_file)
    assert nii_info.file_format == "NIfTI-1"
    assert nii_info.asset_kind == "volume"
    assert nii_info.shape == [10, 12, 14, 5]
    assert nii_info.voxel_sizes_mm == [2.0, 2.0, 2.0]
    assert nii_info.orientation == "RAS"
    assert nii_info.tr_seconds == 0.8

    cifti_file: Path = tmp_path / "sub-01_myelin.dscalar.nii"
    cifti_file.write_bytes(create_synthetic_cifti2_bytes())
    cifti_info: NeuroHeaderInfo = inspector.inspect_file(cifti_file)
    assert cifti_info.file_format == "CIFTI-2"
    assert cifti_info.asset_kind == "cifti"
    assert cifti_info.cifti_subtype == "dscalar"
    assert cifti_info.hemisphere == "both"
    assert "CIFTI_STRUCTURE_CORTEX_LEFT" in cifti_info.brain_structures
    assert cifti_info.map_names == ["MyelinMap", "SulcDepth"]

    gii_file: Path = tmp_path / "sub-01_hemi-L_midthickness.surf.gii"
    gii_file.write_text(
        '<?xml version="1.0"?><GIFTI>'
        '<MetaData><MD><Name><![CDATA[AnatomicalStructurePrimary]]></Name>'
        '<Value><![CDATA[CortexLeft]]></Value></MD></MetaData>'
        '<DataArray Intent="NIFTI_INTENT_POINTSET" DataType="NIFTI_TYPE_FLOAT32" '
        'Dim0="32492" Dim1="3"/>'
        '<DataArray Intent="NIFTI_INTENT_TRIANGLE" DataType="NIFTI_TYPE_INT32" '
        'Dim0="64980" Dim1="3"/>'
        "</GIFTI>",
        encoding="utf-8",
    )
    gii_info: NeuroHeaderInfo = inspector.inspect_file(gii_file)
    assert gii_info.file_format == "GIfTI"
    assert gii_info.asset_kind == "surface"
    assert gii_info.hemisphere == "L"
    assert gii_info.vertex_count == 32492
    assert gii_info.triangle_count == 64980
