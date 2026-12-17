"""Tests for regions and centres written by the FSL atlas database builder."""

import array
import gzip
import importlib.util
import struct
import sys
from pathlib import Path
from types import ModuleType

import pytest

from nvis.fsl_atlas import FSLAtlasClient

SCRIPT: Path = (
    Path(__file__).resolve().parent.parent / "scripts" / "build_fsl_atlas_db.py"
)
GRIDS: dict[int, tuple[int, int, int]] = {1: (182, 218, 182), 2: (91, 109, 91)}

# A 4 mm cube (in MNI mm) around the left amygdala, and a distant one.
AMYGDALA: tuple[int, int, int] = (-24, -2, -20)
PRECUNEUS: tuple[int, int, int] = (4, -60, 40)


def _load_builder() -> ModuleType:
    """Import the build script, which lives outside the nvis package."""
    spec = importlib.util.spec_from_file_location("build_fsl_atlas_db", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _to_voxel(mni: tuple[int, int, int], mm: int) -> tuple[int, int, int]:
    """Convert MNI millimetres to voxel indices on an MNI152 grid."""
    return ((90 - mni[0]) // mm, (mni[1] + 126) // mm, (mni[2] + 72) // mm)


def _write_image(
    path: Path,
    mm: int,
    volumes: list[dict[tuple[int, int, int], int]],
) -> None:
    """Write a uint8 MNI152 image with a 4 mm cube of a value at each centre."""
    nx, ny, nz = GRIDS[mm]
    hdr = bytearray(352)
    struct.pack_into("<i", hdr, 0, 348)
    ndim = 4 if len(volumes) > 1 else 3
    struct.pack_into("<8h", hdr, 40, ndim, nx, ny, nz, len(volumes), 1, 1, 1)
    struct.pack_into("<2h", hdr, 70, 2, 8)
    struct.pack_into("<f", hdr, 108, 352.0)
    struct.pack_into("<2h", hdr, 252, 4, 4)
    struct.pack_into("<12f", hdr, 280, -mm, 0, 0, 90, 0, mm, 0, -126, 0, 0, mm, -72)
    payload = bytearray()
    reach = 2 // mm
    for cubes in volumes:
        data = array.array("B", bytes(nx * ny * nz))
        for centre, value in cubes.items():
            i, j, k = _to_voxel(centre, mm)
            for dk in range(-reach, reach + 1):
                for dj in range(-reach, reach + 1):
                    for di in range(-reach, reach + 1):
                        data[i + di + nx * (j + dj + ny * (k + dk))] = value
        payload += data.tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wb", compresslevel=1) as f:
        f.write(bytes(hdr) + bytes(payload))


def _write_xml(
    root: Path,
    name: str,
    atlas_type: str,
    resolutions: tuple[int, ...],
    labels: list[tuple[int, str, tuple[int, int, int]]],
    summary: bool = False,
) -> None:
    """Write an atlas XML listing its images in the given order."""
    images = "".join(
        f"<images><imagefile>/{name}/{name}-{mm}mm</imagefile>"
        + (
            f"<summaryimagefile>/{name}/{name}-summary-{mm}mm</summaryimagefile>"
            if summary
            else ""
        )
        + "</images>"
        for mm in resolutions
    )
    rows = "".join(
        f'<label index="{i}" x="{v[0]}" y="{v[1]}" z="{v[2]}">{text}</label>'
        for i, text, v in labels
    )
    (root / f"{name}.xml").write_text(
        f"<atlas><header><name>{name}</name><type>{atlas_type}</type>"
        f"{images}</header><data>{rows}</data></atlas>"
    )


def _centres(root: Path, db_path: Path) -> dict[str, tuple[float, float, float]]:
    """Build the database and return every searchable region's centre."""
    _load_builder().FSLAtlasDatabaseBuilder(root, db_path).build()
    client = FSLAtlasClient(db_path=db_path)
    return {r.region_name: r.cog_mni for r in client.search_regions("region")}


@pytest.mark.parametrize("atlas_type", ["Label", "Probabilistic"])
@pytest.mark.parametrize("resolutions", [(1, 2), (2, 1)])
def test_centres_use_first_listed_image(
    tmp_path: Path, atlas_type: str, resolutions: tuple[int, ...]
) -> None:
    """XML voxels are read on the first listed image's grid, 1 mm or 2 mm."""
    is_label = atlas_type == "Label"
    first = 1 if is_label else 0
    for mm in resolutions:
        _write_image(
            tmp_path / "Demo" / f"Demo-{mm}mm.nii.gz",
            mm,
            [{AMYGDALA: 1, PRECUNEUS: 2}]
            if is_label
            else [{AMYGDALA: 80}, {PRECUNEUS: 60}],
        )
    _write_xml(
        tmp_path,
        "Demo",
        atlas_type,
        resolutions,
        [
            (first, "region amygdala", _to_voxel(AMYGDALA, resolutions[0])),
            (first + 1, "region precuneus", _to_voxel(PRECUNEUS, resolutions[0])),
        ],
    )

    db_path = tmp_path / "out.db"
    assert _centres(tmp_path, db_path) == {
        "region amygdala": AMYGDALA,
        "region precuneus": PRECUNEUS,
    }
    hits = FSLAtlasClient(db_path=db_path).query_coordinate(*AMYGDALA).hits
    assert [h.region_name for h in hits] == ["region amygdala"]


def test_placeholder_and_misplaced_centres(tmp_path: Path) -> None:
    """Bad XML coordinates are measured; labels with no voxels are left out."""
    _write_image(tmp_path / "Demo" / "Demo-2mm.nii.gz", 2, [{AMYGDALA: 1}])
    _write_image(
        tmp_path / "Demo" / "Demo-1mm.nii.gz", 1, [{AMYGDALA: 1, PRECUNEUS: 2}]
    )
    _write_xml(
        tmp_path,
        "Demo",
        "Label",
        (2, 1),
        [
            (0, "region background", (0, 0, 0)),
            (1, "region misplaced", (10, 10, 10)),
            (2, "region only in 1 mm image", (0, 0, 0)),
            (3, "region without voxels", (0, 0, 0)),
        ],
    )

    assert _centres(tmp_path, tmp_path / "out.db") == {
        "region misplaced": AMYGDALA,
        "region only in 1 mm image": PRECUNEUS,
    }


def test_shared_image_with_extra_volumes_uses_summary(tmp_path: Path) -> None:
    """An atlas with fewer labels than volumes is read from its summary image.

    Striatum-Connectivity-3sub lists the 7-target probability image, so reading
    its volumes as labels gives wrong names and unnamed regions.
    """
    merged = (12, 20, 0)
    for mm in (1, 2):
        _write_image(
            tmp_path / "Demo" / f"Demo-{mm}mm.nii.gz",
            mm,
            [{AMYGDALA: 80}, {PRECUNEUS: 60}, {AMYGDALA: 10}, {merged: 70}],
        )
        _write_image(
            tmp_path / "Demo" / f"Demo-summary-{mm}mm.nii.gz",
            mm,
            [{AMYGDALA: 1, PRECUNEUS: 2, merged: 3}],
        )
    _write_xml(
        tmp_path,
        "Demo",
        "Probabilistic",
        (1, 2),
        [
            (0, "region limbic", _to_voxel(AMYGDALA, 1)),
            (1, "region executive", _to_voxel(PRECUNEUS, 1)),
            (2, "region sensorimotor", _to_voxel(merged, 1)),
        ],
        summary=True,
    )

    db_path = tmp_path / "out.db"
    assert _centres(tmp_path, db_path) == {
        "region limbic": AMYGDALA,
        "region executive": PRECUNEUS,
        "region sensorimotor": merged,
    }
    client = FSLAtlasClient(db_path=db_path)
    for index, (name, centre) in enumerate(
        [
            ("region limbic", AMYGDALA),
            ("region executive", PRECUNEUS),
            ("region sensorimotor", merged),
        ]
    ):
        hits = client.query_coordinate(*centre).hits
        assert [(h.label_index, h.region_name, h.atlas_type) for h in hits] == [
            (index, name, "Label")
        ]


def test_anatomical_name_leads_striatal_connectivity_class(tmp_path: Path) -> None:
    """At a tie the headline is the anatomical region, not the 3-region class."""
    for name in ("Striatum-Connectivity-3sub", "Striatum-Structural"):
        _write_image(tmp_path / name / f"{name}-2mm.nii.gz", 2, [{AMYGDALA: 1}])
        _write_xml(
            tmp_path, name, "Label", (2,), [(1, name, _to_voxel(AMYGDALA, 2))]
        )
    db_path = tmp_path / "out.db"
    _load_builder().FSLAtlasDatabaseBuilder(tmp_path, db_path).build()
    hits = FSLAtlasClient(db_path=db_path).query_coordinate(*AMYGDALA).hits
    assert [h.region_name for h in hits] == [
        "Striatum-Structural",
        "Striatum-Connectivity-3sub",
    ]


def test_extra_volumes_without_summary_is_an_error(tmp_path: Path) -> None:
    """Volumes that cannot be matched to labels are never given wrong names."""
    _write_image(
        tmp_path / "Demo" / "Demo-2mm.nii.gz", 2, [{AMYGDALA: 80}, {PRECUNEUS: 60}]
    )
    _write_xml(
        tmp_path,
        "Demo",
        "Probabilistic",
        (2,),
        [(0, "region", _to_voxel(AMYGDALA, 2))],
    )
    with pytest.raises(ValueError, match="no summary image"):
        _centres(tmp_path, tmp_path / "out.db")


def test_missing_image_keeps_existing_database(tmp_path: Path) -> None:
    """A failed build must not remove the database it was going to replace."""
    _write_xml(tmp_path, "Demo", "Label", (1,), [(1, "region", (1, 1, 1))])
    db_path = tmp_path / "out.db"
    db_path.write_bytes(b"existing")

    with pytest.raises(FileNotFoundError):
        _centres(tmp_path, db_path)
    assert db_path.read_bytes() == b"existing"
