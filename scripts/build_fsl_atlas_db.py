"""Build utility to extract FSL atlases into a standalone nVIS SQLite database.

Parses XML definitions and NIfTI volumes from an FSL data/atlases directory and
compiles a compact, zero-dependency sparse database (fsl_atlases.db) for nVIS.
"""

import argparse
import array
import gzip
import os
import sqlite3
import struct
import sys
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

Voxel = tuple[int, int, int]


@dataclass(frozen=True)
class NiftiImage:
    """Geometry and storage details of an uncompressed-on-read NIfTI image.

    Parameters
    ------------
    path: Path
        Path to the .nii.gz file.
    shape: tuple[int, int, int]
        Spatial grid size.
    num_vols: int
        Number of 3D volumes.
    typecode: str
        Matching ``array`` module typecode.
    data_offset: int
        Byte offset of the first voxel.
    affine: tuple[tuple[float, ...], ...]
        First three rows of the voxel-to-MNI sform matrix.
    """

    TYPECODES = {2: "B", 4: "h", 8: "i", 16: "f"}

    path: Path
    shape: Voxel
    num_vols: int
    typecode: str
    data_offset: int
    affine: tuple[tuple[float, ...], ...]

    @classmethod
    def open(cls, path: Path) -> "NiftiImage":
        """Read the header of a little-endian NIfTI-1 image.

        Parameters
        ------------
        path: Path
            Path to the .nii.gz file.

        Returns
        --------
            NiftiImage: NiftiImage instance
                Parsed image description.
        """
        with gzip.open(path, "rb") as f:
            hdr: bytes = f.read(348)
        dims = struct.unpack_from("<8h", hdr, 40)
        datatype: int = struct.unpack_from("<h", hdr, 70)[0]
        sform_code: int = struct.unpack_from("<h", hdr, 254)[0]
        if sform_code <= 0 or datatype not in cls.TYPECODES:
            raise ValueError(f"Unsupported NIfTI sform or datatype: {path}")
        srow = struct.unpack_from("<12f", hdr, 280)
        return cls(
            path=path,
            shape=(dims[1], dims[2], dims[3]),
            num_vols=dims[4] if dims[0] >= 4 else 1,
            typecode=cls.TYPECODES[datatype],
            data_offset=int(struct.unpack_from("<f", hdr, 108)[0]),
            affine=(srow[0:4], srow[4:8], srow[8:12]),
        )

    def iter_volumes(self) -> Iterator["array.array[Any]"]:
        """Yield each 3D volume in turn, so 4D images are never held whole.

        Parameters
        ------------
        None

        Returns
        --------
            Iterator[array.array[Any]]: iterator object
                Flat voxel arrays in NIfTI (x fastest) order.
        """
        size: int = self.shape[0] * self.shape[1] * self.shape[2]
        with gzip.open(self.path, "rb") as f:
            f.seek(self.data_offset)
            for _ in range(self.num_vols):
                volume = array.array(self.typecode)
                volume.frombytes(f.read(size * volume.itemsize))
                yield volume

    def flat_index(self, voxel: Voxel) -> int | None:
        """Return the flat array index of a voxel, or None if off the grid.

        Parameters
        ------------
        voxel: tuple[int, int, int]
            Voxel indices.

        Returns
        --------
            int | None: integer or None
                Flat index in NIfTI order.
        """
        if not all(0 <= v < n for v, n in zip(voxel, self.shape, strict=True)):
            return None
        nx, ny, _ = self.shape
        return voxel[0] + nx * (voxel[1] + ny * voxel[2])

    def voxel_at(self, flat: int) -> Voxel:
        """Return the voxel indices of a flat array index.

        Parameters
        ------------
        flat: int
            Flat index in NIfTI order.

        Returns
        --------
            tuple[int, int, int]: tuple of 3 integers
                Voxel indices.
        """
        nx, ny, _ = self.shape
        return (flat % nx, flat // nx % ny, flat // (nx * ny))

    def voxel_to_mni(self, voxel: Voxel) -> tuple[float, float, float]:
        """Convert voxel indices to MNI millimetres using the image's affine.

        Parameters
        ------------
        voxel: tuple[int, int, int]
            Voxel indices.

        Returns
        --------
            tuple[float, float, float]: tuple of 3 floats
                MNI (x, y, z) coordinates in millimetres.
        """
        x, y, z = (
            round(r[0] * voxel[0] + r[1] * voxel[1] + r[2] * voxel[2] + r[3], 1)
            for r in self.affine
        )
        return (x, y, z)


class FSLAtlasDatabaseBuilder:
    """Builder extracting FSL atlas volumes into a sparse SQLite database.

    Parameters
    ------------
    fsl_atlases_dir: Path
        Path to FSL data/atlases directory.
    output_db_path: Path
        Destination path for generated SQLite database.

    Returns
    --------
        FSLAtlasDatabaseBuilder: FSLAtlasDatabaseBuilder instance
            Constructed builder instance.
    """

    MNI_DIM1: int = 91
    MNI_DIM2: int = 109
    MNI_DIM3: int = 91

    MIN_PROBABILITY: int = 5

    EXCLUDED_ATLAS_PREFIXES: tuple[str, ...] = (
        "XTRACT_MAC",
        "XTRACT_NEO",
    )

    def __init__(self, fsl_atlases_dir: Path, output_db_path: Path) -> None:
        """Initialize builder paths and voxel hit storage.

        Parameters
        ------------
        fsl_atlases_dir: Path
            Directory containing FSL atlas XML files and NIfTI volumes.
        output_db_path: Path
            Output SQLite database file path.

        Returns
        --------
            None: NoneType object
                Initializes builder state.
        """
        self._fsl_dir: Path = fsl_atlases_dir.resolve()
        self._output_db_path: Path = output_db_path.resolve()
        self._voxel_hits: dict[int, list[tuple[int, int, int]]] = {}

    def _voxel_coords_to_id(self, i: int, j: int, k: int) -> int:
        """Convert 2mm grid coordinates (i, j, k) to a linear integer ID.

        Parameters
        ------------
        i: int
            Grid X index (0..90).
        j: int
            Grid Y index (0..108).
        k: int
            Grid Z index (0..90).

        Returns
        --------
            int: integer object
                Linear 1D voxel identifier.
        """
        voxel_id: int = (
            i + self.MNI_DIM1 * j + (self.MNI_DIM1 * self.MNI_DIM2) * k
        )
        return voxel_id

    def _central_voxel(
        self, image: NiftiImage, members: list[tuple[int, float]]
    ) -> Voxel:
        """Find the voxel inside a region that best represents its centre.

        The centre of gravity of a curved or hollow region can fall outside it,
        so the nearest voxel from the upper half of the region's values is used.

        Parameters
        ------------
        image: NiftiImage
            Image containing the region.
        members: list[tuple[int, float]]
            Flat index and value of every voxel in the region.

        Returns
        --------
            tuple[int, int, int]: tuple of 3 integers
                Voxel indices of the representative centre.
        """
        voxels: list[tuple[Voxel, float]] = [
            (image.voxel_at(flat), value) for flat, value in members
        ]
        total: float = sum(value for _, value in voxels)
        centre: list[float] = [
            sum(voxel[axis] * value for voxel, value in voxels) / total
            for axis in range(3)
        ]
        median: float = sorted(value for _, value in voxels)[len(voxels) // 2]
        return min(
            (voxel for voxel, value in voxels if value >= median),
            key=lambda v: sum((v[axis] - centre[axis]) ** 2 for axis in range(3)),
        )

    def _locate_labels(
        self,
        atlas_type: str,
        image_rels: list[str],
        labels: list[tuple[int, str, Voxel]],
    ) -> dict[int, tuple[float, float, float]]:
        """Determine an MNI centre for every label that has any voxels.

        FSL label coordinates are voxel indices into the first image listed in
        the atlas XML, whatever its resolution. A few of them are placeholders
        (0, 0, 0) or lie outside their own region, so each one is checked
        against that image and, where it fails, replaced by a centre measured
        from the first listed image in which the region has any voxels.

        Parameters
        ------------
        atlas_type: str
            'Label' or 'Probabilistic'.
        image_rels: list[str]
            Image paths in XML order.
        labels: list[tuple[int, str, tuple[int, int, int]]]
            Label index, name and XML voxel coordinate.

        Returns
        --------
            dict[int, tuple[float, float, float]]: dictionary object
                MNI centre by label index. Background and empty labels are absent.
        """
        is_label: bool = atlas_type == "Label"
        pending: dict[int, Voxel] = {
            idx: voxel for idx, _, voxel in labels if not (is_label and idx == 0)
        }
        centres: dict[int, tuple[float, float, float]] = {}

        for position, image_rel in enumerate(image_rels):
            if not pending:
                break
            image = NiftiImage.open(self._image_path(image_rel))
            for vol_idx, volume in enumerate(image.iter_volumes()):
                candidates: list[int] = [
                    idx for idx in pending if is_label or idx == vol_idx
                ]
                if position == 0:
                    for idx in candidates:
                        voxel = pending[idx]
                        flat = image.flat_index(voxel) if any(voxel) else None
                        if flat is not None and (
                            volume[flat] == idx
                            if is_label
                            else volume[flat] >= self.MIN_PROBABILITY
                        ):
                            centres[idx] = image.voxel_to_mni(voxel)
                            del pending[idx]

                members: dict[int, list[tuple[int, float]]] = {
                    idx: [] for idx in candidates if idx in pending
                }
                if not members:
                    continue
                if is_label:
                    for flat, value in enumerate(volume):
                        if value in members:
                            members[int(value)].append((flat, 1.0))
                else:
                    members[vol_idx] = [
                        (flat, value)
                        for flat, value in enumerate(volume)
                        if value >= self.MIN_PROBABILITY
                    ]
                for idx, region in members.items():
                    if region:
                        centres[idx] = image.voxel_to_mni(
                            self._central_voxel(image, region)
                        )
                        del pending[idx]
        return centres

    def _image_path(self, image_rel: str) -> Path:
        """Resolve an atlas XML image reference to a file path.

        Parameters
        ------------
        image_rel: str
            Extensionless image path from the atlas XML.

        Returns
        --------
            Path: Path object
                Path to the .nii.gz file.
        """
        return self._fsl_dir / (image_rel.lstrip("/") + ".nii.gz")

    def _parse_xml_metadata(self, xml_path: Path) -> dict[str, Any]:
        """Extract atlas metadata, image paths, and labels from FSL XML.

        Parameters
        ------------
        xml_path: Path
            Path to atlas XML file.

        Returns
        --------
            dict[str, Any]: dictionary object
                Extracted atlas metadata dictionary.
        """
        tree: ET.ElementTree = ET.parse(xml_path)
        root: ET.Element = tree.getroot()
        header: ET.Element | None = root.find("header")

        raw_name: str = (
            header.findtext("name")
            if header is not None and header.findtext("name")
            else xml_path.stem
        )
        short_name: str = (
            header.findtext("shortname")
            if header is not None and header.findtext("shortname")
            else xml_path.stem
        )
        atlas_type: str = (
            header.findtext("type")
            if header is not None and header.findtext("type")
            else "Probabilistic"
        )

        image_rels: list[str] = (
            [
                rel.strip()
                for img in header.findall("images")
                if (rel := img.findtext("imagefile"))
            ]
            if header is not None
            else []
        )
        xml_labels: list[tuple[int, str, Voxel]] = []
        data_elem: ET.Element | None = root.find("data")
        if data_elem is not None:
            for lbl in data_elem.findall("label"):
                try:
                    idx_val: int = int(lbl.get("index", "-1"))
                except ValueError:
                    continue
                label_text: str = (lbl.text or "").strip()
                voxel: Voxel = (
                    int(float(lbl.get("x", "0"))),
                    int(float(lbl.get("y", "0"))),
                    int(float(lbl.get("z", "0"))),
                )
                xml_labels.append((idx_val, label_text, voxel))

        # Volume n of a probabilistic image is label n. Striatum-Connectivity-3sub
        # breaks this: it lists the 7-target image but has 3 labels. FSL builds
        # it by giving each voxel its most likely of five targets, then merging
        # rostral-motor, caudal-motor and parietal into "sensorimotor", so only
        # the discrete summary image holds its regions.
        # https://fsl.fmrib.ox.ac.uk/fsl/docs/other/striatumconn.html
        # Tziortzi et al. (2014), https://doi.org/10.1093/cercor/bhs397
        value_offset: int = 0
        if (
            atlas_type != "Label"
            and image_rels
            and NiftiImage.open(self._image_path(image_rels[0])).num_vols
            > len(xml_labels)
        ):
            image_rels = [
                rel.strip()
                for img in root.findall("header/images")
                if (rel := img.findtext("summaryimagefile"))
            ]
            if not image_rels:
                raise ValueError(
                    f"More volumes than labels and no summary image: {xml_path}"
                )
            atlas_type = "Label"
            # Summary images store label index + 1 (see fsl.data.atlases in fslpy).
            value_offset = 1

        chosen_img_rel: str = next(
            (rel for rel in image_rels if "2mm" in rel),
            image_rels[0] if image_rels else "",
        )
        centres = self._locate_labels(
            atlas_type,
            image_rels,
            [(idx + value_offset, text, voxel) for idx, text, voxel in xml_labels],
        )
        labels_data: list[tuple[int, str, float, float, float]] = [
            (idx, text, *centres[idx + value_offset])
            for idx, text, _ in xml_labels
            if idx + value_offset in centres
        ]

        return {
            "key": xml_path.stem,
            "short_name": short_name,
            "name": raw_name,
            "atlas_type": atlas_type,
            "image_rel": chosen_img_rel,
            "value_offset": value_offset,
            "labels": labels_data,
        }

    def _record_hit(
        self, voxel_id: int, atlas_id: int, prob: int, label_idx: int
    ) -> None:
        """Append a single voxel hit to the in-memory sparse accumulator.

        Parameters
        ------------
        voxel_id: int
            Linear voxel identifier.
        atlas_id: int
            Parent atlas ID.
        prob: int
            Probability value (1..100).
        label_idx: int
            Region index.

        Returns
        --------
            None: NoneType object
                Records hit tuple in accumulator.
        """
        if voxel_id not in self._voxel_hits:
            self._voxel_hits[voxel_id] = []
        self._voxel_hits[voxel_id].append((atlas_id, prob, label_idx))

    def _ingest_2mm_probabilistic(
        self, atlas_id: int, raw_bytes: bytes, num_vols: int
    ) -> int:
        """Ingest standard 2mm probabilistic atlas (uint8 or float32).

        Parameters
        ------------
        atlas_id: int
            Atlas identifier.
        raw_bytes: bytes
            Raw uncompressed NIfTI voxel bytes.
        num_vols: int
            Number of 3D probability volumes.

        Returns
        --------
            int: integer object
                Total recorded voxel hits.
        """
        vol_size: int = self.MNI_DIM1 * self.MNI_DIM2 * self.MNI_DIM3
        is_float: bool = len(raw_bytes) >= vol_size * num_vols * 4
        recorded: int = 0

        for t in range(num_vols):
            v_slice = (
                raw_bytes[t * vol_size * 4 : (t + 1) * vol_size * 4]
                if is_float
                else raw_bytes[t * vol_size : (t + 1) * vol_size]
            )
            for k in range(self.MNI_DIM3):
                for j in range(self.MNI_DIM2):
                    for i in range(self.MNI_DIM1):
                        v_idx: int = (
                            i
                            + self.MNI_DIM1 * j
                            + (self.MNI_DIM1 * self.MNI_DIM2) * k
                        )
                        if is_float:
                            val_f = struct.unpack_from("<f", v_slice, v_idx * 4)[
                                0
                            ]
                            prob: int = int(round(val_f))
                        else:
                            prob = v_slice[v_idx]
                        if prob >= 5:
                            clamped: int = min(100, max(1, prob))
                            self._record_hit(
                                self._voxel_coords_to_id(i, j, k),
                                atlas_id,
                                clamped,
                                t,
                            )
                            recorded += 1
        return recorded

    def _ingest_2mm_discrete_labels(
        self, atlas_id: int, raw_bytes: bytes, dt: int, value_offset: int
    ) -> int:
        """Ingest 2mm discrete label atlas (uint8, int16, or float32).

        Parameters
        ------------
        atlas_id: int
            Atlas identifier.
        raw_bytes: bytes
            Raw uncompressed NIfTI bytes.
        dt: int
            NIfTI datatype code.
        value_offset: int
            Amount by which voxel values exceed label indices.

        Returns
        --------
            int: integer object
                Total recorded voxel hits.
        """
        recorded: int = 0
        for k in range(self.MNI_DIM3):
            for j in range(self.MNI_DIM2):
                for i in range(self.MNI_DIM1):
                    v_idx: int = (
                        i
                        + self.MNI_DIM1 * j
                        + (self.MNI_DIM1 * self.MNI_DIM2) * k
                    )
                    label_idx: int = 0
                    if dt == 2:
                        label_idx = raw_bytes[v_idx]
                    elif dt == 4:
                        label_idx = struct.unpack_from(
                            "<h", raw_bytes, v_idx * 2
                        )[0]
                    elif dt == 16:
                        lbl_f = struct.unpack_from("<f", raw_bytes, v_idx * 4)[0]
                        label_idx = int(round(lbl_f))
                    if label_idx > 0:
                        self._record_hit(
                            self._voxel_coords_to_id(i, j, k),
                            atlas_id,
                            100,
                            label_idx - value_offset,
                        )
                        recorded += 1
        return recorded

    def _ingest_1mm_discrete_labels(
        self, atlas_id: int, raw_bytes: bytes, value_offset: int
    ) -> int:
        """Ingest 1mm discrete label atlas sampled at 2mm grid centers.

        Parameters
        ------------
        atlas_id: int
            Atlas identifier.
        raw_bytes: bytes
            Raw uncompressed NIfTI bytes.
        value_offset: int
            Amount by which voxel values exceed label indices.

        Returns
        --------
            int: integer object
                Total recorded voxel hits.
        """
        dim1_1mm: int = 182
        dim2_1mm: int = 218
        recorded: int = 0
        for k in range(self.MNI_DIM3):
            for j in range(self.MNI_DIM2):
                for i in range(self.MNI_DIM1):
                    v_idx_1mm: int = (
                        (2 * i)
                        + dim1_1mm * (2 * j)
                        + (dim1_1mm * dim2_1mm) * (2 * k)
                    )
                    lbl = struct.unpack_from("<i", raw_bytes, v_idx_1mm * 4)[0]
                    if lbl > 0:
                        self._record_hit(
                            self._voxel_coords_to_id(i, j, k),
                            atlas_id,
                            100,
                            lbl - value_offset,
                        )
                        recorded += 1
        return recorded

    def _ingest_1mm_probabilistic(
        self, atlas_id: int, raw_bytes: bytes, num_vols: int
    ) -> int:
        """Ingest 1mm probabilistic atlas sampled at 2mm grid centers.

        Parameters
        ------------
        atlas_id: int
            Atlas identifier.
        raw_bytes: bytes
            Raw uncompressed NIfTI bytes.
        num_vols: int
            Number of tract volumes.

        Returns
        --------
            int: integer object
                Total recorded voxel hits.
        """
        dim1_1mm: int = 182
        dim2_1mm: int = 218
        dim3_1mm: int = 182
        vol_size_1mm: int = dim1_1mm * dim2_1mm * dim3_1mm
        recorded: int = 0
        for t in range(num_vols):
            v_slice = raw_bytes[
                t * vol_size_1mm * 4 : (t + 1) * vol_size_1mm * 4
            ]
            for k in range(self.MNI_DIM3):
                for j in range(self.MNI_DIM2):
                    for i in range(self.MNI_DIM1):
                        v_idx_1mm: int = (
                            (2 * i)
                            + dim1_1mm * (2 * j)
                            + (dim1_1mm * dim2_1mm) * (2 * k)
                        )
                        val_f = struct.unpack_from(
                            "<f", v_slice, v_idx_1mm * 4
                        )[0]
                        prob: int = int(round(val_f))
                        if prob >= 5:
                            clamped: int = min(100, max(1, prob))
                            self._record_hit(
                                self._voxel_coords_to_id(i, j, k),
                                atlas_id,
                                clamped,
                                t,
                            )
                            recorded += 1
        return recorded

    def _ingest_05mm_probabilistic(
        self, atlas_id: int, raw_bytes: bytes, num_vols: int
    ) -> int:
        """Ingest 0.5mm probabilistic atlas by 2mm block maximum search.

        Parameters
        ------------
        atlas_id: int
            Atlas identifier.
        raw_bytes: bytes
            Raw uncompressed NIfTI bytes.
        num_vols: int
            Number of subthalamic volumes.

        Returns
        --------
            int: integer object
                Total recorded voxel hits.
        """
        dim1_05: int = 364
        dim2_05: int = 436
        dim3_05: int = 364
        vol_bytes: int = dim1_05 * dim2_05 * dim3_05 * 4
        recorded: int = 0
        for t in range(num_vols):
            v_slice = raw_bytes[t * vol_bytes : (t + 1) * vol_bytes]
            for k in range(self.MNI_DIM3):
                for j in range(self.MNI_DIM2):
                    for i in range(self.MNI_DIM1):
                        max_v: float = 0.0
                        for dk in (1, 2):
                            for dj in (1, 2):
                                for di in (1, 2):
                                    idx_05: int = (
                                        (i * 4 + di)
                                        + dim1_05 * (j * 4 + dj)
                                        + (dim1_05 * dim2_05) * (k * 4 + dk)
                                    )
                                    val_f = struct.unpack_from(
                                        "<f", v_slice, idx_05 * 4
                                    )[0]
                                    if val_f > max_v:
                                        max_v = val_f
                        prob: int = int(round(max_v))
                        if prob >= 5:
                            clamped: int = min(100, max(1, prob))
                            self._record_hit(
                                self._voxel_coords_to_id(i, j, k),
                                atlas_id,
                                clamped,
                                t,
                            )
                            recorded += 1
        return recorded

    def build(self) -> int:
        """Execute extraction of human FSL atlases into SQLite database.

        Parameters
        ------------
        None

        Returns
        --------
            int: integer object
                Total count of unique populated voxels.
        """
        xml_files: list[Path] = sorted(self._fsl_dir.glob("*.xml"))
        human_xmls: list[Path] = [
            x
            for x in xml_files
            if not any(
                x.name.startswith(p) for p in self.EXCLUDED_ATLAS_PREFIXES
            )
        ]

        # Read every atlas before replacing the output, so that a missing or
        # unreadable image cannot destroy an existing database.
        sys.stdout.write(f"Locating labels in {len(human_xmls)} human FSL atlases...\n")
        atlas_metas: list[dict[str, Any]] = [
            self._parse_xml_metadata(x) for x in human_xmls
        ]

        self._output_db_path.parent.mkdir(parents=True, exist_ok=True)
        if self._output_db_path.exists():
            self._output_db_path.unlink()

        conn: sqlite3.Connection = sqlite3.connect(str(self._output_db_path))
        cursor: sqlite3.Cursor = conn.cursor()
        cursor.executescript(
            """
            PRAGMA page_size = 4096;
            PRAGMA journal_mode = DELETE;
            PRAGMA synchronous = NORMAL;

            CREATE TABLE atlases (
                atlas_id INTEGER PRIMARY KEY,
                atlas_key TEXT UNIQUE NOT NULL,
                short_name TEXT NOT NULL,
                full_name TEXT NOT NULL,
                atlas_type TEXT NOT NULL,
                num_labels INTEGER NOT NULL
            );

            CREATE TABLE atlas_labels (
                atlas_id INTEGER NOT NULL,
                label_index INTEGER NOT NULL,
                label_name TEXT NOT NULL,
                cog_mni_x REAL NOT NULL,
                cog_mni_y REAL NOT NULL,
                cog_mni_z REAL NOT NULL,
                PRIMARY KEY (atlas_id, label_index)
            );

            CREATE TABLE voxel_lookup (
                voxel_id INTEGER PRIMARY KEY,
                packed_hits BLOB NOT NULL
            );

            CREATE INDEX idx_labels_name ON atlas_labels(label_name);
            """
        )

        sys.stdout.write(f"Extracting {len(human_xmls)} human FSL atlases...\n")
        for atlas_id, meta in enumerate(atlas_metas, start=1):
            labels = meta["labels"]
            cursor.execute(
                """
                INSERT INTO atlases (
                    atlas_id, atlas_key, short_name, full_name,
                    atlas_type, num_labels
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    atlas_id,
                    meta["key"],
                    meta["short_name"],
                    meta["name"],
                    meta["atlas_type"],
                    len(labels),
                ),
            )
            for l_idx, l_name, mni_x, mni_y, mni_z in labels:
                cursor.execute(
                    """
                    INSERT INTO atlas_labels (
                        atlas_id, label_index, label_name,
                        cog_mni_x, cog_mni_y, cog_mni_z
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (atlas_id, l_idx, l_name, mni_x, mni_y, mni_z),
                )

            img_rel: str = meta["image_rel"]
            nii_path: Path = self._image_path(img_rel)
            if not nii_path.exists():
                continue

            with gzip.open(nii_path, "rb") as f:
                hdr = f.read(352)
                dims = struct.unpack("<8h", hdr[40:56])
                dt = struct.unpack("<h", hdr[70:72])[0]
                raw_data = f.read()

            num_vols: int = dims[4] if dims[0] >= 4 else 1
            if "0.5mm" in str(nii_path):
                self._ingest_05mm_probabilistic(atlas_id, raw_data, num_vols)
            elif "1mm" in str(nii_path) and meta["atlas_type"] == "Label":
                self._ingest_1mm_discrete_labels(
                    atlas_id, raw_data, meta["value_offset"]
                )
            elif "1mm" in str(nii_path):
                self._ingest_1mm_probabilistic(atlas_id, raw_data, num_vols)
            elif meta["atlas_type"] == "Label":
                self._ingest_2mm_discrete_labels(
                    atlas_id, raw_data, dt, meta["value_offset"]
                )
            else:
                self._ingest_2mm_probabilistic(atlas_id, raw_data, num_vols)

        batch: list[tuple[int, bytes]] = []
        for voxel_id, hits in self._voxel_hits.items():
            hits.sort(key=lambda h: h[1], reverse=True)
            packed: bytes = b"".join(
                struct.pack("<BBH", a_id, prob, l_idx)
                for a_id, prob, l_idx in hits
            )
            batch.append((voxel_id, packed))
            if len(batch) >= 10000:
                cursor.executemany(
                    "INSERT INTO voxel_lookup (voxel_id, packed_hits) VALUES (?, ?)",
                    batch,
                )
                batch.clear()

        if batch:
            cursor.executemany(
                "INSERT INTO voxel_lookup (voxel_id, packed_hits) VALUES (?, ?)",
                batch,
            )

        conn.commit()
        cursor.execute("VACUUM;")
        conn.close()
        return len(self._voxel_hits)


def main() -> None:
    """Parse CLI arguments and compile the standalone FSL atlas database.

    Parameters
    ------------
    None

    Returns
    --------
        None: NoneType object
            Builds SQLite database and exits.
    """
    default_fsl: Path = (
        Path(os.environ["FSLDIR"]) / "data" / "atlases"
        if "FSLDIR" in os.environ
        else Path.home() / "fsl" / "data" / "atlases"
    )
    repo_root: Path = Path(__file__).resolve().parent.parent
    default_output: Path = repo_root / "data" / "fsl_atlases.db"

    parser = argparse.ArgumentParser(
        description="Compile FSL atlases into a standalone nVIS SQLite database"
    )
    parser.add_argument("--fsl-dir", type=Path, default=default_fsl)
    parser.add_argument("--output", type=Path, default=default_output)
    args = parser.parse_args()

    if not args.fsl_dir.exists():
        sys.stderr.write(f"Error: FSL directory not found: {args.fsl_dir}\n")
        sys.exit(1)

    builder = FSLAtlasDatabaseBuilder(
        fsl_atlases_dir=args.fsl_dir,
        output_db_path=args.output,
    )
    count: int = builder.build()
    sys.stdout.write(f"Built {args.output} ({count:,} active voxels).\n")


if __name__ == "__main__":
    main()
