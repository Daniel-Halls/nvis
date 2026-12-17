"""Pure-Python neuroimaging header inspector for NIfTI-1, NIfTI-2, CIFTI-2, and GIfTI.

Parses volumetric dimensions, voxel spacing, datatypes, orientation codes,
CIFTI-2 XML brain models and map names, and GIfTI surface geometry counts
without requiring Nibabel or external binary dependencies.
"""

import gzip
import re
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Literal

from nvis.schemas import NeuroHeaderInfo


class NeuroHeaderInspector:
    """Zero-dependency header parser for NIfTI, CIFTI, GIfTI, and mesh files.

    Parameters
    ------------
    None

    Returns
    --------
        NeuroHeaderInspector: NeuroHeaderInspector instance
            Constructed header inspector.
    """

    NIFTI_DATATYPES: dict[int, str] = {
        2: "uint8",
        4: "int16",
        8: "int32",
        16: "float32",
        32: "complex64",
        64: "float64",
        128: "rgb24",
        256: "int8",
        512: "uint16",
        768: "uint32",
        1024: "int64",
        1280: "uint64",
        1536: "float128",
        2304: "rgba32",
    }

    CIFTI_SUFFIXES: tuple[str, ...] = (
        ".dscalar.nii",
        ".dtseries.nii",
        ".dlabel.nii",
        ".dconn.nii",
        ".pscalar.nii",
        ".ptseries.nii",
        ".pconn.nii",
        ".pdconn.nii",
        ".dpconn.nii",
        ".sdseries.nii",
    )

    SURFACE_OVERLAY_SUFFIXES: tuple[str, ...] = (
        ".func.gii",
        ".shape.gii",
        ".label.gii",
        ".curv",
        ".sulc",
        ".thickness",
        ".annot",
    )

    SURFACE_MESH_SUFFIXES: tuple[str, ...] = (
        ".surf.gii",
        ".gii",
        ".mz3",
        ".vtk",
        ".vtp",
        ".stl",
        ".obj",
        ".ply",
        ".pial",
        ".white",
        ".inflated",
        ".sphere",
        ".midthickness",
        ".srf",
    )

    TRACTOGRAPHY_SUFFIXES: tuple[str, ...] = (
        ".tck",
        ".trk",
        ".trx",
        ".fib",
        ".tt.gz",
    )

    VOLUME_SUFFIXES: tuple[str, ...] = (
        ".nii",
        ".nii.gz",
        ".nii.zst",
        ".mgh",
        ".mgz",
        ".dcm",
        ".ima",
        ".dim",
        ".img",
        ".hdr",
        ".nrrd",
        ".nhdr",
        ".brik",
        ".brik.gz",
        ".head",
    )

    IMAGE_SUFFIXES: tuple[str, ...] = (".png",)

    PNG_SIGNATURE: bytes = b"\x89PNG\r\n\x1a\n"

    PNG_COLOR_TYPES: dict[int, str] = {
        0: "grayscale",
        2: "RGB",
        3: "palette",
        4: "grayscale+alpha",
        6: "RGBA",
    }

    def classify_asset(
        self, filename: str
    ) -> Literal[
        "volume", "surface", "cifti", "tractography", "image", "other"
    ]:
        """Classify a neuroimaging filename into its visualization asset kind.

        Parameters
        ------------
        filename: str
            File name or file path string.

        Returns
        --------
            Literal["volume", "surface", "cifti", "tractography", "image", "other"]:
                Asset category string.
        """
        lower_name: str = Path(filename).name.lower()
        if any(lower_name.endswith(s) for s in self.CIFTI_SUFFIXES):
            return "cifti"
        if any(lower_name.endswith(s) for s in self.SURFACE_OVERLAY_SUFFIXES):
            return "cifti"
        if any(lower_name.endswith(s) for s in self.TRACTOGRAPHY_SUFFIXES):
            return "tractography"
        if any(lower_name.endswith(s) for s in self.SURFACE_MESH_SUFFIXES):
            return "surface"
        if any(lower_name.endswith(s) for s in self.VOLUME_SUFFIXES):
            return "volume"
        if any(lower_name.endswith(s) for s in self.IMAGE_SUFFIXES):
            return "image"
        return "other"

    def detect_hemisphere(self, filename: str) -> str | None:
        """Infer cortical hemisphere from standard BIDS/HCP/FreeSurfer naming.

        Parameters
        ------------
        filename: str
            Filename string to inspect.

        Returns
        --------
            str | None: string or None
                'L', 'R', 'both', or None if undetermined.
        """
        lower_name: str = Path(filename).name.lower()
        if re.search(r"(^|[._-])(hemi-l|lh|left|l)(?=[._-]|$)", lower_name):
            if re.search(r"(^|[._-])(hemi-r|rh|right|r)(?=[._-]|$)", lower_name):
                return "both"
            return "L"
        if re.search(r"(^|[._-])(hemi-r|rh|right|r)(?=[._-]|$)", lower_name):
            return "R"
        if any(lower_name.endswith(s) for s in self.CIFTI_SUFFIXES):
            return "both"
        return None

    def detect_cifti_subtype(self, filename: str) -> str | None:
        """Extract CIFTI or surface overlay subtype from filename suffix.

        Parameters
        ------------
        filename: str
            Filename string.

        Returns
        --------
            str | None: string or None
                Subtype identifier such as 'dscalar', 'dtseries', or 'func.gii'.
        """
        lower_name: str = Path(filename).name.lower()
        for suffix in self.CIFTI_SUFFIXES:
            if lower_name.endswith(suffix):
                subtype: str = suffix.lstrip(".").replace(".nii", "")
                return subtype
        for suffix in self.SURFACE_OVERLAY_SUFFIXES:
            if lower_name.endswith(suffix):
                return suffix.lstrip(".")
        return None

    def inspect_file(self, file_path: Path | str) -> NeuroHeaderInfo:
        """Inspect a neuroimaging file and extract structured header metadata.

        Parameters
        ------------
        file_path: Path | str
            Path to the neuroimaging file on disk.

        Returns
        --------
            NeuroHeaderInfo: NeuroHeaderInfo instance
                Parsed header metadata summary.
        """
        resolved: Path = Path(file_path).resolve()
        size_bytes: int = resolved.stat().st_size if resolved.is_file() else 0
        asset_kind = self.classify_asset(resolved.name)
        if asset_kind == "image":
            return self._inspect_png(resolved=resolved, size_bytes=size_bytes)
        hemisphere: str | None = self.detect_hemisphere(resolved.name)
        cifti_subtype: str | None = self.detect_cifti_subtype(resolved.name)

        lower_name: str = resolved.name.lower()
        if resolved.is_file() and (
            lower_name.endswith(".nii") or lower_name.endswith(".nii.gz")
        ):
            return self._inspect_nifti_or_cifti(
                resolved=resolved,
                size_bytes=size_bytes,
                asset_kind=asset_kind,
                hemisphere=hemisphere,
                cifti_subtype=cifti_subtype,
            )

        if resolved.is_file() and lower_name.endswith(".gii"):
            return self._inspect_gifti(
                resolved=resolved,
                size_bytes=size_bytes,
                asset_kind=asset_kind,
                hemisphere=hemisphere,
                cifti_subtype=cifti_subtype,
            )

        format_map: dict[str, str] = {
            "volume": "Neuroimaging Volume",
            "surface": "Surface Mesh",
            "cifti": "Surface Overlay",
            "tractography": "Tractography",
            "other": "Unknown",
        }
        info: NeuroHeaderInfo = NeuroHeaderInfo(
            path=str(resolved),
            filename=resolved.name,
            file_format=format_map.get(asset_kind, "Unknown"),
            asset_kind=asset_kind,
            size_bytes=size_bytes,
            hemisphere=hemisphere,
            cifti_subtype=cifti_subtype,
        )
        return info

    def _inspect_png(self, resolved: Path, size_bytes: int) -> NeuroHeaderInfo:
        """Read pixel dimensions and colour type from a PNG IHDR chunk.

        Parameters
        ------------
        resolved: Path
            Resolved PNG file path.
        size_bytes: int
            File size in bytes.

        Returns
        --------
            NeuroHeaderInfo: NeuroHeaderInfo instance
                Image metadata, with format 'Unknown' if the PNG signature
                is missing.
        """
        raw: bytes = b""
        if resolved.is_file():
            with resolved.open("rb") as png_f:
                raw = png_f.read(26)

        file_format: str = "Unknown"
        shape: list[int] = []
        datatype: str = "unknown"
        if (
            len(raw) == 26
            and raw.startswith(self.PNG_SIGNATURE)
            and raw[12:16] == b"IHDR"
        ):
            width, height, bit_depth, color_type = struct.unpack(
                ">IIBB", raw[16:26]
            )
            file_format = "PNG"
            shape = [width, height]
            color_name: str = self.PNG_COLOR_TYPES.get(color_type, "unknown")
            datatype = f"{bit_depth}-bit {color_name}"

        info: NeuroHeaderInfo = NeuroHeaderInfo(
            path=str(resolved),
            filename=resolved.name,
            file_format=file_format,
            asset_kind="image",
            size_bytes=size_bytes,
            shape=shape,
            datatype=datatype,
        )
        return info

    def _read_header_bytes(self, file_path: Path, max_bytes: int = 131072) -> bytes:
        """Read leading bytes from a raw or gzip-compressed file.

        Parameters
        ------------
        file_path: Path
            Source file path.
        max_bytes: int
            Maximum number of uncompressed bytes to read. Defaults to 131072.

        Returns
        --------
            bytes: bytes object
                Raw leading byte slice.
        """
        if file_path.name.lower().endswith(".gz"):
            with gzip.open(file_path, "rb") as gz_f:
                data: bytes = gz_f.read(max_bytes)
                return data
        with file_path.open("rb") as raw_f:
            data = raw_f.read(max_bytes)
            return data

    def _inspect_nifti_or_cifti(
        self,
        resolved: Path,
        size_bytes: int,
        asset_kind: Literal["volume", "surface", "cifti", "tractography", "other"],
        hemisphere: str | None,
        cifti_subtype: str | None,
    ) -> NeuroHeaderInfo:
        """Parse NIfTI-1, NIfTI-2, or CIFTI-2 binary header and XML extension.

        Parameters
        ------------
        resolved: Path
            Resolved path to the .nii or .nii.gz file.
        size_bytes: int
            File size in bytes.
        asset_kind: Literal["volume", "surface", "cifti", "tractography", "other"]
            Pre-classified asset category.
        hemisphere: str | None
            Pre-detected hemisphere label.
        cifti_subtype: str | None
            Pre-detected CIFTI subtype.

        Returns
        --------
            NeuroHeaderInfo: NeuroHeaderInfo instance
                Parsed NIfTI or CIFTI metadata model.
        """
        try:
            raw: bytes = self._read_header_bytes(resolved, max_bytes=262144)
        except OSError:
            return NeuroHeaderInfo(
                path=str(resolved),
                filename=resolved.name,
                file_format="NIfTI",
                asset_kind=asset_kind,
                size_bytes=size_bytes,
                hemisphere=hemisphere,
                cifti_subtype=cifti_subtype,
            )

        if len(raw) < 348:
            return NeuroHeaderInfo(
                path=str(resolved),
                filename=resolved.name,
                file_format="NIfTI",
                asset_kind=asset_kind,
                size_bytes=size_bytes,
                hemisphere=hemisphere,
                cifti_subtype=cifti_subtype,
            )

        sizeof_le: int = struct.unpack("<i", raw[:4])[0]
        sizeof_be: int = struct.unpack(">i", raw[:4])[0]

        if sizeof_le == 540 or sizeof_be == 540:
            endian: str = "<" if sizeof_le == 540 else ">"
            return self._parse_nifti2_bytes(
                resolved=resolved,
                raw=raw,
                endian=endian,
                size_bytes=size_bytes,
                asset_kind=asset_kind,
                hemisphere=hemisphere,
                cifti_subtype=cifti_subtype,
            )

        endian = ">" if (sizeof_le != 348 and sizeof_be == 348) else "<"
        return self._parse_nifti1_bytes(
            resolved=resolved,
            raw=raw,
            endian=endian,
            size_bytes=size_bytes,
            asset_kind=asset_kind,
            hemisphere=hemisphere,
            cifti_subtype=cifti_subtype,
        )

    def _parse_nifti1_bytes(
        self,
        resolved: Path,
        raw: bytes,
        endian: str,
        size_bytes: int,
        asset_kind: Literal["volume", "surface", "cifti", "tractography", "other"],
        hemisphere: str | None,
        cifti_subtype: str | None,
    ) -> NeuroHeaderInfo:
        """Decode NIfTI-1 binary header fields into NeuroHeaderInfo.

        Parameters
        ------------
        resolved: Path
            Resolved file path.
        raw: bytes
            Header byte buffer (>=348 bytes).
        endian: str
            Struct endianness prefix ('<' or '>').
        size_bytes: int
            File size in bytes.
        asset_kind: Literal["volume", "surface", "cifti", "tractography", "other"]
            Asset category.
        hemisphere: str | None
            Detected hemisphere label.
        cifti_subtype: str | None
            Detected CIFTI subtype if applicable.

        Returns
        --------
            NeuroHeaderInfo: NeuroHeaderInfo instance
                Parsed NIfTI-1 metadata.
        """
        dims: tuple[int, ...] = struct.unpack(f"{endian}8h", raw[40:56])
        ndim: int = max(1, min(dims[0], 7))
        shape: list[int] = [int(d) for d in dims[1 : 1 + ndim] if d > 0]

        dt_code: int = struct.unpack(f"{endian}h", raw[70:72])[0]
        datatype_str: str = self.NIFTI_DATATYPES.get(dt_code, f"code_{dt_code}")

        pixdim: tuple[float, ...] = struct.unpack(f"{endian}8f", raw[76:108])
        voxel_sizes: list[float] = [
            round(abs(float(p)), 4) for p in pixdim[1:4] if p > 0.0
        ]
        tr_val: float | None = (
            round(float(pixdim[4]), 4)
            if ndim >= 4 and pixdim[4] > 0.0
            else None
        )

        orientation: str | None = self._extract_nifti1_orientation(raw, endian)

        info: NeuroHeaderInfo = NeuroHeaderInfo(
            path=str(resolved),
            filename=resolved.name,
            file_format="NIfTI-1",
            asset_kind=asset_kind,
            size_bytes=size_bytes,
            shape=shape,
            voxel_sizes_mm=voxel_sizes,
            datatype=datatype_str,
            orientation=orientation,
            tr_seconds=tr_val,
            cifti_subtype=cifti_subtype,
            hemisphere=hemisphere,
        )
        return info

    def _extract_nifti1_orientation(self, raw: bytes, endian: str) -> str | None:
        """Derive a 3-letter anatomical orientation code from NIfTI-1 sform.

        Parameters
        ------------
        raw: bytes
            Raw NIfTI-1 header bytes.
        endian: str
            Struct endianness prefix ('<' or '>').

        Returns
        --------
            str | None: string or None
                3-letter orientation code such as 'RAS' or 'LAS', or None.
        """
        if len(raw) < 328:
            return None
        sform_code: int = struct.unpack(f"{endian}h", raw[254:256])[0]
        if sform_code <= 0:
            return None

        row_x = struct.unpack(f"{endian}4f", raw[280:296])
        row_y = struct.unpack(f"{endian}4f", raw[296:312])
        row_z = struct.unpack(f"{endian}4f", raw[312:328])
        cols: list[tuple[float, float, float]] = [
            (row_x[0], row_y[0], row_z[0]),
            (row_x[1], row_y[1], row_z[1]),
            (row_x[2], row_y[2], row_z[2]),
        ]
        axis_labels: tuple[tuple[str, str], ...] = (
            ("L", "R"),
            ("P", "A"),
            ("I", "S"),
        )
        letters: list[str] = []
        for col in cols:
            abs_vals: list[float] = [abs(v) for v in col]
            if max(abs_vals) <= 1e-9:
                return None
            max_axis: int = abs_vals.index(max(abs_vals))
            pos_label: str = axis_labels[max_axis][1]
            neg_label: str = axis_labels[max_axis][0]
            letters.append(pos_label if col[max_axis] >= 0.0 else neg_label)
        code: str = "".join(letters)
        return code

    def _parse_nifti2_bytes(
        self,
        resolved: Path,
        raw: bytes,
        endian: str,
        size_bytes: int,
        asset_kind: Literal["volume", "surface", "cifti", "tractography", "other"],
        hemisphere: str | None,
        cifti_subtype: str | None,
    ) -> NeuroHeaderInfo:
        """Decode NIfTI-2 / CIFTI-2 binary header and embedded CIFTI XML.

        Parameters
        ------------
        resolved: Path
            Resolved file path.
        raw: bytes
            Header and XML extension byte buffer.
        endian: str
            Struct endianness prefix ('<' or '>').
        size_bytes: int
            File size in bytes.
        asset_kind: Literal["volume", "surface", "cifti", "tractography", "other"]
            Asset category.
        hemisphere: str | None
            Detected hemisphere label.
        cifti_subtype: str | None
            Detected CIFTI subtype.

        Returns
        --------
            NeuroHeaderInfo: NeuroHeaderInfo instance
                Parsed NIfTI-2 or CIFTI-2 metadata.
        """
        if len(raw) < 540:
            return NeuroHeaderInfo(
                path=str(resolved),
                filename=resolved.name,
                file_format="NIfTI-2",
                asset_kind=asset_kind,
                size_bytes=size_bytes,
                hemisphere=hemisphere,
                cifti_subtype=cifti_subtype,
            )

        dt_code: int = struct.unpack(f"{endian}h", raw[12:14])[0]
        datatype_str: str = self.NIFTI_DATATYPES.get(dt_code, f"code_{dt_code}")
        dims: tuple[int, ...] = struct.unpack(f"{endian}8q", raw[16:80])
        ndim: int = max(1, min(int(dims[0]), 7))
        shape: list[int] = [int(d) for d in dims[1 : 1 + ndim] if d > 0]

        pixdim: tuple[float, ...] = struct.unpack(f"{endian}8d", raw[104:168])
        voxel_sizes: list[float] = [
            round(abs(float(p)), 4) for p in pixdim[1:4] if p > 0.0
        ]

        cifti_xml: dict[str, list[str] | float | None] = (
            self._extract_cifti_xml_metadata(raw)
        )
        structures: list[str] = list(
            cifti_xml["brain_structures"]
            if isinstance(cifti_xml["brain_structures"], list)
            else []
        )
        map_names: list[str] = list(
            cifti_xml["map_names"]
            if isinstance(cifti_xml["map_names"], list)
            else []
        )
        xml_tr = cifti_xml["tr_seconds"]
        tr_seconds: float | None = xml_tr if isinstance(xml_tr, float) else None

        is_cifti: bool = (
            asset_kind == "cifti"
            or cifti_subtype is not None
            or len(structures) > 0
            or b"<CIFTI" in raw
        )
        resolved_kind: Literal[
            "volume", "surface", "cifti", "tractography", "other"
        ] = "cifti" if is_cifti else asset_kind
        file_format: str = "CIFTI-2" if is_cifti else "NIfTI-2"

        if structures:
            has_left: bool = any("LEFT" in s.upper() for s in structures)
            has_right: bool = any("RIGHT" in s.upper() for s in structures)
            if has_left and has_right:
                hemisphere = "both"
            elif has_left:
                hemisphere = "L"
            elif has_right:
                hemisphere = "R"

        info: NeuroHeaderInfo = NeuroHeaderInfo(
            path=str(resolved),
            filename=resolved.name,
            file_format=file_format,
            asset_kind=resolved_kind,
            size_bytes=size_bytes,
            shape=shape,
            voxel_sizes_mm=voxel_sizes,
            datatype=datatype_str,
            tr_seconds=tr_seconds,
            cifti_subtype=cifti_subtype,
            brain_structures=structures,
            map_names=map_names[:64],
            hemisphere=hemisphere,
        )
        return info

    def _extract_cifti_xml_metadata(
        self, raw: bytes
    ) -> dict[str, list[str] | float | None]:
        """Extract brain structures, map names, and TR from CIFTI-2 XML block.

        Parameters
        ------------
        raw: bytes
            Raw NIfTI-2/CIFTI-2 header bytes including extension payload.

        Returns
        --------
            dict[str, list[str] | float | None]: dictionary object
                Extracted brain_structures, map_names, and tr_seconds.
        """
        result: dict[str, list[str] | float | None] = {
            "brain_structures": [],
            "map_names": [],
            "tr_seconds": None,
        }
        start_idx: int = raw.find(b"<CIFTI")
        end_idx: int = raw.find(b"</CIFTI>")
        if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
            return result

        xml_bytes: bytes = raw[start_idx : end_idx + len(b"</CIFTI>")]
        try:
            root: ET.Element = ET.fromstring(xml_bytes)
        except ET.ParseError:
            return result

        structures: list[str] = []
        map_names: list[str] = []
        tr_seconds: float | None = None

        for elem in root.iter():
            tag: str = elem.tag.split("}")[-1]
            if tag == "BrainModel":
                struct_name: str = elem.attrib.get("BrainStructure", "").strip()
                if struct_name and struct_name not in structures:
                    structures.append(struct_name)
            elif tag == "MapName" and elem.text and elem.text.strip():
                map_names.append(elem.text.strip())
            elif tag == "MatrixIndicesMap":
                step_str: str | None = elem.attrib.get("SeriesStep")
                if step_str:
                    try:
                        step_val: float = float(step_str)
                        if step_val > 0.0:
                            tr_seconds = round(step_val, 4)
                    except ValueError:
                        pass

        result["brain_structures"] = structures
        result["map_names"] = map_names
        result["tr_seconds"] = tr_seconds
        return result

    def _inspect_gifti(
        self,
        resolved: Path,
        size_bytes: int,
        asset_kind: Literal["volume", "surface", "cifti", "tractography", "other"],
        hemisphere: str | None,
        cifti_subtype: str | None,
    ) -> NeuroHeaderInfo:
        """Inspect GIfTI XML metadata for surface vertex and triangle counts.

        Parameters
        ------------
        resolved: Path
            Resolved path to the .gii file.
        size_bytes: int
            File size in bytes.
        asset_kind: Literal["volume", "surface", "cifti", "tractography", "other"]
            Pre-classified asset category.
        hemisphere: str | None
            Pre-detected hemisphere.
        cifti_subtype: str | None
            Overlay subtype if applicable.

        Returns
        --------
            NeuroHeaderInfo: NeuroHeaderInfo instance
                Parsed GIfTI metadata.
        """
        vertex_count: int | None = None
        triangle_count: int | None = None
        structures: list[str] = []
        datatype_str: str = "float32"

        try:
            raw_text: str = resolved.read_bytes()[:65536].decode(
                "utf-8", errors="ignore"
            )
            for match in re.finditer(r"<DataArray\b([^>]*)>", raw_text):
                attrs: str = match.group(1)
                intent_m = re.search(r'Intent="([^"]+)"', attrs)
                dim0_m = re.search(r'Dim0="(\d+)"', attrs)
                dt_m = re.search(r'DataType="([^"]+)"', attrs)
                intent: str = intent_m.group(1) if intent_m else ""
                dim0: int | None = int(dim0_m.group(1)) if dim0_m else None
                if dt_m:
                    datatype_str = dt_m.group(1).replace("NIFTI_TYPE_", "").lower()
                if "POINTSET" in intent and dim0 is not None:
                    vertex_count = dim0
                elif "TRIANGLE" in intent and dim0 is not None:
                    triangle_count = dim0
                elif dim0 is not None and vertex_count is None:
                    vertex_count = dim0

            for struct_m in re.finditer(
                r"<Name>\s*<!\[CDATA\[AnatomicalStructurePrimary\]\]>\s*</Name>\s*"
                r"<Value>\s*<!\[CDATA\[([^\]]+)\]\]>\s*</Value>",
                raw_text,
            ):
                s_val: str = struct_m.group(1).strip()
                if s_val and s_val not in structures:
                    structures.append(s_val)
                    if "LEFT" in s_val.upper():
                        hemisphere = "L"
                    elif "RIGHT" in s_val.upper():
                        hemisphere = "R"
        except OSError:
            pass

        shape: list[int] = []
        if vertex_count is not None:
            shape.append(vertex_count)
        if triangle_count is not None:
            shape.append(triangle_count)

        info: NeuroHeaderInfo = NeuroHeaderInfo(
            path=str(resolved),
            filename=resolved.name,
            file_format="GIfTI",
            asset_kind=asset_kind,
            size_bytes=size_bytes,
            shape=shape,
            datatype=datatype_str,
            cifti_subtype=cifti_subtype,
            brain_structures=structures,
            hemisphere=hemisphere,
            vertex_count=vertex_count,
            triangle_count=triangle_count,
        )
        return info


__all__: list[str] = ["NeuroHeaderInspector"]
