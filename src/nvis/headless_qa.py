"""Headless QA snapshot and registration overlay generator for nVIS.

Generates deterministic orthographic slice PNG snapshots and registration
contour overlays directly on headless compute nodes with zero external GUI
or imaging library dependencies.
"""

import gzip
import math
import struct
import zlib
from pathlib import Path
from typing import Any

from nvis.header_inspector import NeuroHeaderInspector
from nvis.schemas import NeuroHeaderInfo


class PurePNGWriter:
    """Zero-dependency pure-Python PNG encoder for headless diagnostic renders.

    Parameters
    ------------
    None

    Returns
    --------
        PurePNGWriter: PurePNGWriter instance
            Constructed PNG writer.
    """

    @staticmethod
    def _create_chunk(tag: bytes, data: bytes) -> bytes:
        """Construct a single PNG chunk with length, tag, data, and CRC32.

        Parameters
        ------------
        tag: bytes
            4-byte chunk type tag (e.g. b'IHDR', b'IDAT', b'IEND').
        data: bytes
            Chunk payload bytes.

        Returns
        --------
            bytes: bytes object
                Formatted PNG chunk block.
        """
        length: bytes = struct.pack(">I", len(data))
        crc: int = zlib.crc32(tag + data) & 0xFFFFFFFF
        crc_bytes: bytes = struct.pack(">I", crc)
        chunk: bytes = length + tag + data + crc_bytes
        return chunk

    def write_grayscale_png(
        self, width: int, height: int, pixels: bytes, output_path: Path
    ) -> Path:
        """Encode 8-bit grayscale pixel stream into a valid PNG file.

        Parameters
        ------------
        width: int
            Image width in pixels.
        height: int
            Image height in pixels.
        pixels: bytes
            Raw byte sequence of length (width * height), values 0-255.
        output_path: Path
            Target destination path for PNG file.

        Returns
        --------
            Path: Path object
                Path to the written PNG file.
        """
        signature: bytes = b"\x89PNG\r\n\x1a\n"
        ihdr_data: bytes = struct.pack(
            ">IIBBBBB", width, height, 8, 0, 0, 0, 0
        )
        ihdr_chunk: bytes = self._create_chunk(b"IHDR", ihdr_data)

        raw_scanlines: bytearray = bytearray()
        for y in range(height):
            raw_scanlines.append(0)
            start_idx: int = y * width
            raw_scanlines.extend(pixels[start_idx : start_idx + width])

        compressed_data: bytes = zlib.compress(bytes(raw_scanlines), level=6)
        idat_chunk: bytes = self._create_chunk(b"IDAT", compressed_data)
        iend_chunk: bytes = self._create_chunk(b"IEND", b"")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("wb") as f:
            f.write(signature + ihdr_chunk + idat_chunk + iend_chunk)

        return output_path

    def write_rgb_png(
        self, width: int, height: int, rgb_pixels: bytes, output_path: Path
    ) -> Path:
        """Encode 24-bit RGB pixel stream into a valid PNG file.

        Parameters
        ------------
        width: int
            Image width in pixels.
        height: int
            Image height in pixels.
        rgb_pixels: bytes
            Raw byte sequence of length (width * height * 3).
        output_path: Path
            Target destination path for PNG file.

        Returns
        --------
            Path: Path object
                Path to the written PNG file.
        """
        signature: bytes = b"\x89PNG\r\n\x1a\n"
        ihdr_data: bytes = struct.pack(
            ">IIBBBBB", width, height, 8, 2, 0, 0, 0
        )
        ihdr_chunk: bytes = self._create_chunk(b"IHDR", ihdr_data)

        raw_scanlines: bytearray = bytearray()
        row_stride: int = width * 3
        for y in range(height):
            raw_scanlines.append(0)
            start_idx: int = y * row_stride
            raw_scanlines.extend(rgb_pixels[start_idx : start_idx + row_stride])

        compressed_data: bytes = zlib.compress(bytes(raw_scanlines), level=6)
        idat_chunk: bytes = self._create_chunk(b"IDAT", compressed_data)
        iend_chunk: bytes = self._create_chunk(b"IEND", b"")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("wb") as f:
            f.write(signature + ihdr_chunk + idat_chunk + iend_chunk)

        return output_path


class HeadlessQAGenerator:
    """Generates deterministic QA slice montages and registration overlays.

    Parameters
    ------------
    output_dir: Path | str | None
        Directory where generated QA snapshots will be saved. Defaults to
        current working directory.

    Returns
    --------
        HeadlessQAGenerator: HeadlessQAGenerator instance
            Constructed QA generator instance.
    """

    def __init__(self, output_dir: Path | str | None = None) -> None:
        """Initialize generator with destination output directory.

        Parameters
        ------------
        output_dir: Path | str | None
            Output directory path. Defaults to None.

        Returns
        --------
            None: NoneType object
                Initializes generator state.
        """
        self._output_dir: Path = (
            Path(output_dir) if output_dir is not None else Path.cwd()
        )
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._png_writer: PurePNGWriter = PurePNGWriter()
        self._inspector: NeuroHeaderInspector = NeuroHeaderInspector()

    def _read_raw_voxels(
        self, nifti_path: Path
    ) -> tuple[tuple[int, int, int], list[float]]:
        """Read 3D volume dimensions and raw scalar voxel array from NIfTI.

        Parameters
        ------------
        nifti_path: Path
            Path to .nii or .nii.gz file.

        Returns
        --------
            tuple[tuple[int, int, int], list[float]]: tuple object
                Tuple of ((dim_x, dim_y, dim_z), voxel_intensities).
        """
        meta: NeuroHeaderInfo = self._inspector.inspect_file(nifti_path)
        shape: list[int] = meta.shape if meta.shape else [10, 10, 10]
        dim_x: int = max(1, shape[0])
        dim_y: int = max(1, shape[1] if len(shape) > 1 else 1)
        dim_z: int = max(1, shape[2] if len(shape) > 2 else 1)
        total_voxels: int = dim_x * dim_y * dim_z

        if nifti_path.name.lower().endswith(".gz"):
            with gzip.open(nifti_path, "rb") as gz_f:
                raw_bytes: bytes = gz_f.read()
        else:
            with nifti_path.open("rb") as raw_f:
                raw_bytes = raw_f.read()

        endian: str = "<"
        if len(raw_bytes) >= 4:
            sizeof_hdr_le: int = struct.unpack("<i", raw_bytes[:4])[0]
            if sizeof_hdr_le != 348:
                sizeof_hdr_be: int = struct.unpack(">i", raw_bytes[:4])[0]
                if sizeof_hdr_be == 348:
                    endian = ">"

        datatype: int = 4
        if len(raw_bytes) >= 72:
            datatype = struct.unpack(f"{endian}h", raw_bytes[70:72])[0]

        vox_offset: int = 352
        if len(raw_bytes) >= 112:
            custom_offset: int = int(
                struct.unpack(f"{endian}f", raw_bytes[108:112])[0]
            )
            if 348 <= custom_offset < len(raw_bytes):
                vox_offset = custom_offset

        scl_slope: float = 1.0
        scl_inter: float = 0.0
        has_scaling: bool = False
        if len(raw_bytes) >= 120:
            slope_val: float = float(
                struct.unpack(f"{endian}f", raw_bytes[112:116])[0]
            )
            inter_val: float = float(
                struct.unpack(f"{endian}f", raw_bytes[116:120])[0]
            )
            if slope_val != 0.0 and math.isfinite(slope_val):
                scl_slope = slope_val
                scl_inter = inter_val
                has_scaling = True

        data_payload: bytes = raw_bytes[vox_offset:]
        datatype_map: dict[int, tuple[str, int]] = {
            2: ("B", 1),
            4: ("h", 2),
            8: ("i", 4),
            16: ("f", 4),
            64: ("d", 8),
            256: ("b", 1),
            512: ("H", 2),
            768: ("I", 4),
        }
        fmt_char, elem_bytes = datatype_map.get(datatype, ("h", 2))
        bytes_needed: int = total_voxels * elem_bytes

        voxels: list[float] = []
        if len(data_payload) >= bytes_needed:
            fmt_str: str = f"{endian}{total_voxels}{fmt_char}"
            voxels = [
                float(v)
                for v in struct.unpack(fmt_str, data_payload[:bytes_needed])
            ]
        else:
            actual_count: int = len(data_payload) // elem_bytes
            if actual_count > 0:
                fmt_str = f"{endian}{actual_count}{fmt_char}"
                voxels = [
                    float(v)
                    for v in struct.unpack(
                        fmt_str, data_payload[: actual_count * elem_bytes]
                    )
                ]
            if len(voxels) < total_voxels:
                voxels.extend([0.0] * (total_voxels - len(voxels)))

        if has_scaling:
            voxels = [v * scl_slope + scl_inter for v in voxels]

        return ((dim_x, dim_y, dim_z), voxels)

    def _normalize_slice(
        self, slice_data: list[float], width: int, height: int
    ) -> bytes:
        """Scale slice intensities to 0-255 uint8 range.

        Parameters
        ------------
        slice_data: list[float]
            Raw slice intensities.
        width: int
            Slice width in pixels.
        height: int
            Slice height in pixels.

        Returns
        --------
            bytes: bytes object
                Normalized uint8 byte stream.
        """
        if not slice_data:
            return bytes([0] * (width * height))

        min_val: float = min(slice_data)
        max_val: float = max(slice_data)
        span: float = max_val - min_val

        out: bytearray = bytearray()
        if span <= 1e-9:
            out.extend([0] * len(slice_data))
        else:
            for val in slice_data:
                normalized: int = int(((val - min_val) / span) * 255.0)
                clamped: int = max(0, min(255, normalized))
                out.append(clamped)

        return bytes(out)

    def generate_orthographic_snapshot(
        self,
        nifti_path: Path | str,
        output_name: str | None = None,
    ) -> dict[str, Any]:
        """Generate a 3-panel orthographic snapshot (axial, coronal, sagittal).

        Parameters
        ------------
        nifti_path: Path | str
            Target NIfTI volume path.
        output_name: str | None
            Output PNG filename override. Defaults to auto-generated name.

        Returns
        --------
            dict[str, Any]: dictionary object
                Snapshot result dictionary with file path, dimensions, and size.
        """
        src_path: Path = Path(nifti_path)
        (dim_x, dim_y, dim_z), voxels = self._read_raw_voxels(src_path)

        mid_x: int = dim_x // 2
        mid_y: int = dim_y // 2
        mid_z: int = dim_z // 2

        axial_slice: list[float] = []
        for y in range(dim_y):
            for x in range(dim_x):
                idx = x + y * dim_x + mid_z * (dim_x * dim_y)
                axial_slice.append(
                    float(voxels[idx]) if idx < len(voxels) else 0.0
                )

        coronal_slice: list[float] = []
        for z in range(dim_z):
            for x in range(dim_x):
                idx = x + mid_y * dim_x + z * (dim_x * dim_y)
                coronal_slice.append(
                    float(voxels[idx]) if idx < len(voxels) else 0.0
                )

        sagittal_slice: list[float] = []
        for z in range(dim_z):
            for y in range(dim_y):
                idx = mid_x + y * dim_x + z * (dim_x * dim_y)
                sagittal_slice.append(
                    float(voxels[idx]) if idx < len(voxels) else 0.0
                )

        panel_h: int = max(dim_y, dim_z)
        mosaic_w: int = dim_x + dim_x + dim_y
        mosaic_h: int = panel_h

        mosaic_pixels: bytearray = bytearray(mosaic_w * mosaic_h)
        norm_axial: bytes = self._normalize_slice(axial_slice, dim_x, dim_y)
        norm_coronal: bytes = self._normalize_slice(coronal_slice, dim_x, dim_z)
        norm_sagittal: bytes = self._normalize_slice(
            sagittal_slice, dim_y, dim_z
        )

        for y in range(dim_y):
            row_start = y * mosaic_w
            mosaic_pixels[row_start : row_start + dim_x] = norm_axial[
                y * dim_x : (y + 1) * dim_x
            ]

        for z in range(dim_z):
            row_start = z * mosaic_w + dim_x
            mosaic_pixels[row_start : row_start + dim_x] = norm_coronal[
                z * dim_x : (z + 1) * dim_x
            ]

        for z in range(dim_z):
            row_start = z * mosaic_w + (dim_x * 2)
            mosaic_pixels[row_start : row_start + dim_y] = norm_sagittal[
                z * dim_y : (z + 1) * dim_y
            ]

        out_filename: str = (
            output_name
            if output_name is not None
            else f"{src_path.stem}_qa_ortho.png"
        )
        out_dest: Path = self._output_dir / out_filename
        self._png_writer.write_grayscale_png(
            mosaic_w, mosaic_h, bytes(mosaic_pixels), out_dest
        )

        file_size: int = out_dest.stat().st_size
        result: dict[str, Any] = {
            "snapshot_path": str(out_dest),
            "width": mosaic_w,
            "height": mosaic_h,
            "file_size_bytes": file_size,
            "dimensions": (dim_x, dim_y, dim_z),
            "slice_indices": (mid_x, mid_y, mid_z),
            "quality_status": "OK" if file_size < 200000 else "WARNING",
        }
        return result

    def generate_registration_overlay(
        self,
        fixed_path: Path | str,
        moving_path: Path | str,
        output_name: str | None = None,
    ) -> dict[str, Any]:
        """Generate contour overlay of fixed brain edges over moving volume.

        Parameters
        ------------
        fixed_path: Path | str
            Path to reference/target NIfTI volume.
        moving_path: Path | str
            Path to moving/registered source NIfTI volume.
        output_name: str | None
            Output PNG filename override. Defaults to auto-generated name.

        Returns
        --------
            dict[str, Any]: dictionary object
                Overlay result dictionary with output path and file size.
        """
        ref_path: Path = Path(fixed_path)
        mov_path: Path = Path(moving_path)

        (fx_x, fx_y, fx_z), fx_voxels = self._read_raw_voxels(ref_path)
        (mv_x, mv_y, mv_z), mv_voxels = self._read_raw_voxels(mov_path)

        w: int = min(fx_x, mv_x)
        h: int = min(fx_y, mv_y)
        mid_z: int = min(fx_z, mv_z) // 2

        fx_slice: list[float] = []
        mv_slice: list[float] = []
        for y in range(h):
            for x in range(w):
                f_idx = x + y * fx_x + mid_z * (fx_x * fx_y)
                m_idx = x + y * mv_x + mid_z * (mv_x * mv_y)
                fx_slice.append(
                    float(fx_voxels[f_idx]) if f_idx < len(fx_voxels) else 0.0
                )
                mv_slice.append(
                    float(mv_voxels[m_idx]) if m_idx < len(mv_voxels) else 0.0
                )

        norm_mv: bytes = self._normalize_slice(mv_slice, w, h)
        norm_fx: bytes = self._normalize_slice(fx_slice, w, h)

        rgb_pixels: bytearray = bytearray()
        for y in range(h):
            for x in range(w):
                idx = y * w + x
                base_lum: int = norm_mv[idx]
                is_edge: bool = False
                if 0 < x < w - 1 and 0 < y < h - 1:
                    gx: int = abs(norm_fx[idx + 1] - norm_fx[idx - 1])
                    gy: int = abs(norm_fx[idx + w] - norm_fx[idx - w])
                    if gx + gy > 80:
                        is_edge = True

                if is_edge:
                    rgb_pixels.extend([255, 30, 30])
                else:
                    rgb_pixels.extend([base_lum, base_lum, base_lum])

        out_filename: str = (
            output_name
            if output_name is not None
            else f"{mov_path.stem}_reg_overlay.png"
        )
        out_dest: Path = self._output_dir / out_filename
        self._png_writer.write_rgb_png(w, h, bytes(rgb_pixels), out_dest)

        file_size: int = out_dest.stat().st_size
        result: dict[str, Any] = {
            "snapshot_path": str(out_dest),
            "width": w,
            "height": h,
            "file_size_bytes": file_size,
            "fixed_volume": str(ref_path),
            "moving_volume": str(mov_path),
            "quality_status": "OK" if file_size < 200000 else "WARNING",
        }
        return result


__all__: list[str] = ["HeadlessQAGenerator", "PurePNGWriter"]
