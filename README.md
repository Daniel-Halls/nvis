# nVIS

**nVIS** is a standalone, interactive WebGL2 neuroimaging visualization and anatomical lookup platform extracted and expanded from Neuri.

It provides fast browser-based visualization for **NIfTI**, **CIFTI-2**, **GIfTI surfaces**, and **tractography**, combined with **offline 20-atlas FSL MNI152 lookup**, **Neurosynth functional decoding**, **zero-daemon remote SSH browsing**, **headless QA snapshot generation**, and an **MCP server** for modern AI harnesses.

## Key Features

- **NIfTI, CIFTI-2 & GIfTI WebGL2 Workstation (NiiVue)**:
  - Multiplanar (Axial/Coronal/Sagittal + 3D), single-plane, 3D render, and Mosaic/Lightbox views.
  - Multi-layer overlay stack with per-layer colormaps, opacity, intensity windowing (`cal_min`/`cal_max`), surface shaders (`Phong`, `Matcap`, `Outline`, `Rim`, `Flat`, `Toon`), radiological/neurological convention toggle, linear/nearest interpolation, colorbar toggle, 3D clip plane, and PNG screenshot export.
  - Native **CIFTI-2** (`.dscalar.nii`, `.dtseries.nii`, `.dlabel.nii`, `.pscalar.nii`, `.ptseries.nii`) and **GIfTI** (`.surf.gii`, `.func.gii`, `.shape.gii`, `.label.gii`) support with automatic local companion cortical surface discovery and template surface fallback.
  - **4D / Multi-Map Scrubber** with play/pause for 4D fMRI NIfTIs and `.dtseries.nii`/`.dscalar.nii` CIFTI files.
- **Deterministic Offline FSL Atlas & Neurosynth Lookup ("What's This?")**:
  - Instant sub-millisecond MNI152 coordinate decoding across **20 human FSL atlases** (Harvard-Oxford Cortical/Subcortical, Juelich Histological, Cerebellum, Talairach, JHU/XTRACT White-Matter Tracts, SMATT, STN, Striatum, Thalamus, Mars/Neubert/Sallet) with zero FSL or internet dependency.
  - **Live FSL mode** updates anatomical labels as you click around the brain.
  - **Neurosynth** functional term decoding with local disk caching (`~/.nvis/cache/neurosynth`) and offline canonical landmark fallback.
  - **Reverse Region Search**: search any region or white-matter tract name and click a result to jump the 3D crosshair directly to its MNI center of gravity.
- **Pure-Python Header Inspector**:
  - Parses NIfTI-1, NIfTI-2, CIFTI-2 XML (brain structures, map names, TR), and GIfTI surface geometry (vertex/triangle counts, hemisphere) without Nibabel.
- **Local & Zero-Daemon Remote SSH Browsing**:
  - Discovers hosts from `~/.ssh/config`, browses remote directories over multiplexed SSH ControlMaster sockets, stages remote files locally, and streams them with HTTP `206 Partial Content` byte ranges.
- **MCP Server for Modern LLM Harnesses**:
  - Run `nvis mcp` (or `nvis-mcp`) to give Antigravity, Claude Code, Codex, or Cursor deterministic coordinate lookup, reverse region search, header inspection, and live scene pushing to your open nVIS browser window.

## Installation

```bash
make install
```

Or with `uv`:

```bash
uv sync --all-extras
uv tool install --editable . --force
```

## Quick Start

```bash
# Launch the interactive WebGL2 visualization workstation
nvis

# Open specific NIfTI volumes, overlays, surfaces, or CIFTI files
nvis view sub-01_T1w.nii.gz --overlay stat_zmap.nii.gz
nvis view sub-01_L.midthickness.surf.gii --overlay sub-01_myelin.dscalar.nii
nvis view sub-01_task-rest.dtseries.nii --surface L.inflated.surf.gii --surface R.inflated.surf.gii

# Compare registration between two volumes (gray reference + red overlay)
nvis compare fixed_T1w.nii.gz moving_T1w.nii.gz

# Offline FSL 20-atlas + Neurosynth MNI coordinate lookup
nvis lookup -- -24 -2 -20

# Reverse anatomical lookup (region -> MNI center of gravity)
nvis search "Amygdala"
nvis atlases

# Inspect NIfTI-1/2, CIFTI-2, or GIfTI header metadata
nvis inspect sub-01_bold.nii.gz

# Generate headless PNG QA snapshot (or registration contour overlay)
nvis qa sub-01_T1w.nii.gz
nvis qa fixed_T1w.nii.gz --moving registered_T1w.nii.gz

# Run MCP stdio server for LLM harnesses
nvis mcp
```

## Atlas Database

nVIS looks for `fsl_atlases.db` in:
1. `$NVIS_ATLAS_DB`
2. `./data/fsl_atlases.db`
3. `~/.nvis/data/fsl_atlases.db`
4. `~/.neuri/brain/fsl_atlases.db`

To rebuild `fsl_atlases.db` from a local FSL installation (`$FSLDIR/data/atlases`):

```bash
uv run python scripts/build_fsl_atlas_db.py
```

## Development & Testing

```bash
make test
make lint
```
