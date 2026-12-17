# nVIS

**nVIS** is a standalone native desktop (Rust + Tauri v2) neuroimaging visualization and anatomical lookup application extracted and expanded from Neuri.

It launches as a native OS window (`nvis` / `nvis-desktop`) powered by a Rust Tauri v2 shell and local loopback engine, providing hardware-accelerated WebGL2 rendering for **NIfTI**, **CIFTI-2**, **GIfTI surfaces**, and **tractography**, plus **PNG** figures, combined with **offline 20-atlas FSL MNI152 lookup**, **Neurosynth functional decoding**, **zero-daemon remote SSH browsing**, **headless QA snapshots**, and an **MCP server** for modern AI harnesses.

## Architecture

- **Native Rust Desktop Shell (`src-tauri/`)**: Tauri v2 native window (`nvis-desktop`) with native OS file dialogs (`tauri-plugin-dialog`), instant splash screen (`splash.html`), automatic sidecar lifecycle management, and zero orphan processes on window exit.
- **Local Engine Sidecar (`src/nvis/sidecar.py`, `src/nvis/server.py`)**: Binds an ephemeral `127.0.0.1` loopback port, streams local/staged volumes with HTTP `206 Partial Content` byte ranges, pairs CIFTI/GIfTI overlays with companion surfaces, and serves the offline 20-atlas SQLite database and Neurosynth decoder.
- **WebGL2 Workstation UI (`src/nvis/static/`)**: Multi-layer NIfTI/CIFTI/GIfTI/Tractography viewer with 4D scrubbing, live FSL coordinate decoding, reverse anatomical region search with crosshair jumping, header inspector, and built-in themes.

## Installation

```bash
make install
```

This syncs Python dependencies with `uv`, installs `nvis`, `nvis-mcp`, and `nvis-sidecar`, compiles the release Rust/Tauri `nvis-desktop` binary, and installs it to `~/.local/bin/nvis-desktop`.

## Quick Start

```bash
# Launch the standalone native Rust/Tauri GUI window
nvis
# Or launch the native Rust binary directly
nvis-desktop

# Open specific NIfTI volumes, overlays, surfaces, or CIFTI files in the native GUI
nvis view sub-01_T1w.nii.gz --overlay stat_zmap.nii.gz
nvis view sub-01_L.midthickness.surf.gii --overlay sub-01_myelin.dscalar.nii
nvis view sub-01_task-rest.dtseries.nii --surface L.inflated.surf.gii --surface R.inflated.surf.gii

# Open PNG figures (QC reports, plots); arrow keys step between them, scroll, pinch or +/- zooms
nvis view sub-01_qc.png sub-02_qc.png

# Compare registration between two volumes (gray reference + red overlay)
nvis compare fixed_T1w.nii.gz moving_T1w.nii.gz

# Optional browser mode fallback (if running headless or over port forwarding)
nvis --web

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

# Run MCP stdio server for modern LLM harnesses
nvis mcp
```

## Development & Testing

```bash
make desktop-dev   # Fast debug build of Rust/Tauri shell
make desktop       # Optimized release build of Rust/Tauri shell
make test          # Run Python + Node VM frontend test suite
make lint          # Run ruff + strict mypy
```
