# nVIS

**nVIS** is a standalone native desktop (Rust + Tauri v2) neuroimaging visualization and anatomical lookup application extracted and expanded from Neuri.

nVIS is a GUI app and nothing else: every feature lives in the window, and there are no command-line tools.

## Architecture

- **Native Rust Desktop Shell (`src-tauri/`)**: Tauri v2 native window (`nvis-desktop`) with native OS file dialogs (`tauri-plugin-dialog`), instant splash screen (`splash.html`), automatic sidecar lifecycle management, and zero orphan processes on window exit.
- **Local Engine Sidecar (`src/nvis/sidecar.py`, `src/nvis/server.py`)**: Started and stopped by the window. Serves files with HTTP byte ranges on `127.0.0.1`, pairs CIFTI/GIfTI overlays with companion surfaces, and answers atlas, Neurosynth, and MCP requests.
- **WebGL2 UI (`src/nvis/static/`)**: The viewer, file explorer, lookup panels, and PNG viewer.

## Installation

```bash
make install
```

This builds the desktop app and installs it to `~/.local/bin`.

## Using nVIS

Run `nvis` to open the window, or `nvis FILE...` to open it with files already loaded.

| To do this | In the window |
| :--- | :--- |
| Open volumes, surfaces, CIFTI, tracts, or PNGs, locally or over SSH | **Open**, or drag files onto the canvas |
| Add a stat map or surface overlay | **+ Overlay** |
| Check registration between two volumes | **Compare**, then Blend, Edges, or Flicker |
| Save the current view as a PNG | **Save Image** (goes to Downloads) |
| Find what is at an MNI coordinate | **What's This?** tab. Untick *Neurosynth (online)* to stay offline |
| Find the coordinates of a region | **Region Search** tab, which also lists the atlases |
| Read NIfTI, CIFTI, GIfTI, or PNG headers | **Header** tab |
| Connect an AI assistant (MCP) | **AI** tab |

In the PNG viewer, scroll, pinch, or press `+`/`-` to zoom, `0` to fit, and use the arrow keys to step between images.

## Development & Testing

```bash
make desktop-dev   # Fast debug build of Rust/Tauri shell
make desktop       # Optimized release build of Rust/Tauri shell
make test          # Run Python + Node VM frontend test suite
make lint          # Run ruff + strict mypy
```
