"""UI color theme catalog for the nVIS visualization platform.

Provides curated dark and high-contrast scientific workstation palettes
matching CSS custom properties consumed by the nVIS frontend.
"""

from typing import Any


class ThemeRegistry:
    """Registry of built-in UI color themes for nVIS.

    Parameters
    ------------
    None

    Returns
    --------
        ThemeRegistry: ThemeRegistry instance
            Constructed theme registry.
    """

    def __init__(self) -> None:
        """Initialize the built-in theme collection.

        Parameters
        ------------
        None

        Returns
        --------
            None: NoneType object
                Populates internal theme definitions.
        """
        self._themes: dict[str, dict[str, Any]] = {
            "nvis-grid": {
                "name": "nvis-grid",
                "display_name": "nVIS Grid",
                "canvas_bg": [0.047, 0.067, 0.082, 1.0],
                "css_variables": {
                    "--nvis-bg": "#0c1115",
                    "--nvis-fg": "#e6e8eb",
                    "--nvis-surface": "#141b21",
                    "--nvis-surface-elevated": "#1b242c",
                    "--nvis-panel": "#10161b",
                    "--nvis-border": "#212b34",
                    "--nvis-primary": "#38bdf8",
                    "--nvis-secondary": "#9aa5b1",
                    "--nvis-accent": "#818cf8",
                    "--nvis-warning": "#d4a853",
                    "--nvis-error": "#e06c75",
                    "--nvis-success": "#4ade80",
                    "--nvis-muted": "#6e7b88",
                    "--nvis-selection-bg": "#1e2a35",
                    "--nvis-selection-fg": "#f3f5f7",
                },
            },
            "nord": {
                "name": "nord",
                "display_name": "Nord",
                "canvas_bg": [0.180, 0.204, 0.251, 1.0],
                "css_variables": {
                    "--nvis-bg": "#2e3440",
                    "--nvis-fg": "#eceff4",
                    "--nvis-surface": "#3b4252",
                    "--nvis-surface-elevated": "#434c5e",
                    "--nvis-panel": "#282e39",
                    "--nvis-border": "#4c566a",
                    "--nvis-primary": "#88c0d0",
                    "--nvis-secondary": "#d8dee9",
                    "--nvis-accent": "#81a1c1",
                    "--nvis-warning": "#ebcb8b",
                    "--nvis-error": "#bf616a",
                    "--nvis-success": "#a3be8c",
                    "--nvis-muted": "#7b88a1",
                    "--nvis-selection-bg": "#434c5e",
                    "--nvis-selection-fg": "#eceff4",
                },
            },
            "catppuccin": {
                "name": "catppuccin",
                "display_name": "Catppuccin Mocha",
                "canvas_bg": [0.118, 0.118, 0.180, 1.0],
                "css_variables": {
                    "--nvis-bg": "#1e1e2e",
                    "--nvis-fg": "#cdd6f4",
                    "--nvis-surface": "#262637",
                    "--nvis-surface-elevated": "#313244",
                    "--nvis-panel": "#181825",
                    "--nvis-border": "#45475a",
                    "--nvis-primary": "#89b4fa",
                    "--nvis-secondary": "#bac2de",
                    "--nvis-accent": "#cba6f7",
                    "--nvis-warning": "#f9e2af",
                    "--nvis-error": "#f38ba8",
                    "--nvis-success": "#a6e3a1",
                    "--nvis-muted": "#7f849c",
                    "--nvis-selection-bg": "#313244",
                    "--nvis-selection-fg": "#cdd6f4",
                },
            },
            "obsidian": {
                "name": "obsidian",
                "display_name": "Obsidian Black",
                "canvas_bg": [0.0, 0.0, 0.0, 1.0],
                "css_variables": {
                    "--nvis-bg": "#000000",
                    "--nvis-fg": "#f1f5f9",
                    "--nvis-surface": "#0f1216",
                    "--nvis-surface-elevated": "#181d24",
                    "--nvis-panel": "#090b0e",
                    "--nvis-border": "#262d38",
                    "--nvis-primary": "#f8fafc",
                    "--nvis-secondary": "#94a3b8",
                    "--nvis-accent": "#38bdf8",
                    "--nvis-warning": "#facc15",
                    "--nvis-error": "#f87171",
                    "--nvis-success": "#4ade80",
                    "--nvis-muted": "#64748b",
                    "--nvis-selection-bg": "#1e293b",
                    "--nvis-selection-fg": "#ffffff",
                },
            },
        }

    def list_themes(self) -> list[dict[str, Any]]:
        """Return all available UI theme payloads.

        Parameters
        ------------
        None

        Returns
        --------
            list[dict[str, Any]]: list object
                List of serialized theme dictionaries.
        """
        themes_list: list[dict[str, Any]] = list(self._themes.values())
        return themes_list

    def get_theme(self, name: str) -> dict[str, Any]:
        """Retrieve a specific theme dictionary by name with safe fallback.

        Parameters
        ------------
        name: str
            Theme identifier key.

        Returns
        --------
            dict[str, Any]: dictionary object
                Matching theme definition or default 'nvis-grid'.
        """
        theme: dict[str, Any] = self._themes.get(
            name, self._themes["nvis-grid"]
        )
        return theme


__all__: list[str] = ["ThemeRegistry"]
