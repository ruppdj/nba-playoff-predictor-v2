"""
config.py — Central configuration loader for nba_predictor_v2.

Loads conf/config.yaml relative to the project root and exposes a `cfg`
singleton.  Access values with dict-style dot notation; use cfg.path() to
resolve relative path strings to absolute Paths.

Usage
-----
    from nba_predictor_v2.config import cfg

    root   = cfg.project_root          # pathlib.Path
    raw    = cfg.path("paths.raw.bball_ref", "team_stats")  # absolute Path
    state  = cfg["modeling"]["random_state"]                 # plain dict access
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def _find_project_root() -> Path:
    """Walk up from this file until we find pyproject.toml."""
    here = Path(__file__).resolve()
    for parent in here.parents:
        if (parent / "pyproject.toml").exists():
            return parent
    # Fallback: directory two levels above src/nba_predictor_v2/
    return here.parent.parent.parent


class Config:
    """Thin wrapper around a YAML config dict.

    Supports:
        cfg["section"]["key"]          — standard dict access
        cfg.section                    — attribute shortcut (top-level only)
        cfg.project_root               — pathlib.Path to project root
        cfg.path("section.subsection", "key")
                                       — resolves relative path to absolute
    """

    def __init__(self, yaml_path: Path) -> None:
        self._root = yaml_path.parent.parent  # conf/ lives one level below project root
        with yaml_path.open() as fh:
            self._data: dict[str, Any] = yaml.safe_load(fh)

    # ── Core access ──────────────────────────────────────────────────────────

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __contains__(self, key: str) -> bool:
        return key in self._data

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    def __getattr__(self, name: str) -> Any:
        # Prevent infinite recursion for private / dunder attrs
        if name.startswith("_"):
            raise AttributeError(name)
        try:
            return self._data[name]
        except KeyError:
            raise AttributeError(f"Config has no top-level key '{name}'") from None

    # ── Convenience helpers ───────────────────────────────────────────────────

    @property
    def project_root(self) -> Path:
        """Absolute path to the project root (where pyproject.toml lives)."""
        return self._root

    def path(self, dotted_section: str, key: str) -> Path:
        """Resolve a relative path string from the config to an absolute Path.

        Parameters
        ----------
        dotted_section:
            Dot-separated key path into the config dict, e.g.
            ``"paths.raw.bball_ref"`` navigates
            ``cfg["paths"]["raw"]["bball_ref"]``.
        key:
            Final key within that section whose value is the relative path
            string, e.g. ``"team_stats"``.

        Returns
        -------
        pathlib.Path
            Absolute path = project_root / config_value.

        Raises
        ------
        KeyError
            If the dotted path or key does not exist in the config.
        """
        node: Any = self._data
        for part in dotted_section.split("."):
            node = node[part]
        relative = node[key]
        return (self._root / relative).resolve()

    def __repr__(self) -> str:
        return f"Config(root={self._root}, keys={list(self._data.keys())})"


# ── Singleton ─────────────────────────────────────────────────────────────────

_project_root = _find_project_root()
_config_path = _project_root / "conf" / "config.yaml"

cfg = Config(_config_path)
