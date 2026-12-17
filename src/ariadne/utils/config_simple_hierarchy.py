from pathlib import Path
from typing import Any, Dict

import yaml

from ariadne.utils.settings import (
    HecateSearchSettings,
    SimpleHierarchySettings,
    build_dataclass,
    serialize_dataclass,
)
from ariadne.utils.utils import get_project_root


class ConfigSimpleHierarchy:
    """Configuration for the simple vector-search + LLM hierarchy placement workflow."""

    hecate_search: HecateSearchSettings
    simple_hierarchy: SimpleHierarchySettings

    def __init__(self, filename: str = "config_condition_hierarchy_simple.yaml"):
        path = Path.cwd() / filename
        if not path.exists():
            path = get_project_root() / filename
            if not path.exists():
                raise FileNotFoundError(f"Could not find {filename} in {Path.cwd()} or project root.")
        with path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}

        self.hecate_search = build_dataclass(HecateSearchSettings, raw.get("hecate_search", {}))
        self.simple_hierarchy = build_dataclass(SimpleHierarchySettings, raw.get("simple_hierarchy", {}))
        if self.simple_hierarchy.filter is None:
            self.simple_hierarchy.filter = self.hecate_search.filter

    def to_dict(self) -> Dict[str, Any]:
        return {
            "hecate_search": serialize_dataclass(self.hecate_search),
            "simple_hierarchy": serialize_dataclass(self.simple_hierarchy),
        }
