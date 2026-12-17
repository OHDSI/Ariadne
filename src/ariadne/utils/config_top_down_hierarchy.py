from pathlib import Path
from typing import Any, Dict

import yaml

from ariadne.utils.settings import TopDownHierarchySettings, build_dataclass, serialize_dataclass
from ariadne.utils.utils import get_project_root


class ConfigTopDownHierarchy:
    """Configuration for the top-down decision-model hierarchy placement workflow."""

    top_down_hierarchy: TopDownHierarchySettings

    def __init__(self, filename: str = "config_condition_hierarchy_top_down.yaml"):
        path = Path.cwd() / filename
        if not path.exists():
            path = get_project_root() / filename
            if not path.exists():
                raise FileNotFoundError(f"Could not find {filename} in {Path.cwd()} or project root.")
        with path.open("r", encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}

        self.top_down_hierarchy = build_dataclass(TopDownHierarchySettings, raw.get("top_down_hierarchy", {}))

    def to_dict(self) -> Dict[str, Any]:
        return {"top_down_hierarchy": serialize_dataclass(self.top_down_hierarchy)}
