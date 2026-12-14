"""The GUI's map of geolocations: the backend's side.

``GeolocationAPI`` is a part of ``GUIBackend``. ``get_geolocations(label)``
gives a point for each Geolocation of that label on the loaded pages, for the
map that displays/geolocation.js draws. Pages are read again only when their
results file changes, so moving from page to page stays quick.
"""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from pydantic import ValidationError

from collectra.types.geolocation import Geolocation
from collectra.utils import load_class_from_string

__all__ = ["GeolocationAPI", "TILES_VARIABLE", "ATTRIBUTION_VARIABLE"]

# A tile server of one's own (an institution's), set as an environment
# variable in Settings: its URL template and the attribution it asks for.
TILES_VARIABLE = "COLLECTRA_MAP_TILES"
ATTRIBUTION_VARIABLE = "COLLECTRA_MAP_ATTRIBUTION"

_LOADER = getattr(yaml, "CSafeLoader", yaml.SafeLoader)


def _is_geolocation(entry) -> bool:
    if not isinstance(entry, dict) or "type" not in entry:
        return False
    try:
        cls_ = load_class_from_string(str(entry["type"]))
    except Exception:
        return False
    return isinstance(cls_, type) and issubclass(cls_, Geolocation)


class GeolocationAPI:
    """The map's side of ``GUIBackend``."""

    _collectra_folders: list[dict]

    def get_geolocation_labels(self) -> dict:
        """The pipeline's Geolocation artefacts, in the order it makes them,
        for the Map tab to choose from."""
        from collectra.types.base import ArtefactNode

        labels = []
        try:
            self._pipeline._ensure_workflow_connected()  # builds the nodes
            manager = self._pipeline.node_manager
            for name in manager.get_node_names():
                node = manager.resolve_node(name)
                if isinstance(node, ArtefactNode) and any(
                    isinstance(type_, type) and issubclass(type_, Geolocation)
                    for type_ in node.types
                ):
                    labels.append(name)
        except Exception:
            labels = []
        ranks = self._pipeline_label_ranks()
        labels.sort(key=lambda label: ranks.get(label, len(ranks)))
        return {"success": True, "labels": labels}

    def _results(self, path: Path) -> dict | None:
        """A page's results, read again only if the file has changed."""
        cache = self.__dict__.setdefault("_geolocation_cache", {})
        try:
            stat = path.stat()
        except OSError:
            return None
        stamp = (stat.st_mtime_ns, stat.st_size)
        kept = cache.get(path)
        if kept is not None and kept[0] == stamp:
            return kept[1]
        try:
            with open(path, encoding="utf-8") as stream:
                data = yaml.load(stream, Loader=_LOADER)
        except (OSError, yaml.YAMLError):
            data = None
        data = data if isinstance(data, dict) else None
        cache[path] = (stamp, data)
        return data

    def get_geolocations(self, label: str) -> dict:
        """A point for each valid Geolocation labelled ``label`` on the loaded
        pages, with the page's index in the window's list; how many pages
        there are, and how many have one; and the tile server set, if any."""
        points = []
        pages = set()
        for index, folder in enumerate(self._collectra_folders):
            page = Path(folder["path"])
            data = self._results(Path(folder.get("yaml_path") or page / "results.yaml"))
            entries = (data or {}).get(label)
            for entry in entries if isinstance(entries, list) else [entries]:
                if not _is_geolocation(entry):
                    continue
                fields = {
                    k: v for k, v in entry.items() if k in Geolocation.model_fields
                }
                try:
                    found = Geolocation(**{**fields, "name": label})
                except ValidationError:
                    continue
                pages.add(index)
                points.append(
                    {
                        "index": index,
                        "page": folder["name"],
                        "path": str(page),
                        "id": found.id,
                        "latitude": found.latitude,
                        "longitude": found.longitude,
                        "uncertainty_m": found.uncertainty_m,
                        "verbatim": found.verbatim,
                        "method": found.method,
                        "datum": found.datum,
                        "coordinate_review_status": found.coordinate_review_status,
                        "coordinate_review_reason": found.coordinate_review_reason,
                        "coordinate_candidates": [
                            c.model_dump() for c in found.coordinate_candidates
                        ],
                    }
                )
        url = os.environ.get(TILES_VARIABLE, "").strip()
        return {
            "success": True,
            "label": label,
            "total": len(self._collectra_folders),
            "pages": len(pages),
            "points": points,
            "tiles": (
                {"url": url, "attribution": os.environ.get(ATTRIBUTION_VARIABLE, "")}
                if url
                else None
            ),
        }
