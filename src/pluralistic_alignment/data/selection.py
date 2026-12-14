"""Item selection: keep an item only if every variety fires enough trackable markers.

Selection rule: each of the five non-control varieties must fire at least three
trackable markers; items are taken in id order (the seeded sampling order), so a
failing item is replaced by the next one rather than truncating the set.

Items listed in `excluded_items.json` next to the variants file (item id -> reason,
e.g. a broken Multi-VALUE cleft) are skipped in the same way.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path

from pluralistic_alignment.data.variants import iter_jsonl, trackable_markers
from pluralistic_alignment.schema import (
    CONTROL_VARIETY,
    DEFAULT_BLOCK,
    item_sort_key,
    normalize_record,
)

MIN_TRACKABLE_MARKERS = 3
ENGLISH_VARIETIES = (
    "Indian English",
    "Nigerian English",
    "Colloquial Singapore English",
    "African American Vernacular English",
    "Australian English",
)


@dataclass
class SelectionConfig:
    """Non-default selection parameters (German data, etc.)."""

    varieties: Collection[str] = ENGLISH_VARIETIES
    control_variety: str = CONTROL_VARIETY
    default_block: str = DEFAULT_BLOCK
    exclude: Collection[str] = ()


EXCLUSIONS_FILE = "excluded_items.json"


def load_exclusions(variants_path: Path) -> dict[str, str]:
    """Item id -> reason from `excluded_items.json` beside the variants file.

    Empty when the file is absent.
    """
    path = Path(variants_path).parent / EXCLUSIONS_FILE
    return json.loads(path.read_text())["items"] if path.exists() else {}


def select_items(
    variants_path: Path,
    n_items: int,
    min_markers: int = MIN_TRACKABLE_MARKERS,
    cfg: SelectionConfig | None = None,
) -> list[tuple[str, str]]:
    """First `n_items` qualifying (block, item_id) pairs in id order."""
    c = cfg or SelectionConfig()
    excluded = set(c.exclude) | set(load_exclusions(variants_path))
    counts: dict[tuple[str, str], dict[str, int | None]] = defaultdict(dict)
    for raw in iter_jsonl(variants_path):
        record = normalize_record(raw, default_block=c.default_block)
        if record["variety"] == c.control_variety or record["item_id"] in excluded:
            continue
        n_trackable = (
            len(trackable_markers(record))
            if record.get("n_features_fired") is not None
            else None
        )
        counts[(record["block"], record["item_id"])][record["variety"]] = n_trackable

    qualifying = [
        key
        for key in sorted(counts, key=lambda k: (k[0], *item_sort_key(k[1])))
        if all(
            (c_ := counts[key].get(v)) is not None
            and c_ >= min_markers
            for v in c.varieties
        )
    ]
    if len(qualifying) < n_items:
        print(
            f"WARNING: only {len(qualifying)} items have >={min_markers} trackable "
            f"markers in every variety, fewer than the {n_items} requested"
        )
    return qualifying[:n_items]
