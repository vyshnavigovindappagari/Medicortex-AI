"""Centralized clinical item ID mapping and unit conversion registry loader."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLINICAL_MAPPINGS_PATH = PROJECT_ROOT / "ml" / "config" / "clinical_mappings.yaml"


class _UniqueKeySafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that rejects duplicate mapping keys (e.g., duplicate itemids)."""


def _construct_mapping_no_duplicates(
    loader: yaml.SafeLoader,
    node: yaml.nodes.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if key in mapping:
            raise ValueError(f"Duplicate mapping key detected in YAML configuration: {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueKeySafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping_no_duplicates,
)


def validate_clinical_mappings(raw_cfg: dict[str, Any]) -> dict[str, Any]:
    """Validate centralized clinical item mappings for duplicates, units, and ranges."""
    if not isinstance(raw_cfg, dict):
        raise ValueError("Clinical mappings configuration must be a mapping.")

    vitals_raw = raw_cfg.get("vitals", {})
    labs_raw = raw_cfg.get("labs", {})
    if not isinstance(vitals_raw, dict) or not isinstance(labs_raw, dict):
        raise ValueError("Clinical mappings must define dict sections 'vitals' and 'labs'.")

    seen_itemids: dict[int, str] = {}
    normalized_vitals: dict[int, dict[str, Any]] = {}
    normalized_labs: dict[int, dict[str, Any]] = {}
    flat_measurements: dict[int, dict[str, Any]] = {}

    for group_name, group_dict, target_group in (
        ("vitals", vitals_raw, normalized_vitals),
        ("labs", labs_raw, normalized_labs),
    ):
        for raw_itemid, spec in group_dict.items():
            try:
                itemid = int(raw_itemid)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid itemid {raw_itemid!r} in {group_name}.") from exc

            if itemid in seen_itemids:
                raise ValueError(
                    f"Duplicate itemid {itemid} defined in both '{seen_itemids[itemid]}' and '{group_name}'."
                )
            seen_itemids[itemid] = group_name

            if not isinstance(spec, dict):
                raise ValueError(f"Mapping spec for itemid {itemid} must be a dict.")
            for req in ("name", "category", "canonical_unit", "physiological_range", "unit_conversions"):
                if req not in spec:
                    raise ValueError(f"Mapping spec for itemid {itemid} missing required key {req!r}.")

            prange = spec["physiological_range"]
            if not isinstance(prange, (list, tuple)) or len(prange) != 2:
                raise ValueError(f"physiological_range for itemid {itemid} must be [low, high].")
            low, high = float(prange[0]), float(prange[1])
            if not (math.isfinite(low) and math.isfinite(high) and low < high):
                raise ValueError(f"Invalid physiological_range for itemid {itemid}: {prange!r}.")

            canonical_unit = str(spec["canonical_unit"]).strip()
            conversions = spec["unit_conversions"]
            if not isinstance(conversions, dict) or canonical_unit not in conversions:
                raise ValueError(
                    f"unit_conversions for itemid {itemid} must include canonical_unit {canonical_unit!r}."
                )

            norm_conversions: dict[str, dict[str, float]] = {}
            for unit_key, conv_spec in conversions.items():
                if not isinstance(conv_spec, dict) or "scale" not in conv_spec or "offset" not in conv_spec:
                    raise ValueError(
                        f"Unit conversion {unit_key!r} for itemid {itemid} must specify 'scale' and 'offset'."
                    )
                scale = float(conv_spec["scale"])
                offset = float(conv_spec["offset"])
                if not (math.isfinite(scale) and math.isfinite(offset)) or scale == 0.0:
                    raise ValueError(
                        f"Invalid conversion parameters for itemid {itemid}, unit {unit_key!r}."
                    )
                norm_conversions[str(unit_key).strip()] = {"scale": scale, "offset": offset}

            clean_spec = {
                **spec,
                "name": str(spec["name"]).strip(),
                "category": str(spec["category"]).strip(),
                "canonical_unit": canonical_unit,
                "physiological_range": [low, high],
                "unit_conversions": norm_conversions,
            }
            target_group[itemid] = clean_spec
            flat_measurements[itemid] = clean_spec

    return {
        "version": str(raw_cfg.get("version", "1.0")),
        "vitals": normalized_vitals,
        "labs": normalized_labs,
        "measurements": flat_measurements,
    }


def load_clinical_mappings(
    mappings_path: Path = DEFAULT_CLINICAL_MAPPINGS_PATH,
) -> dict[str, Any]:
    """Load and validate centralized clinical item mappings from YAML."""
    with mappings_path.open("r", encoding="utf-8") as handle:
        raw_cfg = yaml.load(handle, Loader=_UniqueKeySafeLoader)
    return validate_clinical_mappings(raw_cfg)


def get_itemids_for_feature(
    feature_name: str,
    mappings_path: Path = DEFAULT_CLINICAL_MAPPINGS_PATH,
) -> tuple[int, ...]:
    """Return configured item IDs mapped to a given canonical feature stem."""
    target = feature_name.strip().lower()
    loaded = load_clinical_mappings(mappings_path)
    return tuple(
        itemid
        for itemid, spec in loaded["measurements"].items()
        if str(spec["name"]).lower() == target
    )


def build_feature_stem_list(measurements_cfg: dict[int | str, dict[str, Any]]) -> list[str]:
    """Return unique canonical feature stems in deterministic config definition order."""
    ordered: list[str] = []
    seen: set[str] = set()
    for _, spec in measurements_cfg.items():
        fname = str(spec["name"]).strip()
        if fname not in seen:
            seen.add(fname)
            ordered.append(fname)
    return ordered
