"""Semantic IR normalization, compaction, JSON IO and schema validation."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any


DEFAULT_MODALITY = {
    "type": "unknown",
    "source": "unknown",
    "strength": 0.0,
}

DEFAULT_EPISTEMICS = {
    "evidentiality": "unknown",
    "certainty": 0.0,
    "attribution": "unknown",
}


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _default_ref_text(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        result = dict(value)
        result.setdefault("text", "")
        return result
    if value is None:
        return {"text": ""}
    return {"text": str(value)}


def _normalize_argument(argument: dict[str, Any]) -> dict[str, Any]:
    result = dict(argument)
    result["role"] = str(result.get("role", "unknown"))
    result["value"] = _default_ref_text(result.get("value"))
    return result


def _normalize_modifier(modifier: dict[str, Any]) -> dict[str, Any]:
    result = dict(modifier)
    result["type"] = str(result.get("type", "other"))
    result["value"] = _default_ref_text(result.get("value"))
    return result


def _normalize_quantification(quantification: Any) -> dict[str, Any]:
    if not isinstance(quantification, dict):
        return {"items": []}

    items = []
    for item in _as_list(quantification.get("items")):
        if not isinstance(item, dict):
            continue
        normalized = {
            "ref": str(item.get("ref", "")),
            "scope": item.get("scope", "unknown"),
            "count": item.get("count", None),
        }
        items.append(normalized)
    return {"items": items}


def _normalize_proposition(prop: dict[str, Any], index: int) -> dict[str, Any]:
    result = dict(prop)

    result.setdefault("id", f"P{index + 1}")
    result.setdefault("kind", "unknown")

    predicate = result.get("predicate")
    if not isinstance(predicate, dict):
        predicate = {"lemma": str(predicate or "")}
    predicate.setdefault("lemma", "")
    if "sense" in predicate and predicate["sense"] is None:
        predicate.pop("sense")
    if "frame" in predicate and predicate["frame"] is None:
        predicate.pop("frame")
    result["predicate"] = predicate

    args = []
    for arg in _as_list(result.get("arguments")):
        if not isinstance(arg, dict):
            continue
        args.append(_normalize_argument(arg))
    result["arguments"] = args

    modifiers = []
    for mod in _as_list(result.get("modifiers")):
        if not isinstance(mod, dict):
            continue
        modifiers.append(_normalize_modifier(mod))
    result["modifiers"] = modifiers

    result["quantification"] = _normalize_quantification(result.get("quantification"))

    for key in ("comparatives", "conditionals", "coreference"):
        result[key] = [c for c in _as_list(result.get(key)) if isinstance(c, dict)]

    result.setdefault("role_inventory", "unknown")
    return result


def _normalize_entities(entities: Any) -> list[dict[str, Any]]:
    normalized = []
    for entity in _as_list(entities):
        if not isinstance(entity, dict):
            continue
        item = dict(entity)
        item.setdefault("ref", "")
        item.setdefault("type", "unknown")
        item.setdefault("name", "")
        attributes = item.get("attributes")
        item["attributes"] = attributes if isinstance(attributes, list) else []
        normalized.append(item)
    return normalized


def _normalize_time_items(time_items: Any) -> list[dict[str, Any]]:
    normalized = []
    for item in _as_list(time_items):
        if not isinstance(item, dict):
            continue
        time_obj = dict(item)
        time_obj.setdefault("ref", "")
        time_obj.setdefault("text", "")
        normalized.append(time_obj)
    return normalized


def _is_empty_value(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    if isinstance(value, (list, tuple, set, dict)):
        return len(value) == 0
    return False


def compact_payload(payload: Any) -> Any:
    """Recursively remove empty values from dict/list payloads."""
    if isinstance(payload, dict):
        compacted: dict[str, Any] = {}
        for key, value in payload.items():
            normalized = compact_payload(value)
            if _is_empty_value(normalized):
                continue
            compacted[key] = normalized
        return compacted

    if isinstance(payload, list):
        compacted_list = [compact_payload(item) for item in payload]
        return [item for item in compacted_list if not _is_empty_value(item)]

    return payload


def normalize_utterance(payload: dict[str, Any], omit_empty_slots: bool = False) -> dict[str, Any]:
    """Normalize one utterance-like dict into canonical schema-compatible shape."""
    data = copy.deepcopy(payload)

    result: dict[str, Any] = {
        "type": "utterance",
        "speech_act": data.get("speech_act", "other"),
        "polarity": data.get("polarity", "unknown"),
    }

    if "utterance_id" in data:
        result["utterance_id"] = data["utterance_id"]
    if "text" in data:
        result["text"] = data["text"]

    modality = data.get("modality")
    if not isinstance(modality, dict):
        modality = {}
    result["modality"] = {
        "type": modality.get("type", DEFAULT_MODALITY["type"]),
        "source": modality.get("source", DEFAULT_MODALITY["source"]),
        "strength": float(modality.get("strength", DEFAULT_MODALITY["strength"])),
    }

    epistemics = data.get("epistemics")
    if isinstance(epistemics, dict):
        result["epistemics"] = {
            "evidentiality": epistemics.get(
                "evidentiality", DEFAULT_EPISTEMICS["evidentiality"]
            ),
            "certainty": float(epistemics.get("certainty", DEFAULT_EPISTEMICS["certainty"])),
            "attribution": epistemics.get(
                "attribution", DEFAULT_EPISTEMICS["attribution"]
            ),
        }
    else:
        result["epistemics"] = dict(DEFAULT_EPISTEMICS)

    if "propositions" in data:
        propositions_input = data["propositions"]
    elif "proposition" in data:
        propositions_input = data["proposition"]
    else:
        propositions_input = []

    propositions = []
    for i, proposition in enumerate(_as_list(propositions_input)):
        if not isinstance(proposition, dict):
            continue
        propositions.append(_normalize_proposition(proposition, i))

    if not propositions:
        propositions = [
            _normalize_proposition(
                {
                    "kind": "unknown",
                    "predicate": {"lemma": ""},
                    "arguments": [],
                },
                0,
            )
        ]

    result["propositions"] = propositions
    result["links"] = [link for link in _as_list(data.get("links")) if isinstance(link, dict)]
    result["entities"] = _normalize_entities(data.get("entities"))
    result["time"] = _normalize_time_items(data.get("time"))

    if isinstance(data.get("pragmatics"), dict):
        result["pragmatics"] = data["pragmatics"]
    if isinstance(data.get("embedding"), dict):
        result["embedding"] = data["embedding"]

    metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    result["metadata"] = {
        "language": metadata.get("language", "unknown"),
        "confidence": float(metadata.get("confidence", 0.0)),
        "unknown_slots": _as_list(metadata.get("unknown_slots")),
    }
    if "created_at" in metadata:
        result["metadata"]["created_at"] = metadata["created_at"]

    if omit_empty_slots:
        result = compact_payload(result)

    return result


def normalize_document(payload: Any, omit_empty_slots: bool = False) -> Any:
    """Normalize a dict or list[dict] input document."""
    if isinstance(payload, list):
        return [
            normalize_utterance(item, omit_empty_slots=omit_empty_slots)
            for item in payload
            if isinstance(item, dict)
        ]
    if isinstance(payload, dict):
        return normalize_utterance(payload, omit_empty_slots=omit_empty_slots)
    raise TypeError("payload must be dict or list[dict]")


def load_json(path: str | Path) -> Any:
    """Load UTF-8 JSON file from disk."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def dump_json(path: str | Path, payload: Any) -> None:
    """Write JSON payload to disk with UTF-8 and trailing newline."""
    Path(path).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def validate_with_schema(instance: Any, schema_path: str | Path) -> None:
    """Validate payload against Draft 2020-12 schema; raise first error only."""
    try:
        import jsonschema
    except ImportError as exc:
        raise RuntimeError(
            "jsonschema is required for validation. Install with: pip install jsonschema"
        ) from exc

    schema = load_json(schema_path)
    validator = jsonschema.Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(instance), key=lambda e: list(e.path))
    if errors:
        first = errors[0]
        path = "/".join(str(p) for p in first.path)
        raise ValueError(f"Schema validation failed at '{path}': {first.message}")
