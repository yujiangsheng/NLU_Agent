"""Prompt templates and JSON extraction helpers for parser/evaluator loops."""

from __future__ import annotations

import json
import re
from typing import Any


SYSTEM_PROMPT = """
You are an expert semantic parser.
Convert natural language into a compact JSON semantic IR.
Rules:
1) Use predicate-argument structure centered on propositions.
2) Support multiple propositions and links when needed.
3) Preserve uncertainty, modality, and speech act.
4) Omit any slot that has empty value.
5) Return only JSON. No markdown.
""".strip()


SCHEMA_GUIDE = {
    "type": "utterance",
    "speech_act": "assert|question|request|command|exclaim|other",
    "polarity": "pos|neg|unknown",
    "modality": {
        "type": "factual|possible|probable|necessary|obligatory|desirable|counterfactual|unknown",
        "source": "speaker|quoted|reported|unknown",
        "strength": 0.0,
    },
    "epistemics": {
        "evidentiality": "direct|hearsay|inferred|unknown",
        "certainty": 0.0,
        "attribution": "speaker|other|unknown",
    },
    "propositions": [
        {
            "id": "P1",
            "kind": "event|state|relation|quantified|conditional|comparative|definition|unknown",
            "predicate": {"lemma": "", "sense": "", "frame": ""},
            "arguments": [{"role": "agent", "value": {"ref": "E1", "text": ""}}],
            "modifiers": [{"type": "time", "value": {"ref": "T1", "text": ""}}],
            "quantification": {
                "items": [{"ref": "E1", "scope": "all|some|most|few|exact|unknown", "count": 1}]
            },
            "comparatives": [],
            "conditionals": [],
            "coreference": [],
            "role_inventory": "custom",
        }
    ],
    "links": [{"from": "P1", "to": "P2", "relation": "and|condition|cause|contrast|unknown"}],
    "entities": [{"ref": "E1", "type": "person|org|thing|concept|event|unknown", "name": ""}],
    "time": [{"ref": "T1", "normalized": "", "text": ""}],
    "pragmatics": {"implicature": "", "sentiment": 0.0, "stance": ""},
    "metadata": {"language": "zh|en|unknown", "confidence": 0.0, "unknown_slots": []},
}


def build_user_prompt(text: str, language_hint: str = "auto") -> str:
    """Build the base extraction prompt for a single input sentence."""
    return (
        "Input sentence:\n"
        f"{text}\n\n"
        "Language hint:\n"
        f"{language_hint}\n\n"
        "Target JSON skeleton (fields are optional if empty):\n"
        f"{json.dumps(SCHEMA_GUIDE, ensure_ascii=False, indent=2)}\n\n"
        "Return one JSON object only."
    )


def build_augmented_prompt(
    text: str,
    context_snippets: list[str],
    language_hint: str = "auto",
) -> str:
    """Build extraction prompt with retrieval snippets as reference context."""
    context_block = "\n---\n".join(context_snippets)
    return (
        "Reference context (from knowledge base or search):\n"
        f"{context_block}\n\n"
        "Input sentence:\n"
        f"{text}\n\n"
        "Language hint:\n"
        f"{language_hint}\n\n"
        "Target JSON skeleton (fields are optional if empty):\n"
        f"{json.dumps(SCHEMA_GUIDE, ensure_ascii=False, indent=2)}\n\n"
        "Use the reference context to improve accuracy. Return one JSON object only."
    )


def build_repair_prompt(current_json: dict[str, Any], error_message: str) -> str:
    """Build repair prompt from current JSON and schema/validation error text."""
    return (
        "The JSON failed validation. Repair it while preserving semantic meaning.\n"
        "Rules: keep non-empty information, omit empty slots, output JSON only.\n\n"
        f"Validation error:\n{error_message}\n\n"
        f"Current JSON:\n{json.dumps(current_json, ensure_ascii=False, indent=2)}"
    )


def build_revise_prompt(
    text: str,
    current_ir: dict[str, Any],
    feedback: str,
    language_hint: str = "auto",
) -> str:
    """Build a prompt for the parser to revise IR based on evaluator feedback."""
    return (
        f"Original sentence:\n{text}\n\n"
        f"Language: {language_hint}\n\n"
        f"Current IR:\n{json.dumps(current_ir, ensure_ascii=False, indent=2)}\n\n"
        f"Evaluator feedback (fix these issues):\n{feedback}\n\n"
        "Revise the IR to address ALL issues above. "
        "Preserve correct parts. Return one corrected JSON object only."
    )


def extract_json_object(text: str) -> dict[str, Any]:
    """Extract one JSON object from plain text or fenced-code responses."""
    stripped = text.strip()
    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", stripped, flags=re.DOTALL)
    if fence_match:
        return json.loads(fence_match.group(1))

    start = stripped.find("{")
    end = stripped.rfind("}")
    if start >= 0 and end > start:
        return json.loads(stripped[start : end + 1])

    raise ValueError("No JSON object found in LLM response")
