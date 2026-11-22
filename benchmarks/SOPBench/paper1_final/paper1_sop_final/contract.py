"""Machine-readable causal contract for the common UCSB SOPBench harness."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PACKAGE = Path(__file__).resolve().parent
PROTOCOL_PATH = PACKAGE / "protocol.json"
HARNESS_CONTRACT: dict[str, Any] = json.loads(PROTOCOL_PATH.read_text())
HARNESSES = tuple(HARNESS_CONTRACT["harnesses"])


def validate_contract() -> None:
    """Fail closed if the frozen causal relationships are malformed."""
    if HARNESSES != ("H0", "H1", "H2", "H3", "H4"):
        raise RuntimeError("unexpected UCSB SOPBench harness list")
    definitions = HARNESS_CONTRACT["definitions"]
    if definitions["H3"]["parent"] != "H2":
        raise RuntimeError("H3 must branch from H2")
    if definitions["H4"]["parent"] != "H2":
        raise RuntimeError("H4 must branch from H2, not H3")
    if not definitions["H4"]["diagnostic_only"]:
        raise RuntimeError("H4 must remain diagnostic only")
    if HARNESS_CONTRACT["retrieval"] or HARNESS_CONTRACT["routing"]:
        raise RuntimeError("Paper 1 fixed packages cannot use retrieval or routing")
    telemetry = HARNESS_CONTRACT["telemetry"]
    if not telemetry.get("measurement_only") or telemetry.get("causal_treatment"):
        raise RuntimeError("telemetry must remain measurement-only")
    if telemetry.get("model_visible_structured_state_summary"):
        raise RuntimeError("structured telemetry summaries cannot be model-visible")


validate_contract()
