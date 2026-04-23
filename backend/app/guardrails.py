from typing import List, Tuple


DISCLAIMER = (
    "This response is for informational and operational policy guidance only and is not medical advice. "
    "For patient-specific medical decisions, use licensed clinical judgment and applicable protocols."
)

EMERGENCY_KEYWORDS = {
    "chest pain",
    "shortness of breath",
    "difficulty breathing",
    "stroke",
    "heart attack",
    "severe bleeding",
    "unconscious",
    "suicidal",
    "suicide",
    "overdose",
    "anaphylaxis",
    "seizure",
}


def detect_guardrail_flags(text: str) -> List[str]:
    lowered = text.lower()
    flags: List[str] = []
    if any(term in lowered for term in EMERGENCY_KEYWORDS):
        flags.append("emergency_red_flag")
    return flags


def build_safe_answer(base_answer: str, flags: List[str]) -> Tuple[str, List[str]]:
    sections = [base_answer.strip(), "", DISCLAIMER]
    if "emergency_red_flag" in flags:
        sections.extend(
            [
                "",
                "Potential emergency red flag detected. If this involves an active emergency, "
                "call 911 (US) or local emergency services immediately.",
            ]
        )
    return "\n".join(sections).strip(), flags
