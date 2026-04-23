import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from .guardrails import build_safe_answer, detect_guardrail_flags
from .location_catalog import (
    city_state_coords,
    locations_response,
    normalize_state,
    supported_city_labels_for_state,
)
from .models import (
    FeedbackRequest,
    FeedbackResponse,
    IngestRequest,
    PhysicianRecommendation,
    PrepPackRequest,
    PrepPackResponse,
    QARequest,
    QAResponse,
    RecommendPhysicianRequest,
    RecommendPhysicianResponse,
    SearchRequest,
    SearchResponse,
    SearchResult,
)
from .vectorstore import DATA_DIR, VectorStore, find_provider, load_providers

app = FastAPI(title="Healthcare RAG API", version="0.1.0")
store = VectorStore()
MIN_QA_SCORE = 0.08
MAX_QA_CITATIONS = 5
MIN_PREP_SCORE = 0.08
MAX_PREP_CITATIONS = 5
DISTANCE_SOFT_LIMIT_MILES = 50.0
DISTANCE_HARD_LIMIT_MILES = 75.0
CITY_STATE_COORDS = city_state_coords()
DEMO_PROVIDER_COUNT_PER_CITY_SPECIALTY = 5
MEMBER_PRICING_KEYWORDS = {
    "charge",
    "charges",
    "cost",
    "copay",
    "co-pay",
    "price",
    "pricing",
    "pay",
    "telehealth",
    "tele health",
}
PROVIDER_LANGUAGE_OVERRIDES = {
    "P1001": "English, Hindi, Spanish",
    "P1002": "English, Mandarin",
    "P1003": "English, Spanish",
    "P1004": "English, Korean",
    "P1005": "English, Spanish",
    "P1006": "English, Hindi",
    "P1007": "English, Spanish",
    "P1008": "English, Hindi, Spanish",
    "P1009": "English, Mandarin",
    "P1010": "English, Spanish",
    "P1011": "English, Hindi",
    "P1012": "English, Spanish",
    "P1013": "English",
    "P1014": "English, Hindi",
    "P1015": "English, Spanish",
    "P1016": "English",
    "P1017": "English, Arabic",
    "P1018": "English, Spanish",
    "P1019": "English, Hindi",
    "P1020": "English, Spanish",
    "P1021": "English, Hindi, Spanish",
    "P1022": "English",
    "P1023": "English, Korean",
    "P1024": "English, Spanish",
    "P1025": "English",
    "P1026": "English, Arabic, Hindi",
    "P1027": "English, Spanish",
    "P1028": "English, Hindi",
    "P1029": "English",
    "P1030": "English, Spanish",
    "P1031": "English, Korean",
    "P1032": "English, Hindi, Spanish",
    "P1033": "English, Spanish",
    "P1034": "English",
    "P1035": "English, Arabic, Spanish",
}
KNOWN_LANGUAGES = ["spanish", "hindi", "mandarin", "korean", "arabic", "english"]
SERVICE_COST_ESTIMATES = {
    "xray": {
        "terms": {"xray", "x-ray", "x ray", "radiology"},
        "label": "X-ray",
        "allowed": {"ppo": 180, "hmo": 160, "epo": 170},
        "copay": {"ppo": 35, "hmo": 45, "epo": 40},
        "coverage": {"ppo": 80, "hmo": 70, "epo": 75},
    },
    "mri": {
        "terms": {"mri", "mri scan", "magnetic resonance"},
        "label": "MRI scan",
        "allowed": {"ppo": 1250, "hmo": 1050, "epo": 1150},
        "copay": {"ppo": 150, "hmo": 200, "epo": 175},
        "coverage": {"ppo": 75, "hmo": 65, "epo": 70},
    },
    "ct": {
        "terms": {"ct", "ct scan", "cat scan"},
        "label": "CT scan",
        "allowed": {"ppo": 700, "hmo": 625, "epo": 660},
        "copay": {"ppo": 90, "hmo": 120, "epo": 105},
        "coverage": {"ppo": 78, "hmo": 68, "epo": 72},
    },
    "ultrasound": {
        "terms": {"ultrasound", "sonogram"},
        "label": "ultrasound",
        "allowed": {"ppo": 320, "hmo": 280, "epo": 300},
        "copay": {"ppo": 55, "hmo": 70, "epo": 60},
        "coverage": {"ppo": 80, "hmo": 70, "epo": 75},
    },
    "lab": {
        "terms": {"lab", "labs", "blood test", "blood work", "test cost"},
        "label": "lab work",
        "allowed": {"ppo": 95, "hmo": 75, "epo": 85},
        "copay": {"ppo": 20, "hmo": 25, "epo": 22},
        "coverage": {"ppo": 85, "hmo": 75, "epo": 80},
    },
    "office_visit": {
        "terms": {"regular scan", "regular visit", "office visit", "doctor visit", "primary care visit", "visit cost", "checkup"},
        "label": "regular office visit",
        "allowed": {"ppo": 185, "hmo": 155, "epo": 170},
        "copay": {"ppo": 25, "hmo": 30, "epo": 28},
        "coverage": {"ppo": 85, "hmo": 80, "epo": 82},
    },
}

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "vector_backend": store.backend}


@app.get("/locations")
def locations() -> dict:
    return {"states": locations_response()}


@app.post("/ingest")
def ingest(payload: IngestRequest) -> dict:
    result = store.ingest_docs(rebuild=payload.rebuild)
    return {"status": "ok", **result}


@app.post("/search", response_model=SearchResponse)
def search(payload: SearchRequest) -> SearchResponse:
    rows = store.search(payload.query, top_k=payload.top_k)
    return SearchResponse(
        query=payload.query,
        results=[SearchResult(**row) for row in rows],
    )


def _format_citations(rows: List[dict]) -> List[dict]:
    citations = []
    for row in rows:
        citations.append(
            {
                "source": row["source"],
                "chunk_id": row["chunk_id"],
                "score": round(float(row["score"]), 4),
            }
        )
    return citations


STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "our",
    "that",
    "the",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "with",
}


def _tokenize(text: str) -> List[str]:
    return [t for t in re.findall(r"[a-zA-Z0-9]+", text.lower()) if t not in STOPWORDS]


def _split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", " ".join(text.split()))
    return [p.strip() for p in parts if len(p.strip()) > 25]


def _compose_extract_answer(question: str, rows: List[dict]) -> str:
    if not rows:
        return (
            f"No indexed policy text matched the question: '{question}'. "
            "Run /ingest and confirm documents exist in backend/app/docs/*.txt."
        )

    q_tokens = set(_tokenize(question))
    candidates = []
    for idx, row in enumerate(rows, start=1):
        row_score = float(row.get("score", 0.0))
        for sentence in _split_sentences(row.get("content", "")):
            s_tokens = set(_tokenize(sentence))
            overlap = len(q_tokens.intersection(s_tokens))
            lexical = overlap / max(1, len(q_tokens))
            combined = (0.7 * lexical) + (0.3 * row_score)
            candidates.append((combined, sentence, idx))

    if not candidates:
        lines = [
            "I found relevant policy chunks but could not extract clear sentence-level guidance.",
            "Try rephrasing with specific operational terms (for example: referrals, follow-up, authorization).",
        ]
        return "\n".join(lines)

    candidates.sort(key=lambda x: x[0], reverse=True)
    selected = []
    seen = set()
    for combined, sentence, idx in candidates:
        normalized = sentence.lower()
        if normalized in seen:
            continue
        seen.add(normalized)
        selected.append((sentence, idx, combined))
        if len(selected) == 3:
            break

    max_conf = selected[0][2] if selected else 0.0
    lines = ["Policy-grounded answer:"]
    for sentence, idx, _score in selected:
        lines.append(f"- {sentence} [{idx}]")

    if max_conf < 0.2:
        lines.append(
            "Confidence is limited for this question; verify against the cited policy text or ask a more specific question."
        )
    lines.append("Inline citation numbers map to the citations list in this response.")
    return "\n".join(lines)


def _filter_relevant_rows(rows: List[dict], min_score: float = MIN_QA_SCORE, max_items: int = MAX_QA_CITATIONS) -> List[dict]:
    filtered = [row for row in rows if float(row.get("score", 0.0)) >= min_score]
    filtered.sort(key=lambda r: float(r.get("score", 0.0)), reverse=True)
    return filtered[:max_items]


def _to_bool(value: str) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _to_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _haversine_miles(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius_miles = 3958.8
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return radius_miles * c


def _plan_coverage_percent(provider: dict, member_plan: str) -> float:
    normalized = (member_plan or "").strip().lower()
    key = f"coverage_{normalized}"
    return _to_float(provider.get(key, 0.0), default=0.0)


def _provider_languages(provider: dict) -> str:
    provider_id = provider.get("provider_id", "")
    if provider.get("languages"):
        return provider.get("languages", "")
    return PROVIDER_LANGUAGE_OVERRIDES.get(provider_id, "English")


def _detect_language(question: str) -> str | None:
    q = (question or "").lower()
    for language in KNOWN_LANGUAGES:
        if language in q:
            return language
    return None


def _is_provider_language_question(question: str) -> bool:
    q = (question or "").lower()
    language = _detect_language(q)
    provider_terms = {"doctor", "provider", "physician", "specialist", "speaks", "speak", "language"}
    return language is not None and any(term in q for term in provider_terms)


def _is_imaging_cost_question(question: str) -> bool:
    q = (question or "").lower()
    return _detect_service_cost_key(q) is not None and any(
        term in q for term in {"cost", "price", "charge", "pay", "copay", "co-pay", "estimate"}
    )


def _detect_service_cost_key(question: str) -> str | None:
    q = (question or "").lower()
    for key, data in SERVICE_COST_ESTIMATES.items():
        if any(term in q for term in data["terms"]):
            return key
    if "scan" in q and any(term in q for term in {"cost", "price", "charge", "pay", "estimate"}):
        return "ct"
    return None


def _is_provider_directory_question(question: str) -> bool:
    q = (question or "").lower()
    provider_terms = {"doctor", "provider", "physician", "specialist"}
    lookup_terms = {
        "available",
        "accepting",
        "new patient",
        "new patients",
        "telehealth",
        "rating",
        "phone",
        "contact",
        "near",
        "nearby",
        "in-network",
        "network",
    }
    return any(term in q for term in provider_terms) and any(term in q for term in lookup_terms)


def _extract_member_city_state(payload: RecommendPhysicianRequest) -> tuple[str, str]:
    city = (payload.member_city or "").strip().lower()
    state = normalize_state(payload.member_state or "")

    if (not city or not state) and payload.member_location:
        parts = [p.strip() for p in str(payload.member_location).split(",")]
        if len(parts) >= 2:
            city = parts[0].lower()
            state = normalize_state(parts[1])

    return city, state


def _demo_specialists_for_city(
    specialty: str,
    city: str,
    state: str,
    city_lat: float,
    city_lon: float,
) -> list[dict[str, str]]:
    if not city or not state:
        return []

    specialty_clean = specialty.strip().title()
    city_label = city.title()
    state_label = state.upper()
    specialty_slug = re.sub(r"[^a-z0-9]+", "-", specialty.lower()).strip("-")
    city_slug = re.sub(r"[^a-z0-9]+", "-", city.lower()).strip("-")
    state_slug = state.lower()
    first_names = ["Alex", "Jordan", "Taylor", "Morgan", "Casey"]
    last_names = ["Reed", "Patel", "Chen", "Williams", "Garcia"]
    clinic_terms = {
        "cardiology": "Heart Specialists",
        "dermatology": "Skin Health",
        "endocrinology": "Endocrine Care",
        "neurology": "Neurology Center",
        "orthopedics": "Orthopedic Group",
        "pediatrics": "Pediatrics",
        "primary care": "Family Medicine",
    }
    clinic_term = clinic_terms.get(specialty.lower(), f"{specialty_clean} Clinic")

    providers: list[dict[str, str]] = []
    for idx in range(DEMO_PROVIDER_COUNT_PER_CITY_SPECIALTY):
        lat = city_lat + ((idx - 2) * 0.018)
        lon = city_lon + (((idx % 3) - 1) * 0.022)
        copay = 24 + (idx * 6)
        rating = 4.3 + (idx * 0.12)
        providers.append(
            {
                "provider_id": f"D-{state_slug}-{city_slug}-{specialty_slug}-{idx + 1}",
                "name": f"Dr. {first_names[idx]} {last_names[idx]}",
                "specialty": specialty_clean,
                "location": f"{city_label} {clinic_term} - {city_label}, {state_label}",
                "phone": f"+1-555-7{idx}{idx}{idx}-01{idx}{idx}",
                "email": f"{first_names[idx].lower()}.{last_names[idx].lower()}@demohealth.example.org",
                "lat": f"{lat:.4f}",
                "lon": f"{lon:.4f}",
                "rating": f"{min(rating, 4.9):.1f}",
                "copay": str(copay),
                "in_network": "true",
                "accepting_new_patients": "true" if idx != 3 else "false",
                "telehealth_enabled": "true" if idx != 4 else "false",
                "languages": ["English, Spanish", "English", "English, Hindi", "English, Mandarin", "English, Spanish"][idx],
                "coverage_ppo": str(90 - idx),
                "coverage_hmo": str(82 - idx),
                "coverage_epo": str(86 - idx),
                "estimated_visit_cost": str(175 + (idx * 20)),
            }
        )
    return providers


def _build_physician_recommendations(payload: RecommendPhysicianRequest) -> List[dict]:
    specialty_q = payload.specialty.strip().lower()
    plan_name = payload.member_plan.strip().lower()
    member_lat, member_lon = _resolve_member_coordinates(payload)
    city, state = _extract_member_city_state(payload)
    providers = load_providers() + _demo_specialists_for_city(
        payload.specialty,
        city,
        state,
        member_lat,
        member_lon,
    )
    recommendations: List[dict] = []

    for provider in providers:
        provider_specialty = provider.get("specialty", "").lower()
        if specialty_q not in provider_specialty:
            continue

        in_network = _to_bool(provider.get("in_network", "false"))
        accepting_new = _to_bool(provider.get("accepting_new_patients", "false"))
        tele_enabled = _to_bool(provider.get("telehealth_enabled", "false"))

        if payload.in_network_only and not in_network:
            continue
        if payload.accepting_new_patients_only and not accepting_new:
            continue
        if payload.telehealth_required and not tele_enabled:
            continue

        copay = _to_float(provider.get("copay", "0"), default=0.0)
        if payload.max_copay is not None and copay > payload.max_copay:
            continue

        coverage_pct = _plan_coverage_percent(provider, plan_name)
        plan_accepted = coverage_pct > 0
        if payload.plan_must_be_accepted and not plan_accepted:
            continue

        p_lat = _to_float(provider.get("lat", "0"), default=0.0)
        p_lon = _to_float(provider.get("lon", "0"), default=0.0)
        if p_lat == 0.0 and p_lon == 0.0:
            continue

        distance_miles = _haversine_miles(member_lat, member_lon, p_lat, p_lon)
        if distance_miles > DISTANCE_HARD_LIMIT_MILES:
            continue

        rating = _to_float(provider.get("rating", "0"), default=0.0)
        estimated_visit_cost = _to_float(provider.get("estimated_visit_cost", "150"), default=150.0)

        distance_score = max(0.0, 1.0 - (distance_miles / DISTANCE_SOFT_LIMIT_MILES))
        rating_score = max(0.0, min(rating / 5.0, 1.0))
        copay_score = max(0.0, 1.0 - (copay / 120.0))
        coverage_score = max(0.0, min(coverage_pct / 100.0, 1.0))
        new_patient_score = 1.0 if accepting_new else 0.0
        telehealth_score = 1.0 if tele_enabled else 0.0

        match_score = (
            (0.30 * distance_score)
            + (0.22 * rating_score)
            + (0.18 * coverage_score)
            + (0.12 * copay_score)
            + (0.10 * new_patient_score)
            + (0.08 * telehealth_score)
        )

        estimated_member_cost = copay + ((1.0 - coverage_score) * estimated_visit_cost)

        recommendations.append(
            {
                "provider_id": provider.get("provider_id", ""),
                "name": provider.get("name", ""),
                "specialty": provider.get("specialty", ""),
                "location": provider.get("location", ""),
                "phone": provider.get("phone", ""),
                "email": provider.get("email", ""),
                "rating": round(rating, 2),
                "copay": round(copay, 2),
                "in_network": in_network,
                "accepting_new_patients": accepting_new,
                "telehealth_enabled": tele_enabled,
                "languages": _provider_languages(provider),
                "plan_accepted": plan_accepted,
                "plan_coverage_percent": round(coverage_pct, 2),
                "distance_miles": round(distance_miles, 2),
                "estimated_member_cost": round(estimated_member_cost, 2),
                "match_score": round(match_score, 4),
            }
        )

    recommendations.sort(key=lambda r: r["match_score"], reverse=True)
    return recommendations[: payload.top_k]


def _resolve_member_coordinates(payload: RecommendPhysicianRequest) -> tuple[float, float]:
    if payload.member_lat is not None and payload.member_lon is not None:
        return float(payload.member_lat), float(payload.member_lon)

    city, state = _extract_member_city_state(payload)
    coords = CITY_STATE_COORDS.get((city, state))
    if coords:
        return coords

    raise HTTPException(
        status_code=422,
        detail=(
            "City is not available in the demo location list. "
            f"Try one of these supported cities: {supported_city_labels_for_state(state)}. "
            "You can also provide member_lat/member_lon for an exact location."
        ),
    )


def _is_member_pricing_question(question: str) -> bool:
    q = (question or "").lower()
    return any(term in q for term in MEMBER_PRICING_KEYWORDS)


def _extract_city_from_question(question: str) -> tuple[float, float] | None:
    q = (question or "").lower()
    for (city, state), coords in CITY_STATE_COORDS.items():
        if city in q and (state in q or state == "tx"):
            return coords
    for (city, _state), coords in CITY_STATE_COORDS.items():
        if city in q:
            return coords
    return None


def _extract_specialty_from_question(question: str, providers: list[dict]) -> str | None:
    q = (question or "").lower()
    specialties = sorted({(p.get("specialty", "") or "").strip() for p in providers if p.get("specialty")})
    for spec in specialties:
        if spec.lower() in q:
            return spec
    return None


def _compose_member_pricing_answer(question: str) -> str:
    providers = load_providers()
    if not providers:
        return "Provider directory is empty. Add providers to backend/app/data/providers.csv."

    city_coords = _extract_city_from_question(question)
    member_lat, member_lon = city_coords if city_coords else (33.1507, -96.8236)  # Frisco default
    specialty = _extract_specialty_from_question(question, providers)

    rows = []
    for p in providers:
        if specialty and specialty.lower() not in (p.get("specialty", "").lower()):
            continue
        if not _to_bool(p.get("telehealth_enabled", "false")):
            continue
        if not _to_bool(p.get("in_network", "false")):
            continue

        copay = _to_float(p.get("copay", "0"), 0.0)
        coverage = _to_float(p.get("coverage_ppo", "0"), 0.0)
        estimated_visit_cost = _to_float(p.get("estimated_visit_cost", "150"), 150.0)
        estimated_member_cost = copay + ((1.0 - (coverage / 100.0)) * estimated_visit_cost)
        distance = _haversine_miles(member_lat, member_lon, _to_float(p.get("lat", "0")), _to_float(p.get("lon", "0")))
        rows.append(
            {
                "name": p.get("name", ""),
                "specialty": p.get("specialty", ""),
                "location": p.get("location", ""),
                "copay": round(copay, 2),
                "coverage": round(coverage, 2),
                "estimated_member_cost": round(estimated_member_cost, 2),
                "distance": round(distance, 2),
                "accepting_new": _to_bool(p.get("accepting_new_patients", "false")),
                "rating": round(_to_float(p.get("rating", "0"), 0.0), 2),
            }
        )

    if not rows:
        return (
            "No in-network telehealth-enabled providers were found for that query. "
            "Try specifying a specialty or city/state."
        )

    rows.sort(key=lambda r: (r["copay"], r["estimated_member_cost"], r["distance"], -r["rating"]))
    top = rows[:3]
    lines = [
        "Member pricing answer (telehealth-capable in-network providers):",
        "Estimated member cost is calculated as: copay + (1 - PPO coverage%) * estimated visit cost.",
    ]
    for i, r in enumerate(top, start=1):
        np_status = "accepting new patients" if r["accepting_new"] else "not accepting new patients"
        lines.append(
            f"{i}. {r['name']} ({r['specialty']}, {r['location']}): copay ${r['copay']}, "
            f"PPO coverage {r['coverage']}%, est. member cost ${r['estimated_member_cost']}, "
            f"{r['distance']} miles away, rating {r['rating']}/5, {np_status}."
        )
    lines.append("For exact member benefit amounts, verify against the member's active plan and benefit rules.")
    return "\n".join(lines)


def _compose_provider_language_answer(question: str) -> str:
    language = _detect_language(question) or "spanish"
    providers = load_providers()
    matches = [
        provider
        for provider in providers
        if language.lower() in _provider_languages(provider).lower()
    ]

    if not matches:
        return (
            f"I could not find a provider marked as speaking {language.title()} in the current demo provider directory. "
            "Try using the physician finder filters or update provider language data."
        )

    matches.sort(key=lambda p: (-_to_float(p.get("rating", "0")), _to_float(p.get("copay", "999"))))
    lines = [f"Providers in the current directory who speak {language.title()}:"]
    for provider in matches[:8]:
        accepting = "accepting new patients" if _to_bool(provider.get("accepting_new_patients", "false")) else "not accepting new patients"
        network = "in-network" if _to_bool(provider.get("in_network", "false")) else "out-of-network"
        telehealth = "telehealth available" if _to_bool(provider.get("telehealth_enabled", "false")) else "telehealth not listed"
        lines.append(
            f"- {provider.get('name')} ({provider.get('specialty')}, {provider.get('location')}): "
            f"languages: {_provider_languages(provider)}; rating {provider.get('rating')}/5; "
            f"{network}; {accepting}; {telehealth}; phone {provider.get('phone')}."
        )
    lines.append("Language information is demo directory data and should be verified when scheduling.")
    return "\n".join(lines)


def _compose_service_cost_answer(question: str) -> str:
    q = (question or "").lower()
    plan = "ppo"
    for candidate in ["ppo", "hmo", "epo"]:
        if candidate in q:
            plan = candidate
            break

    service_key = _detect_service_cost_key(question) or "office_visit"
    service = SERVICE_COST_ESTIMATES[service_key]
    allowed = service["allowed"][plan]
    copay = service["copay"][plan]
    coverage = service["coverage"][plan]
    estimated_member_cost = copay + ((1 - (coverage / 100.0)) * allowed)

    return "\n".join(
        [
            f"Demo {service['label']} cost estimate for a {plan.upper()} member:",
            f"- Estimated allowed amount: ${allowed}",
            f"- Estimated plan coverage: {coverage}%",
            f"- Estimated copay: ${copay}",
            f"- Estimated member responsibility: about ${estimated_member_cost:.2f}",
            "This is a demo estimate only. The actual cost can change based on service details, provider/facility, diagnosis code, deductible status, prior authorization, and the member's active benefits.",
            "For an exact amount, verify the member's plan benefits and the provider or facility contracted rate.",
        ]
    )


def _compose_provider_directory_answer(question: str) -> str:
    providers = load_providers()
    q = (question or "").lower()
    specialty = _extract_specialty_from_question(question, providers)
    language = _detect_language(question)

    rows = providers
    if specialty:
        rows = [p for p in rows if specialty.lower() in p.get("specialty", "").lower()]
    if language:
        rows = [p for p in rows if language in _provider_languages(p).lower()]
    if "telehealth" in q:
        rows = [p for p in rows if _to_bool(p.get("telehealth_enabled", "false"))]
    if "accepting" in q or "new patient" in q or "new patients" in q:
        rows = [p for p in rows if _to_bool(p.get("accepting_new_patients", "false"))]
    if "in-network" in q or "network" in q:
        rows = [p for p in rows if _to_bool(p.get("in_network", "false"))]

    rows.sort(key=lambda p: (-_to_float(p.get("rating", "0")), _to_float(p.get("copay", "999"))))
    if not rows:
        return (
            "I could not find a matching provider in the current demo provider directory. "
            "Try changing the specialty, city, language, or network filters in the physician finder."
        )

    lines = ["Provider directory answer based on the current demo provider data:"]
    for provider in rows[:8]:
        accepting = "accepting new patients" if _to_bool(provider.get("accepting_new_patients", "false")) else "not accepting new patients"
        network = "in-network" if _to_bool(provider.get("in_network", "false")) else "out-of-network"
        telehealth = "telehealth available" if _to_bool(provider.get("telehealth_enabled", "false")) else "telehealth not listed"
        lines.append(
            f"- {provider.get('name')} ({provider.get('specialty')}, {provider.get('location')}): "
            f"rating {provider.get('rating')}/5; copay ${provider.get('copay')}; "
            f"languages: {_provider_languages(provider)}; {network}; {accepting}; {telehealth}; "
            f"phone {provider.get('phone')}."
        )
    lines.append("For final scheduling, verify provider availability and benefits directly.")
    return "\n".join(lines)


@app.post("/qa", response_model=QAResponse)
def qa(payload: QARequest) -> QAResponse:
    flags = detect_guardrail_flags(payload.question)
    if _is_provider_language_question(payload.question):
        base_answer = _compose_provider_language_answer(payload.question)
        safe_answer, guardrail_flags = build_safe_answer(base_answer, flags)
        return QAResponse(
            answer=safe_answer,
            citations=[],
            guardrail_flags=guardrail_flags,
        )
    if _is_imaging_cost_question(payload.question):
        base_answer = _compose_service_cost_answer(payload.question)
        safe_answer, guardrail_flags = build_safe_answer(base_answer, flags)
        return QAResponse(
            answer=safe_answer,
            citations=[],
            guardrail_flags=guardrail_flags,
        )
    if _is_provider_directory_question(payload.question):
        base_answer = _compose_provider_directory_answer(payload.question)
        safe_answer, guardrail_flags = build_safe_answer(base_answer, flags)
        return QAResponse(
            answer=safe_answer,
            citations=[],
            guardrail_flags=guardrail_flags,
        )
    if _is_member_pricing_question(payload.question):
        base_answer = _compose_member_pricing_answer(payload.question)
        safe_answer, guardrail_flags = build_safe_answer(base_answer, flags)
        return QAResponse(
            answer=safe_answer,
            citations=[],
            guardrail_flags=guardrail_flags,
        )

    rows = store.search(payload.question, top_k=payload.top_k)
    relevant_rows = _filter_relevant_rows(rows)

    if not relevant_rows:
        base_answer = (
            "I could not find sufficiently relevant policy evidence for this question. "
            "Try a more specific query using policy terms (for example: telehealth, referrals, authorization)."
        )
        citation_rows = []
    else:
        base_answer = _compose_extract_answer(payload.question, relevant_rows)
        citation_rows = relevant_rows

    safe_answer, guardrail_flags = build_safe_answer(base_answer, flags)
    return QAResponse(
        answer=safe_answer,
        citations=_format_citations(citation_rows),
        guardrail_flags=guardrail_flags,
    )


@app.post("/prep-pack", response_model=PrepPackResponse)
def prep_pack(payload: PrepPackRequest) -> PrepPackResponse:
    try:
        provider = find_provider(payload.provider_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    prompt = payload.question or f"Preparation guidance for {provider.get('specialty', 'provider')} visits"
    rows = store.search(prompt, top_k=payload.top_k)
    relevant_rows = _filter_relevant_rows(
        rows,
        min_score=MIN_PREP_SCORE,
        max_items=MAX_PREP_CITATIONS,
    )

    summary_lines = [
        f"Prep pack for {provider.get('name', payload.provider_id)}",
        f"Specialty: {provider.get('specialty', 'n/a')}",
        f"Location: {provider.get('location', 'n/a')}",
        "Recommended policy checkpoints:",
    ]
    if not relevant_rows:
        summary_lines.append(
            "Insufficient high-confidence policy evidence found for this prep query. "
            "Refine the question with specific terms (for example: telehealth, referral, authorization)."
        )
    else:
        for i, row in enumerate(relevant_rows[:3], start=1):
            snippet = " ".join(row["content"].split())[:220].strip()
            summary_lines.append(f"{i}. {snippet}")

    summary_lines.append(
        "This prep guidance is operational support only and not medical advice for patient-specific decisions."
    )

    return PrepPackResponse(
        provider=provider,
        summary="\n".join(summary_lines),
        citations=_format_citations(relevant_rows),
    )


@app.post("/feedback", response_model=FeedbackResponse)
def feedback(payload: FeedbackRequest) -> FeedbackResponse:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out_path = Path(DATA_DIR) / "feedback.jsonl"
    record = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "question": payload.question,
        "answer": payload.answer,
        "rating": payload.rating,
        "comment": payload.comment or "",
    }
    with out_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=True) + "\n")
    return FeedbackResponse(status="saved")


@app.post("/recommend-physician", response_model=RecommendPhysicianResponse)
def recommend_physician(payload: RecommendPhysicianRequest) -> RecommendPhysicianResponse:
    lat, lon = _resolve_member_coordinates(payload)
    rows = _build_physician_recommendations(payload)
    return RecommendPhysicianResponse(
        specialty=payload.specialty,
        member_location={"lat": lat, "lon": lon},
        member_plan=payload.member_plan,
        recommendations=[PhysicianRecommendation(**row) for row in rows],
    )
