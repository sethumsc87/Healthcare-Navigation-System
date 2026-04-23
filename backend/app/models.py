from typing import List, Optional

from pydantic import BaseModel, Field


class IngestRequest(BaseModel):
    rebuild: bool = Field(default=False, description="If true, rebuild collection from scratch.")


class SearchRequest(BaseModel):
    query: str
    top_k: int = Field(default=5, ge=1, le=20)


class Citation(BaseModel):
    source: str
    chunk_id: str
    score: float


class SearchResult(BaseModel):
    chunk_id: str
    content: str
    source: str
    score: float


class SearchResponse(BaseModel):
    query: str
    results: List[SearchResult]


class QARequest(BaseModel):
    question: str
    top_k: int = Field(default=5, ge=1, le=20)


class QAResponse(BaseModel):
    answer: str
    citations: List[Citation]
    guardrail_flags: List[str]


class PrepPackRequest(BaseModel):
    provider_id: str
    question: Optional[str] = ""
    top_k: int = Field(default=5, ge=1, le=20)


class PrepPackResponse(BaseModel):
    provider: dict
    summary: str
    citations: List[Citation]


class FeedbackRequest(BaseModel):
    question: str
    answer: str
    rating: int = Field(ge=-1, le=1, description="-1=bad, 0=neutral, 1=good")
    comment: Optional[str] = ""


class FeedbackResponse(BaseModel):
    status: str


class RecommendPhysicianRequest(BaseModel):
    specialty: str
    member_lat: Optional[float] = None
    member_lon: Optional[float] = None
    member_city: Optional[str] = ""
    member_state: Optional[str] = ""
    member_location: Optional[str] = ""
    member_plan: str = Field(default="ppo", description="Plan type, for example: ppo/hmo/epo")
    top_k: int = Field(default=5, ge=1, le=20)
    max_copay: Optional[float] = Field(default=None, ge=0)
    in_network_only: bool = True
    accepting_new_patients_only: bool = False
    telehealth_required: bool = False
    plan_must_be_accepted: bool = True


class PhysicianRecommendation(BaseModel):
    provider_id: str
    name: str
    specialty: str
    location: str
    phone: str
    email: str
    rating: float
    copay: float
    in_network: bool
    accepting_new_patients: bool
    telehealth_enabled: bool
    languages: str = ""
    plan_accepted: bool
    plan_coverage_percent: float
    distance_miles: float
    estimated_member_cost: float
    match_score: float


class RecommendPhysicianResponse(BaseModel):
    specialty: str
    member_location: dict
    member_plan: str
    recommendations: List[PhysicianRecommendation]
