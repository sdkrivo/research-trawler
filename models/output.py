from pydantic import BaseModel
from typing import List


class CitedClaim(BaseModel):
    claim: str
    evidence: str


class ArticleSummary(BaseModel):
    url: str
    title: str
    domain: str
    source_type: str
    summary: str
    key_points: List[str]
    relevance_score: float
    cited_claims: List[CitedClaim]


class QuestionResult(BaseModel):
    question: str
    search_terms: List[str]
    articles: List[ArticleSummary]


class ResearchOutput(BaseModel):
    input_sentence: str
    run_id: int
    model_used: str
    questions: List[QuestionResult]
    total_sources: int
    run_seconds: float
    timestamp: str
