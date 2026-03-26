from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class RecommendRequest(BaseModel):
    user_id: str = Field(..., description="User identifier")
    top_k: int = Field(10, ge=1, le=100, description="Number of recommendations")
    exclude_seen: bool = Field(False, description="Exclude items the user has interacted with")


class Item(BaseModel):
    item_id: str
    score: float
    rank: int


class RecommendResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    user_id: str
    recommendations: list[Item]
    model_version: str
    latency_ms: float


class SimilarRequest(BaseModel):
    top_k: int = Field(10, ge=1, le=100)


class SimilarResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    item_id: str
    similar: list[Item]
    model_version: str
    latency_ms: float


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_version: str
    n_users: int
    n_items: int
    timestamp: datetime
