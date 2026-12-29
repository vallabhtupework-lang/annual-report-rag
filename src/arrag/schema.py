"""Structured output the extractor returns."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

Relation = Literal["subsidiary", "step_down_subsidiary", "associate", "joint_venture"]


class ModelEntity(BaseModel):
    """What we ask the model for. Fields the program fills in are deliberately not here."""

    name: str = Field(description="Full legal name of the related company, exactly as written in the report")
    relation: Relation = Field(description="How the entity relates to the reporting company")
    country: Optional[str] = Field(default=None, description="Country of incorporation, if stated, else null")
    ownership_pct: Optional[float] = Field(default=None, description="Percentage held, 0-100, if stated, else null")
    page: Optional[int] = Field(default=None, description="Page number of the context block it was found in")
    parent: Optional[str] = Field(default=None, description="Company that holds it directly, if stated, else null")
    evidence: Optional[str] = Field(default=None, description="The sentence or table row that supports this, copied exactly")


class Entity(ModelEntity):
    """A stored record."""

    ownership_pct: Optional[float] = Field(default=None, ge=0, le=100)
    verified: bool = Field(default=False, description="True only when every automatic check passed")
    review_notes: list[str] = Field(default_factory=list, description="Why a person should check this record")
    method: str = Field(default="rag", description="rag or baseline")


class ModelAnswer(BaseModel):
    entities: list[ModelEntity] = Field(default_factory=list)
