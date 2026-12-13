"""Structured output the extractor returns."""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

Relation = Literal["subsidiary", "step_down_subsidiary", "associate", "joint_venture"]


class Entity(BaseModel):
    name: str = Field(description="Full legal name of the related company, exactly as written in the report")
    relation: Relation = Field(description="How the entity relates to the reporting company")
    country: Optional[str] = Field(default=None, description="Country of incorporation, if stated")
    ownership_pct: Optional[float] = Field(default=None, description="Percentage held by the group, 0-100, if stated")
    page: Optional[int] = Field(default=None, description="Page number of the context chunk the entity was found in")
    verified: bool = Field(default=False, description="Set by post-processing: name found in the cited page text")
    method: str = Field(default="rag", description="rag or baseline")


class ExtractionResult(BaseModel):
    entities: list[Entity] = Field(default_factory=list)
