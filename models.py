"""Pydantic schemas for CrewAI structured task outputs."""

from __future__ import annotations

from pydantic import BaseModel, Field


class CleanedLine(BaseModel):
    line_index: int = Field(ge=0)
    original_description: str
    cleaned_description: str


class CleaningOutput(BaseModel):
    items: list[CleanedLine]


class ClarityLine(BaseModel):
    line_index: int = Field(ge=0)
    merchant: str
    location_city: str | None = None
    location_state: str | None = None
    merchant_details: str = ""
    merchant_category_hint: str | None = None


class ClarityOutput(BaseModel):
    items: list[ClarityLine]


class CategoryLine(BaseModel):
    line_index: int = Field(ge=0)
    category: str
    subcategory: str | None = None
    rationale: str = ""


class CategoryOutput(BaseModel):
    items: list[CategoryLine]
