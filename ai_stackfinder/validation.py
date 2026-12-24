"""Optional, strict validation for imports. Reading a bundled snapshot needs no extras."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .formats import read_json, unique_fields

AREAS = json.loads((Path(__file__).parent / "resources/areas.json").read_text(encoding="utf-8"))
Text = Annotated[str, Field(min_length=1, pattern=r"\S")]
URL = Annotated[str, Field(pattern=r"^https://[a-zA-Z0-9._-]+(?:/[^\s<>]*)?$")]
Identifier = Annotated[str, Field(pattern=r"^[a-z]+:[A-Za-z0-9._-]+$", max_length=180)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class Evidence(StrictModel):
    source: URL
    checked: str = Field(pattern=r"^\d{4}-\d{2}-\d{2}$", json_schema_extra={"format": "date"})
    conditions: Text
    limitations: Text

    @model_validator(mode="after")
    def check_date(self):
        day = date.fromisoformat(self.checked)
        if day.isoformat() != self.checked or day > date.today():
            raise ValueError("Expected a past or current date YYYY-MM-DD")
        return self


class Relation(StrictModel):
    target: Identifier
    kind: Literal["sdk", "substitute", "declared", "tested", "co_use"]
    source: URL
    version: Text | None = None
    target_version: Text | None = None
    test: Text | None = None

    @model_validator(mode="after")
    def test_evidence(self):
        if self.kind == "tested" and not (self.test and self.version and self.target_version):
            raise ValueError("A successful test requires both versions and reproduction steps")
        return self


class Card(StrictModel):
    model_config = ConfigDict(
        json_schema_extra={
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "title": "AI StackFinder card v1",
            "allOf": [
                {
                    "if": {
                        "properties": {"cost": {"enum": ["paid", "free"]}},
                        "required": ["cost"],
                    },
                    "then": {
                        "required": ["evidence"],
                        "properties": {"evidence": {"type": "object"}},
                    },
                },
                {
                    "if": {"properties": {"id": {"pattern": "^private:"}}},
                    "else": {"required": ["url"], "properties": {"url": {"type": "string"}}},
                },
                {
                    "if": {"properties": {"mode": {"const": "cloud"}}, "required": ["mode"]},
                    "then": {"properties": {"offline": {"not": {"const": True}}}},
                },
            ],
        }
    )
    id: Identifier
    name: Text
    summary: Text
    version: Text | None = None
    ecosystem: Text | None = None
    relations: list[Relation] = []
    popularity: int | None = Field(default=None, ge=0)
    cpu_cores: int | None = Field(default=None, gt=0)
    gpu: Text | None = None
    deployment: Text | None = None
    smoke_test: Text | None = None
    kind: Text
    areas: list[Annotated[str, Field(json_schema_extra={"enum": sorted(AREAS)})]] = Field(
        min_length=1
    )
    tags: list[str] = []
    mode: Literal["unknown", "local", "cloud", "method", "server"] = "unknown"
    cost: Literal["unknown", "free", "conditional", "paid"] = "unknown"
    url: URL | None = None
    evidence: Evidence | None = None
    aliases: list[Text] = []
    conflicts: list[Identifier] = []
    platforms: list[Text] = []
    offline: bool | None = None
    ram_mb: int | None = Field(default=None, gt=0)
    license: Text | None = None
    archived: bool = False
    listing_only: bool = False
    repo: URL | None = None
    license_hint: str | None = None
    pricing_hint: str | None = None
    self_hosting_hint: bool | None = None
    open_weights_hint: bool | None = None
    provider: str | None = None
    model_id: str | None = None
    components: list[str] = []
    alternatives: list[Identifier] = []
    unverified_names: list[str] = []

    @model_validator(mode="after")
    def consistent(self):
        if not self.id.startswith("private:") and not self.url:
            raise ValueError("Missing public URL")
        if set(self.areas) - AREAS.keys():
            raise ValueError("Unknown area")
        if self.cost in ("free", "paid") and not self.evidence:
            raise ValueError("Missing evidence")
        if self.mode == "cloud" and self.offline:
            raise ValueError("Cloud service cannot be offline")
        if self.id in self.conflicts:
            raise ValueError("Self-conflict")
        return self


def validated(records):
    """Deduplicate identical input, reject ambiguous replacements before writing."""
    unique = {}
    for raw in records:
        card = Card.model_validate(raw).model_dump(exclude_unset=True, exclude_none=True)
        card.setdefault("tags", [])
        card.setdefault("cost", "unknown")
        card.setdefault("mode", "unknown")
        if unique.setdefault(card["id"], card) != card:
            raise ValueError(f"Conflicting rows for {card['id']}")
    return sorted(unique.values(), key=lambda row: row["id"])


def read_cards(path):
    if path.suffix.lower() in (".yaml", ".yml"):
        import yaml

        class CardLoader(yaml.SafeLoader):
            def construct_mapping(self, node, deep=False):
                return unique_fields(self.construct_pairs(node, deep=deep))

        try:
            records = path.read_text(encoding="utf-8")
            items = yaml.load(records, Loader=CardLoader)
        except yaml.YAMLError as exc:
            raise ValueError("Invalid card YAML") from exc
        if not isinstance(items, list) or not items:
            raise ValueError("Expected a YAML list")
    else:
        items = (
            read_json(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    return validated(items)
