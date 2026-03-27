#!/usr/bin/env python3
"""CrewAI pipeline: clean descriptions → clarify merchants → categorize → write JSON.

Failure modes: ``parse_task_model`` raises RuntimeError if task output is missing or empty;
``merge_enriched`` raises ValueError on line count or line_index mismatch; unknown categories
are coerced to ``other`` with a warning log.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any

from crewai import Agent, Crew, Process, Task

from models import CategoryOutput, CleaningOutput, ClarityOutput
from pydantic import BaseModel

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None  # type: ignore[misc, assignment]

try:
    from crewai_tools import SerperDevTool
except ImportError:
    SerperDevTool = None  # type: ignore[misc, assignment]

logger = logging.getLogger(__name__)

ALLOWED_CATEGORIES = frozenset(
    {
        "online_subscription",
        "groceries",
        "food_and_beverages",
        "gas_station",
        "utilities_telecom",
        "auto_dealer",
        "auto_service",
        "pharmacy",
        "retail_general",
        "shipping_postal",
        "education",
        "travel",
        "home_services",
        "insurance_security",
        "digital_goods",
        "other",
    }
)


def _strip_code_fence(text: str) -> str:
    text = text.strip()
    if not text.startswith("```"):
        return text
    lines = text.split("\n")
    if lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def parse_task_model(task: Task, model: type[BaseModel]) -> BaseModel:
    if not task.output:
        raise RuntimeError("Task finished without output.")
    if task.output.pydantic:
        return task.output.pydantic
    if task.output.json_dict:
        return model.model_validate(task.output.json_dict)
    raw = (task.output.raw or "").strip()
    if not raw:
        raise RuntimeError("Task output is empty.")
    return model.model_validate_json(_strip_code_fence(raw))


def build_search_tools() -> list[Any]:
    tools: list[Any] = []
    if SerperDevTool and os.getenv("SERPER_API_KEY"):
        tools.append(SerperDevTool())
    if not tools:
        logger.warning(
            "SERPER_API_KEY not set: clarity agent will not have web search. "
            "Set SERPER_API_KEY for merchant lookup (see .env.example)."
        )
    return tools


def merge_enriched(
    original: dict[str, Any],
    cleaning: CleaningOutput,
    clarity: ClarityOutput,
    categories: CategoryOutput,
) -> dict[str, Any]:
    n = len(original["spend_line_items"])
    if len(cleaning.items) != n or len(clarity.items) != n or len(categories.items) != n:
        raise ValueError(
            f"Line count mismatch: items={n}, cleaning={len(cleaning.items)}, "
            f"clarity={len(clarity.items)}, categories={len(categories.items)}"
        )

    clean_by = {x.line_index: x for x in cleaning.items}
    clarity_by = {x.line_index: x for x in clarity.items}
    cat_by = {x.line_index: x for x in categories.items}
    for i in range(n):
        if i not in clean_by or i not in clarity_by or i not in cat_by:
            raise ValueError(f"Missing line_index {i} in agent outputs.")

    enriched_items: list[dict[str, Any]] = []
    for i, row in enumerate(original["spend_line_items"]):
        c = clean_by[i]
        cl = clarity_by[i]
        ca = cat_by[i]
        cat = ca.category if ca.category in ALLOWED_CATEGORIES else "other"
        if cat != ca.category:
            logger.warning("Invalid category %r for line %s; coerced to 'other'", ca.category, i)
        enriched_items.append(
            {
                **row,
                "cleaned_description": c.cleaned_description,
                "merchant": cl.merchant,
                "location_city": cl.location_city,
                "location_state": cl.location_state,
                "merchant_details": cl.merchant_details,
                "merchant_category_hint": cl.merchant_category_hint,
                "category": cat,
                "subcategory": ca.subcategory,
                "categorization_rationale": ca.rationale,
            }
        )

    return {
        "issuer_name": original.get("issuer_name"),
        "customer_name": original.get("customer_name"),
        "customer_address": original.get("customer_address"),
        "payment_info": original.get("payment_info"),
        "spend_line_items": enriched_items,
    }


def run_crew(
    spend_json: str, line_count: int, verbose: bool
) -> tuple[CleaningOutput, ClarityOutput, CategoryOutput]:
    search_tools = build_search_tools()

    data_cleaner = Agent(
        role="Credit card descriptor cleaner",
        goal=(
            "Normalize each spend_description for downstream NER: fix spacing, strip noise "
            "reference tokens when clearly not part of the merchant name, and expand common "
            "processor abbreviations without inventing a new business."
        ),
        backstory=(
            "You specialize in Yodlee-style and card-network descriptor normalization. "
            "You preserve factual identity and never replace a merchant with a guess."
        ),
        allow_delegation=False,
        verbose=verbose,
    )

    clarity_agent = Agent(
        role="Merchant and location researcher",
        goal=(
            "From each cleaned description, extract canonical merchant, city, and US state (abbreviation). "
            "Use search tools when the descriptor is ambiguous. Summarize merchant_details in 1–3 sentences."
        ),
        backstory=(
            "You reconcile noisy card descriptors with real-world businesses using public listings and "
            "official brand information."
        ),
        tools=search_tools,
        allow_delegation=False,
        verbose=verbose,
        max_iter=30 if search_tools else 12,
    )

    categorizer = Agent(
        role="Personal finance categorizer",
        goal=(
            "Assign exactly one primary category per line using the clarity agent's structured fields "
            "(merchant, location, merchant_details, merchant_category_hint) as the main signal. "
            "Use amount and date from the task payload only as weak tie-breakers."
        ),
        backstory=(
            "You map merchants to a closed set of consumer spending categories consistently for budgeting apps."
        ),
        allow_delegation=False,
        verbose=verbose,
    )

    category_list = ", ".join(sorted(ALLOWED_CATEGORIES))

    task_clean = Task(
        description=(
            f"There are exactly {line_count} spend lines (indices 0..{line_count - 1}) in this JSON array — "
            "same order as the array. Process every line.\n\n"
            f"{spend_json}\n\n"
            "For each index i, set original_description exactly to spend_description from the input row i. "
            "cleaned_description should be normalized for humans and ML (no hallucinated renames).\n"
            "Return only structured output matching the schema."
        ),
        expected_output='JSON object: {"items": [...]} with keys line_index, original_description, cleaned_description per row.',
        agent=data_cleaner,
        output_json=CleaningOutput,
    )

    task_clarity = Task(
        description=(
            "Use the cleaning output from context. For each line_index, produce merchant, location_city, "
            "location_state (2-letter US state if US, else null), merchant_details, merchant_category_hint.\n"
            "When search tools are available, query for uncertain merchants (e.g. local stores, acronyms).\n"
            "If search is unavailable, do your best from the descriptor and state uncertainty briefly in merchant_details.\n"
            f"Cover all {line_count} indices."
        ),
        expected_output='JSON object: {"items": [...]} matching the Clarity schema.',
        agent=clarity_agent,
        context=[task_clean],
        output_json=ClarityOutput,
    )

    task_categorize = Task(
        description=(
            "Primary source: clarity structured output from context (merchant, locations, details, hints). "
            "Use the following original lines only for weak tie-breakers (amount magnitude, recurring patterns).\n\n"
            f"{spend_json}\n\n"
            f"Choose exactly one category per line from: {category_list}.\n"
            "Examples: streaming/app billed online → online_subscription; supermarkets → groceries; "
            "restaurants/cafes → food_and_beverages; fuel → gas_station; cable/mobile → utilities_telecom; "
            "car dealership → auto_dealer; USPS/FedEx → shipping_postal; universities/tuition portals → education.\n"
            "Add a short subcategory when useful (e.g. streaming, pizza, tuition). Include a one-line rationale.\n"
            f"Cover all {line_count} indices."
        ),
        expected_output='JSON object: {"items": [...]} matching the Category schema.',
        agent=categorizer,
        context=[task_clarity],
        output_json=CategoryOutput,
    )

    crew = Crew(
        agents=[data_cleaner, clarity_agent, categorizer],
        tasks=[task_clean, task_clarity, task_categorize],
        process=Process.sequential,
        verbose=verbose,
    )

    crew.kickoff()

    return (
        parse_task_model(task_clean, CleaningOutput),
        parse_task_model(task_clarity, ClarityOutput),
        parse_task_model(task_categorize, CategoryOutput),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Enrich transaction.json with CrewAI.")
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        default=Path(__file__).resolve().parent / "transaction.json",
        help="Input transaction JSON path",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "enriched_transaction.json",
        help="Output enriched JSON path",
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="Less crew logging")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO if not args.quiet else logging.WARNING)

    if load_dotenv:
        load_dotenv()

    if not args.input.is_file():
        sys.exit(f"Input file not found: {args.input}")

    data = json.loads(args.input.read_text(encoding="utf-8"))
    items = data.get("spend_line_items") or []
    if not items:
        sys.exit("No spend_line_items in input.")

    spend_payload = json.dumps(items, indent=2)
    cleaning, clarity, categories = run_crew(spend_payload, len(items), verbose=not args.quiet)
    enriched = merge_enriched(data, cleaning, clarity, categories)

    args.output.write_text(json.dumps(enriched, indent=2), encoding="utf-8")
    logger.info("Wrote %s", args.output)


if __name__ == "__main__":
    main()
