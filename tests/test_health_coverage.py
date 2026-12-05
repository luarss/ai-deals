from __future__ import annotations

import pytest

from src.bands import compute_bands
from src.health import (
    MAX_SCORED_FIELD_NULL_PERCENT,
    SCORED_FIELD_SOURCES,
    FieldCoverage,
    build_health_report,
    enforce,
    measure_field_coverage,
)
from src.models import MergedModel
from src.scorer import annotate_frontier, annotate_sizes, compute_top_models, rank_models
from tests.conftest import REPO_ROOT, reconstruct_models

BROKEN_SCRAPER_ARCHIVE = REPO_ROOT / "docs" / "archive" / "2026-12-04.json"


def _report_for(models: list[MergedModel]):
    annotate_sizes(models)
    ranked = rank_models(models)
    annotate_frontier(ranked)
    top = compute_top_models(ranked, "aa")
    return build_health_report(
        aa_count=300,
        arena_count=200,
        openrouter_count=400,
        ranked=ranked,
        bands=compute_bands(ranked),
        insights="Prices fell today.",
        hero=top[0] if top else None,
    )


def _coverage_failures(report) -> set[str]:
    return {check.name for check in report.hard_failures if check.name.startswith("coverage:")}


def _fully_populated_model(index: int) -> MergedModel:
    return MergedModel(
        model_id=f"model-{index}",
        name=f"Model {index}",
        intelligence_score=20.0 + index,
        price_input=1.0,
        price_output=2.0,
        price_blended=1.2,
        coding_index=15.0 + index,
        output_speed_tps=80.0 + index,
        arena_elo=1200.0 + index,
        arena_coding_elo=1250.0 + index,
        openrouter_price_input=1.0,
        openrouter_price_output=2.0,
        source_pages=["leaderboard", "arena-text", "arena-code", "openrouter"],
    )


@pytest.mark.parametrize(
    ("populated", "population", "passes"),
    [(5, 100, True), (4, 100, False), (0, 210, False), (11, 210, True), (10, 210, False), (1, 1, True)],
)
def test_coverage_floor_is_at_most_95_percent_null(populated, population, passes):
    coverage = FieldCoverage(field="price_blended", source="leaderboard", populated=populated, population=population)
    null_count = population - populated

    assert (populated >= coverage.required) is passes
    assert (null_count * 100 <= MAX_SCORED_FIELD_NULL_PERCENT * population) is passes


def test_every_scored_field_is_measured_against_its_source():
    coverage = measure_field_coverage([_fully_populated_model(0)])

    assert {(item.field, item.source) for item in coverage} == set(SCORED_FIELD_SOURCES.items())
    assert all(item.populated == item.population == 1 for item in coverage)


def test_fully_populated_scored_fields_pass_the_gate():
    report = _report_for([_fully_populated_model(index) for index in range(40)])

    assert _coverage_failures(report) == set()


@pytest.mark.parametrize("dead_field", sorted(SCORED_FIELD_SOURCES))
def test_any_dead_scored_field_is_a_hard_failure(dead_field):
    models = [_fully_populated_model(index) for index in range(40)]
    for model in models:
        setattr(model, dead_field, None)

    assert f"coverage:{dead_field}" in _coverage_failures(_report_for(models))


def test_field_absent_from_its_source_is_not_measured():
    model = _fully_populated_model(0)
    model.source_pages = ["leaderboard"]
    model.arena_elo = None
    model.arena_coding_elo = None

    report = _report_for([model])

    assert not {"coverage:arena_elo", "coverage:arena_coding_elo"} & _coverage_failures(report)


def test_published_archive_with_broken_aa_scraper_fails_the_gate(monkeypatch):
    report = _report_for(reconstruct_models(BROKEN_SCRAPER_ARCHIVE))

    coverage = {item.field: item for item in report.field_coverage}
    assert coverage["price_blended"].populated == 0
    assert coverage["output_speed_tps"].populated == 0
    assert coverage["coding_index"].populated == 0
    assert coverage["price_blended"].population == 210
    assert {
        "coverage:price_blended",
        "coverage:output_speed_tps",
        "coverage:coding_index",
    } <= _coverage_failures(report)

    monkeypatch.delenv("AI_DEALS_SKIP_HEALTH_GATE", raising=False)
    with pytest.raises(SystemExit):
        enforce(report)
