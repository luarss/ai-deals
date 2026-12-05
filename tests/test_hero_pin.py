from __future__ import annotations

import json

import pytest

from src.scorer import annotate_frontier, annotate_sizes, compute_top_models, rank_models
from tests.conftest import REPO_ROOT, reconstruct_models

PINNED_HEROES = {
    "2026-07-24": ("deepseek-v4-flash", "hy3"),
    "2026-12-04": ("gemini-4-neon", "deepseek-v4-flash-high"),
}
LATEST = REPO_ROOT / "docs" / "data" / "latest.json"


def _rescored_heroes(archive_path):
    models = reconstruct_models(archive_path)
    annotate_sizes(models)
    ranked = rank_models(models)
    annotate_frontier(ranked)
    aa_top = compute_top_models(ranked, "aa")
    arena_top = compute_top_models(ranked, "arena")
    return (
        aa_top[0].model_id if aa_top else None,
        arena_top[0].model_id if arena_top else None,
    )


@pytest.mark.parametrize("archive_date", sorted(PINNED_HEROES))
def test_rescoring_pinned_archive_keeps_its_hero(archive_date):
    expected_hero, expected_arena_hero = PINNED_HEROES[archive_date]
    hero, arena_hero = _rescored_heroes(REPO_ROOT / "docs" / "archive" / f"{archive_date}.json")

    assert (hero, arena_hero) == (expected_hero, expected_arena_hero)


@pytest.mark.parametrize("archive_date", sorted(PINNED_HEROES))
def test_pinned_heroes_match_what_was_published(archive_date):
    archive_path = REPO_ROOT / "docs" / "archive" / f"{archive_date}.json"
    archive = json.loads(archive_path.read_text(encoding="utf-8"))

    assert (archive["hero"]["model_id"], archive["arena_hero"]["model_id"]) == PINNED_HEROES[archive_date]


@pytest.mark.artifact
def test_published_hero_is_reproducible_from_published_models():
    if not LATEST.exists():
        pytest.skip("docs/data/latest.json has not been published")
    latest = json.loads(LATEST.read_text(encoding="utf-8"))
    hero, arena_hero = _rescored_heroes(LATEST)

    assert latest["hero"]["model_id"] == hero
    assert (latest.get("arena_hero") or {}).get("model_id") == arena_hero
