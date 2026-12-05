import json

import pytest

from src import scraper
from src.scraper import (
    blended_price,
    extract_embedded_models,
    extract_table,
    scrape_page,
)

LINK_MODELS = [
    {
        "slug": "claude-opus-5-5",
        "name": "Claude Opus 5.5 (Max, Default Fallback)",
        "intelligenceIndex": 57.6,
        "medianOutputTokensPerSecond": 95.0,
    },
]

def _variant(release_slug, release_name, suffix, short_name, **fields):
    entry = {
        "id": f"{release_slug}-{suffix}",
        "release": {"slug": release_slug, "name": release_name},
        "name": f"{release_name} ({suffix})" if suffix else release_name,
        "shortName": short_name,
        "suffix": suffix,
        "deprecated": False,
        "isReasoning": True,
        "modelCreatorName": "Anthropic",
        "contextWindowTokens": 1000000,
        "intelligenceIndex": None,
        "scores": {"terminalbench-hard": 0.5},
        "price1mInputTokens": None,
        "price1mOutputTokens": None,
        "cacheHitPrice": None,
        "cacheWritePrice": None,
    }
    entry.update(fields)
    return entry


LEADERBOARD_MODELS = [
    _variant(
        "glm-4-5v", "GLM-4.5V", "Non-reasoning", "GLM-4.5V (non-reasoning)",
        deprecated=True, modelCreatorName="Z AI", contextWindowTokens=64000,
        intelligenceIndex=6.69669796944385, price1mInputTokens=0.6, price1mOutputTokens=1.8,
        cacheHitPrice=0.11, outputSpeed=48.5941317995809,
    ),
    _variant(
        "claude-opus-5-5", "Claude Opus 5.5", "Low, Default Fallback", "Claude Opus 5.5 (low)",
        intelligenceIndex=30.1, price1mInputTokens=4, price1mOutputTokens=20, cacheHitPrice=0.2,
        cacheWritePrice=5, outputSpeed=101.2,
    ),
    _variant(
        "claude-opus-5-5", "Claude Opus 5.5", "Max, Default Fallback", "Claude Opus 5.5 (max)",
        intelligenceIndex=57.6223698102963, price1mInputTokens=4, price1mOutputTokens=20,
        cacheHitPrice=0.2, cacheWritePrice=5, outputSpeed=95.0289927001059,
    ),
    _variant(
        "gpt-6-luna", "GPT-6 Luna", "Max", "GPT-6 Luna (max)",
        modelCreatorName="OpenAI", contextWindowTokens=1048576, intelligenceIndex=38.1245186869738,
        price1mInputTokens=0.1, price1mOutputTokens=0.5, cacheWritePrice=0.125,
        outputSpeed=135.046084233276,
    ),
    _variant(
        "jt-35b-flash", "JT-35B-Flash", None, "JT-35B-Flash",
        isReasoning=False, modelCreatorName="China Mobile", contextWindowTokens=256000,
        intelligenceIndex=18.6626376411117,
    ),
    _variant("qwen3-5-2b", "Qwen3.5 2B", "Non-reasoning", "Qwen3.5 2B (non-reasoning)", modelCreatorName="Alibaba"),
    _variant("qwen3-5-2b", "Qwen3.5 2B", "Reasoning", "Qwen3.5 2B", modelCreatorName="Alibaba"),
]

TABLE_HTML = """
<table>
<thead>
<tr><th colspan="1"></th><th colspan="2">Features</th><th colspan="1">Intelligence</th><th colspan="1">Price</th>
<th colspan="1">Speed</th><th colspan="1">Latency</th><th colspan="1">End-to-End Response Time</th><th colspan="1"></th></tr>
<tr><th>Model</th><th>Context Window</th><th>Creator</th><th>Artificial Analysis Intelligence Index</th>
<th>Cost per Task USD</th><th>Median Tokens/s</th><th>Latency First Chunk (s)</th><th>Total Response (s)</th>
<th>Further Analysis</th></tr>
</thead>
<tbody>
<tr>
<td><div class="font-semibold border-l-4 pl-2">Claude Opus 5.5 (max with fallback)</div></td>
<td><div class="text-center">1M</div></td>
<td><div class="flex gap-2"><img alt="Anthropic" src="/img/logos/anthropic.svg"/><span>Anthropic</span></div></td>
<td><div class="text-center">58</div></td>
<td><div class="text-center">$5.98</div></td>
<td><div class="text-center">95</div></td>
<td><div class="text-center">673.65</div></td>
<td><div class="text-center">678.91</div></td>
<td><div class="flex items-center"><a href="/models/claude-opus-5-5">Model</a><a href="/models/claude-opus-5-5/providers">Providers</a></div></td>
</tr>
<tr>
<td><div class="font-semibold border-l-4 pl-2">JT-35B-Flash</div></td>
<td><div class="text-center">256k</div></td>
<td><div class="flex gap-2"><img alt="China Mobile" src="/img/logos/chinamobile.svg"/><span>China Mobile</span></div></td>
<td><div class="text-center cursor-default underline decoration-dotted" data-state="closed">19<!-- -->*</div></td>
<td><div class="text-center">--</div></td>
<td><div class="text-center">--</div></td>
<td><div class="text-center">--</div></td>
<td><div class="text-center">--</div></td>
<td><div class="flex items-center"><a href="/models/jt-35b-flash">Model</a><a href="/models/jt-35b-flash/providers">Providers</a></div></td>
</tr>
</tbody>
</table>
"""


def _compact_json(value: object) -> str:
    return json.dumps(value, separators=(",", ":"))


def _push_script(text: str) -> str:
    return f"<script>self.__next_f.push({json.dumps([1, text])})</script>"


def _leaderboard_html(models: list[dict], table_html: str = TABLE_HTML) -> str:
    link_line = "1d:" + _compact_json(["$", "$L1e", None, {"models": LINK_MODELS}]) + "\n"
    data_line = (
        "34:"
        + _compact_json(["$", "div", None, {"className": "container", "children": [["$", "$L35", None, {"initialModels": models}]]}])
        + "\n"
    )
    split_at = len(data_line) // 2
    scripts = [
        "<script>(self.__next_f=self.__next_f||[]).push([0])</script>",
        _push_script('1:"$Sreact.fragment"\n'),
        _push_script(link_line),
        _push_script(data_line[:split_at]),
        _push_script(data_line[split_at:]),
    ]
    return "<html><body>" + table_html + "".join(scripts) + "</body></html>"


def _by_id(records):
    return {record.model_id: record for record in records}


def test_embedded_models_parse_prices_intelligence_speed_and_context():
    records = _by_id(extract_embedded_models(_leaderboard_html(LEADERBOARD_MODELS), "leaderboard"))

    opus = records["claude-opus-5-5"]
    assert opus.name == "Claude Opus 5.5 (max)"
    assert opus.creator == "Anthropic"
    assert opus.intelligence_score == 57.6
    assert opus.price_input == 4.0
    assert opus.price_output == 20.0
    assert opus.price_blended == pytest.approx(2.94)
    assert opus.output_speed_tps == 95.0
    assert opus.context_window_k == 1000
    assert opus.source_pages == ["leaderboard"]


def test_embedded_models_blend_uses_input_rate_when_no_cache_price():
    luna = _by_id(extract_embedded_models(_leaderboard_html(LEADERBOARD_MODELS), "leaderboard"))["gpt-6-luna"]

    assert luna.price_blended == pytest.approx((9 * 0.1 + 0.5) / 10)
    assert luna.output_speed_tps == 135.0
    assert luna.context_window_k == 1049


def test_embedded_models_keep_unpriced_models_with_null_fields():
    flash = _by_id(extract_embedded_models(_leaderboard_html(LEADERBOARD_MODELS), "leaderboard"))["jt-35b-flash"]

    assert flash.intelligence_score == 18.7
    assert flash.price_input is None
    assert flash.price_output is None
    assert flash.price_blended is None
    assert flash.output_speed_tps is None
    assert flash.coding_index is None


def test_embedded_models_skip_deprecated_and_link_only_arrays():
    records = extract_embedded_models(_leaderboard_html(LEADERBOARD_MODELS), "leaderboard")

    assert "glm-4-5v" not in {record.model_id for record in records}
    assert len(records) == len(LEADERBOARD_MODELS) - 1


def test_embedded_models_give_each_effort_variant_a_unique_id():
    records = extract_embedded_models(_leaderboard_html(LEADERBOARD_MODELS), "leaderboard")

    assert [record.model_id for record in records] == [
        "claude-opus-5-5-low",
        "claude-opus-5-5",
        "gpt-6-luna",
        "jt-35b-flash",
        "qwen3-5-2b",
        "qwen3-5-2b-reasoning",
    ]
    assert _by_id(records)["claude-opus-5-5-low"].intelligence_score == 30.1


def test_embedded_models_primary_variant_matches_the_table_row():
    records = _by_id(extract_embedded_models(_leaderboard_html(LEADERBOARD_MODELS), "leaderboard"))
    table = _by_id(extract_table(TABLE_HTML, "leaderboard"))

    for model_id, row in table.items():
        assert records[model_id].intelligence_score == pytest.approx(row.intelligence_score, abs=0.5)


def test_embedded_models_ignore_the_retired_models_array():
    retired = [{"slug": "claude-opus-5-5", "name": "Claude Opus 5.5", "intelligenceIndex": 57.6, "medianOutputTokensPerSecond": 95.0}]
    line = "34:" + _compact_json(["$", "$L35", None, {"models": retired}]) + "\n"
    html = "<html><body>" + _push_script(line) + "</body></html>"

    assert extract_embedded_models(html, "leaderboard") == []


def test_embedded_models_empty_without_flight_payload():
    assert extract_embedded_models("<html><body>" + TABLE_HTML + "</body></html>", "leaderboard") == []


def test_blended_price_requires_input_and_output():
    assert blended_price(None, 1.0, 0.1) is None
    assert blended_price(1.0, None, 0.1) is None
    assert blended_price(1.0, 3.0, 0.5) == pytest.approx((3.5 + 2.0 + 3.0) / 10)


def test_table_fallback_parses_estimated_intelligence_and_ignores_cost_per_task():
    records = _by_id(extract_table(TABLE_HTML, "leaderboard"))

    opus = records["claude-opus-5-5"]
    assert opus.intelligence_score == 58.0
    assert opus.output_speed_tps == 95.0
    assert opus.context_window_k == 1000
    assert opus.creator == "Anthropic"
    assert opus.price_blended is None

    flash = records["jt-35b-flash"]
    assert flash.intelligence_score == 19.0
    assert flash.output_speed_tps is None
    assert flash.context_window_k == 256


def test_scrape_page_prefers_embedded_payload(monkeypatch):
    monkeypatch.setattr(scraper, "fetch_html", lambda url: _leaderboard_html(LEADERBOARD_MODELS))

    records = _by_id(scrape_page("leaderboard", "https://example.test"))

    assert set(records) == {
        "claude-opus-5-5",
        "claude-opus-5-5-low",
        "gpt-6-luna",
        "jt-35b-flash",
        "qwen3-5-2b",
        "qwen3-5-2b-reasoning",
    }
    assert records["claude-opus-5-5"].price_blended == pytest.approx(2.94)


def test_scrape_page_falls_back_to_table(monkeypatch):
    monkeypatch.setattr(scraper, "fetch_html", lambda url: "<html><body>" + TABLE_HTML + "</body></html>")

    records = _by_id(scrape_page("leaderboard", "https://example.test"))

    assert set(records) == {"claude-opus-5-5", "jt-35b-flash"}
    assert records["claude-opus-5-5"].intelligence_score == 58.0
