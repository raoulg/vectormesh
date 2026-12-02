"""Tests for the coaching MCP server, `vectormesh_mcp.py` at the repository root.

The script is not part of the package, so it is imported from its path. It reads `docs/` from
disk because the docs sit next to it.
"""

import asyncio
import importlib.util
import re
import sys
import urllib.error
from email.message import Message
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

import vectormesh
import vectormesh.components

SCRIPT = Path(__file__).resolve().parents[1] / "vectormesh_mcp.py"
LONG = "a summary of what the student said, well past the minimum length"


def _load_script() -> ModuleType:
    spec = importlib.util.spec_from_file_location("vectormesh_mcp", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["vectormesh_mcp"] = module
    spec.loader.exec_module(module)
    return module


# Typed as Any: the script's names are only known once it has been executed.
mcp_script: Any = _load_script()


@pytest.fixture(autouse=True)
def fresh_progress():
    """Every test starts a new design conversation."""
    mcp_script._sessions.clear()
    yield


def state() -> Any:
    """The progress the in-process client writes to: it has no transport session id."""
    return mcp_script.progress_for(mcp_script.GLOBAL_SESSION)


def call(tool: str, **arguments: Any) -> str:
    async def _call() -> str:
        async with Client(mcp_script.mcp) as client:
            result = await client.call_tool(tool, arguments)
            return result.content[0].text

    return asyncio.run(_call())


def checklist(**params: Any) -> str:
    return call("vectormesh_design_checklist", params=params)


def test_stage_order():
    assert [s.value for s in mcp_script.STAGE_ORDER] == [
        "problem",
        "tensors",
        "pretrained",
        "context",
        "architecture",
        "search_space",
        "search_practices",
        "results",
    ]
    assert list(mcp_script.STAGE_ROWS) == mcp_script.STAGE_ORDER
    assert list(mcp_script.STAGE_TITLE) == mcp_script.STAGE_ORDER


def test_every_row_has_three_columns_and_a_valid_lesson():
    for rows in mcp_script.STAGE_ROWS.values():
        for row in rows:
            assert all(
                cell.strip() for cell in (row.id, row.question, row.why, row.names)
            )
            assert row.since in mcp_script.LESSONS


def test_row_ids_have_one_text_per_lesson():
    for rows in mcp_script.STAGE_ROWS.values():
        keys = [(row.id, row.since) for row in rows]
        assert len(keys) == len(set(keys))


def test_short_answer_does_not_advance():
    text = checklist(stage="problem", answers="too short", lesson=2)
    assert text.startswith("# Stage: 1.")
    assert "problem" not in state().answers


def test_long_answer_is_recorded_and_returns_the_roadmap():
    text = checklist(stage="problem", answers=LONG, lesson=2)
    assert "Recorded for" in text
    assert "# Stage:" not in text
    assert "✅ **1." in text
    assert "▢ **2." in text
    assert state().answers["problem"] == LONG


def test_every_table_offers_its_questions_as_a_choice():
    for stage in mcp_script.STAGE_ORDER:
        text = checklist(stage=stage.value, lesson=3)
        assert "questions to choose from" in text
        assert "do not put words in the student's mouth" in text
        assert "Write no code" not in text


def test_a_stage_opens_without_the_stages_before_it():
    text = checklist(stage="search_space", lesson=2)
    assert text.startswith("# Stage: 6.")
    checklist(stage="architecture", answers=LONG)
    assert list(state().answers) == ["architecture"]


def test_the_server_tells_the_assistant_how_to_coach():
    assert "does not gate" in mcp_script.mcp.instructions
    assert "before the run or after it" in mcp_script.mcp.instructions


def test_lesson_is_asked_for_until_given_and_then_kept():
    assert "which lesson" in checklist()
    assert "which lesson" in checklist(stage="problem")
    checklist(stage="problem", answers=LONG, lesson=4)
    assert state().lesson == 4
    assert "which lesson" not in checklist(stage="tensors")
    assert state().lesson == 4


def test_lesson_out_of_range_is_refused():
    with pytest.raises(ToolError):
        checklist(stage="problem", lesson=8)


def _offered_part(text: str) -> str:
    return text.split("**Not offered yet.**")[0]


def test_lesson_1_does_not_offer_attention():
    text = checklist(stage="architecture", lesson=1)
    assert "`Attention`" not in _offered_part(text)
    assert "comes in lesson 4" in text
    assert "Attention" not in mcp_script.offered_components(1)


def test_lesson_4_offers_attention():
    text = checklist(stage="architecture", lesson=4)
    assert "`Attention`" in _offered_part(text)
    assert "Attention" in mcp_script.offered_components(4)


def _row_ids(stage: str, lesson: int) -> set[str]:
    return {
        row.id for row in mcp_script.rows_for(mcp_script.DesignStage(stage), lesson)
    }


def _row(stage: str, row_id: str, lesson: int) -> Any:
    rows = mcp_script.rows_for(mcp_script.DesignStage(stage), lesson)
    return next(row for row in rows if row.id == row_id)


def test_gating_ladder_row_appears_from_lesson_3():
    ladder = _row("architecture", "conditional", 3).question
    assert ladder not in checklist(stage="architecture", lesson=1)
    assert ladder in checklist(stage="architecture", lesson=3)


def test_later_material_is_gated_in_every_stage():
    assert "chunk_spread" not in _row_ids("tensors", 3)
    assert "chunk_spread" in _row_ids("tensors", 4)
    assert "spectral" not in _row_ids("context", 1)
    assert "spectral" in _row_ids("context", 2)
    assert "(C, D)" not in _row("tensors", "shape", 3).names
    assert "(C, D)" in _row("tensors", "shape", 4).names
    assert "regex" not in _row("context", "domain_signal", 3).why
    assert "attention pooling" not in _row("context", "learned", 3).why
    assert "Scaling laws" not in _row("architecture", "width", 2).why
    assert "Scaling laws" in _row("architecture", "width", 3).why
    assert "n_experts" not in _row("search_space", "conditional_axes", 2).why
    assert "n_experts" in _row("search_space", "conditional_axes", 3).why


def test_lesson_1_tables_speak_of_frozen_image_vectors():
    assert "image" in _row("tensors", "raw_input", 1).names
    assert _row("tensors", "shape", 1).names.startswith("`(D,)`")
    assert "timeseries" not in _row("tensors", "raw_input", 1).names


def test_lesson_2_sketch_row_allows_an_own_module():
    assert "nn.Module" not in _row("architecture", "sketch", 1).question
    assert "nn.Module" in _row("architecture", "sketch", 2).question
    assert "convolution" in _row("architecture", "reshape", 2).question


def test_architecture_without_a_lesson_returns_only_the_ask():
    text = checklist(stage="architecture")
    assert "which lesson" in text
    assert "| Question |" not in text
    assert "`lesson=7`" in text


def test_tables_without_a_lesson_are_written_for_lesson_1():
    assert "(C, D)" not in checklist(stage="tensors")


def test_architecture_intro_names_only_the_patterns_of_the_lesson():
    assert "only its rows" in checklist(stage="architecture", lesson=1)
    assert "only its rows" not in checklist(stage="architecture", lesson=4)


def test_search_method_flags_the_gating_template_below_lesson_3():
    checklist(lesson=2)
    assert "lesson 3 material" in call("vectormesh_search_method", params={})
    checklist(lesson=3)
    assert "lesson 3 material" not in call("vectormesh_search_method", params={})


_CLASS_NAME = re.compile(r"`([A-Z][A-Za-z0-9]+)`")
# Backticked class names in the coaching text that are not vectormesh's own.
_NOT_VECTORMESH = {"BeartypeCallHintParamViolation"}


def _exists_in_vectormesh(name: str) -> bool:
    return hasattr(vectormesh, name) or hasattr(vectormesh.components, name)


def test_backticked_names_in_ideas_and_rows_exist_in_vectormesh():
    texts = [idea for entry in mcp_script.LESSONS.values() for idea in entry["ideas"]]
    texts += [
        cell
        for rows in mcp_script.STAGE_ROWS.values()
        for row in rows
        for cell in (row.question, row.why, row.names)
    ]
    names = {
        name for text in texts for name in _CLASS_NAME.findall(text)
    } - _NOT_VECTORMESH
    assert names
    missing = sorted(name for name in names if not _exists_in_vectormesh(name))
    assert not missing


def test_rows_name_only_components_the_lesson_offers():
    lesson_of = {
        c: n for n, entry in mcp_script.LESSONS.items() for c in entry["components"]
    }
    for lesson in mcp_script.LESSONS:
        for stage in mcp_script.STAGE_ORDER:
            for row in mcp_script.rows_for(stage, lesson):
                text = f"{row.question} {row.why} {row.names}"
                for name in _CLASS_NAME.findall(text):
                    assert lesson_of.get(name, 1) <= lesson, (
                        stage,
                        row.id,
                        name,
                        lesson,
                    )


def test_lesson_table_components_exist_in_vectormesh():
    for lesson in mcp_script.LESSONS.values():
        for name in lesson["components"]:
            assert hasattr(vectormesh, name) or hasattr(vectormesh.components, name), (
                name
            )


def test_metric_and_bound_are_quoted_later():
    bound = "macro F1, acceptance bound 0.80, cosine floor 0.62"
    checklist(stage="problem", answers=bound, lesson=1)
    for stage in ("search_space", "search_practices", "results"):
        assert bound in checklist(stage=stage)


def test_full_walk_returns_eight_different_tables():
    tables = [
        checklist(stage=stage.value, lesson=5) for stage in mcp_script.STAGE_ORDER
    ]
    assert len(set(tables)) == 8
    for stage in reversed(mcp_script.STAGE_ORDER):
        last = checklist(stage=stage.value, answers=f"{LONG} ({stage.value})")
    assert last.startswith("# All eight stages recorded")


def test_design_prompt_names_the_eight_stages():
    text = mcp_script.design_prompt()
    for stage in mcp_script.STAGE_ORDER:
        assert stage.value in text


def test_every_chapter_in_the_reading_order_loads():
    assert mcp_script.CHAPTERS
    for chapter in mcp_script.CHAPTERS:
        assert mcp_script._read_doc(chapter.file).strip()


def test_budget_reserves_the_baseline_once_by_default():
    # 10 minutes of 30 s runs is 20 rounds; the baseline takes one.
    b = mcp_script.search_budget(30, 10)
    assert (b.total_rounds, b.reserved_rounds, b.search_rounds, b.trials) == (
        20,
        1,
        19,
        19,
    )


def test_budget_reserves_the_repeats_that_were_chosen():
    # 3 repeats: the baseline three times, and the winner twice more after its trial.
    b = mcp_script.search_budget(30, 10, repeats=3)
    assert (b.reserved_rounds, b.trials) == (5, 15)


def test_budget_says_what_repeating_costs_and_when_it_is_cheap():
    cheap = call("vectormesh_search_budget", seconds_per_trial=30, budget_minutes=10)
    assert "would leave 15 trial(s)" in cheap
    assert "that is cheap" in cheap
    dear = call("vectormesh_search_budget", seconds_per_trial=120, budget_minutes=60)
    assert "it is an investment: once is the default" in dear
    chosen = call(
        "vectormesh_search_budget", seconds_per_trial=120, budget_minutes=60, repeats=3
    )
    assert "Run once, the baseline leaves 29 trial(s)" in chosen
    assert "keep them only if the student chose them" in chosen


def test_budget_with_parallel_trials():
    # 60 minutes of 60 s runs is 60 rounds of 4; the repeats fit in one round, twice.
    b = mcp_script.search_budget(60, 60, parallel_trials=4, repeats=3)
    assert (b.total_rounds, b.reserved_rounds, b.search_rounds, b.trials) == (
        60,
        2,
        58,
        232,
    )


def test_budget_too_small_leaves_no_trials():
    b = mcp_script.search_budget(120, 10, repeats=5)
    assert b.trials == 0
    assert b.min_budget_minutes == pytest.approx(20.0)
    assert "does not leave room" in call(
        "vectormesh_search_budget",
        seconds_per_trial=120,
        budget_minutes=10,
        repeats=5,
    )


def test_budget_refuses_impossible_input():
    with pytest.raises(ValueError):
        mcp_script.search_budget(0, 10)
    with pytest.raises(ValueError):
        mcp_script.search_budget(30, 10, parallel_trials=0)


def test_budget_tool_states_the_trade_as_a_question():
    text = call("vectormesh_search_budget", seconds_per_trial=30, budget_minutes=10)
    assert "**19 trial(s)**" in text
    # Half as long: 40 rounds - 1 = 39 trials; twice as long: 10 rounds - 1 = 9 trials.
    assert "give 39 trials" in text
    assert "give 9 trials" in text
    assert text.rstrip().endswith("?")


def test_stage_7_and_the_search_method_speak_of_the_study_as_the_log():
    logging = _row("search_practices", "logging", 4)
    assert "storage of the study" in logging.names
    views = _row("results", "views", 4)
    assert "§10.1" not in views.question
    assert "the study is the log" in call("vectormesh_search_method", params={}).lower()


def test_no_search_text_names_ray_mlflow_or_sigma():
    texts = [call("vectormesh_search_method", params={}), mcp_script.search_prompt()]
    texts += [checklist(stage=s.value, lesson=7) for s in mcp_script.STAGE_ORDER]
    for text in texts:
        for word in ("ray", "tune.", "mlflow", "sigma"):
            assert word not in text.lower(), word


def test_repeating_a_run_is_a_choice_in_stage_7():
    assert "Once is the default" in _row("search_practices", "trained_baseline", 3).why
    assert "not as a habit" in _row("search_practices", "rerun", 3).why
    assert "cheaper model wins" in _row("search_practices", "claim", 3).why


def test_search_method_links_to_headings_of_the_chapter():
    doc = (
        Path(mcp_script.__file__).parent / "docs/09-architecture-search.md"
    ).read_text(encoding="utf-8")
    anchors = {
        re.sub(r"[^a-z0-9 -]", "", line[3:].lower()).replace(" ", "-")
        for line in doc.splitlines()
        if line.startswith("## ")
    }
    linked = set(
        re.findall(
            r"09-architecture-search\.md#([a-z0-9-]+)",
            call("vectormesh_search_method", params={}),
        )
    )
    assert len(linked) == 8
    assert linked <= anchors


def test_width_row_speaks_of_the_hidden_width():
    for lesson in (1, 3):
        assert "`hidden_size`" in _row("architecture", "width", lesson).question


def test_reset_clears_the_progress():
    checklist(stage="problem", answers=LONG, lesson=3)
    text = checklist(reset=True)
    assert "Progress cleared" in text
    assert state().answers == {}
    assert state().lesson is None


def test_a_changed_lesson_is_accepted_and_announced():
    checklist(lesson=2)
    text = checklist(stage="tensors", lesson=4)
    assert "Lesson changed from 2 to 4" in text
    assert state().lesson == 4
    assert "Lesson changed" not in checklist(stage="tensors", lesson=4)


class _FakeRequest:
    def __init__(self, session_id: str) -> None:
        self.headers = {"mcp-session-id": session_id}


def test_two_http_sessions_do_not_see_each_other(monkeypatch):
    def as_session(session_id: str) -> None:
        monkeypatch.setattr(
            mcp_script, "get_http_request", lambda: _FakeRequest(session_id)
        )

    as_session("alice")
    checklist(stage="problem", answers=LONG, lesson=2)
    as_session("bob")
    assert "which lesson" in checklist()
    checklist(lesson=5)
    assert mcp_script.progress_for("alice").answers == {"problem": LONG}
    assert mcp_script.progress_for("alice").lesson == 2
    assert mcp_script.progress_for("bob").answers == {}
    assert mcp_script.progress_for("bob").lesson == 5
    assert mcp_script.GLOBAL_SESSION not in mcp_script._sessions


def test_without_a_transport_session_all_calls_share_one_progress():
    checklist(lesson=6)
    assert "which lesson" not in checklist(stage="problem")
    assert state().lesson == 6


def test_the_recap_waits_for_every_stage():
    checklist(stage="problem", answers=LONG, lesson=4)
    checklist(stage="tensors", answers=LONG)
    text = checklist(stage="results", answers=LONG)
    assert "All eight stages recorded" not in text
    assert "▢ **3." in text
    for stage in mcp_script.STAGE_ORDER[2:-1]:
        checklist(stage=stage.value, answers=LONG)
    assert checklist(stage="results", answers=LONG).startswith(
        "# All eight stages recorded"
    )


def test_advance_boundary_is_min_answer_chars():
    assert mcp_script.MIN_ANSWER_CHARS == 20
    checklist(stage="problem", answers="x" * 19, lesson=2)
    assert "problem" not in state().answers
    checklist(stage="problem", answers="x" * 20)
    assert state().answers["problem"] == "x" * 20


def test_stage_1_gives_the_design_a_home():
    text = checklist(stage="problem", answers=LONG, lesson=3)
    assert "`design-log.md`" in text
    assert "restarted server starts empty" in text


def test_a_later_recording_reminds_to_note_it_in_the_home():
    reminder = "Note what the student said in the design's home"
    assert reminder not in checklist(stage="problem", answers=LONG, lesson=4)
    assert reminder in checklist(stage="tensors", answers=LONG)


def test_budget_says_when_the_long_option_does_not_fit():
    # 10 minutes of 60 s runs, 3 repeats: 10 rounds, 5 reserved. Twice as long: 5 rounds.
    text = call(
        "vectormesh_search_budget", seconds_per_trial=60, budget_minutes=10, repeats=3
    )
    assert "give 0 trials" not in text
    assert "do not fit" in text


def test_budget_too_small_says_what_the_baseline_and_repeats_take():
    text = call(
        "vectormesh_search_budget",
        seconds_per_trial=120,
        budget_minutes=10,
        repeats=5,
    )
    # 5 baseline runs and 4 more of the winner, at 2 minutes a run: 18 minutes.
    assert "those alone take 18.0 minutes" in text


def _remote(monkeypatch, fetch: Any) -> None:
    monkeypatch.setattr(mcp_script, "LOCAL", False)
    monkeypatch.setattr(mcp_script, "_remote_cache", {})
    monkeypatch.setattr(mcp_script.urllib.request, "urlopen", fetch)


def test_load_chapters_names_the_ref_and_url_on_a_404(monkeypatch):
    def not_found(url: str, timeout: float) -> Any:
        raise urllib.error.HTTPError(url, 404, "Not Found", Message(), None)

    _remote(monkeypatch, not_found)
    with pytest.raises(mcp_script.DocsUnavailableError) as raised:
        mcp_script._load_chapters()
    message = str(raised.value)
    assert f"VECTORMESH_REF={mcp_script.VECTORMESH_REF}" in message
    assert f"{mcp_script.RAW_BASE}/docs/README.md" in message
    assert "404" in message


def test_startup_exits_with_one_line_without_network(monkeypatch):
    def offline(url: str, timeout: float) -> Any:
        raise urllib.error.URLError("nodename nor servname provided")

    _remote(monkeypatch, offline)
    with pytest.raises(SystemExit) as raised:
        mcp_script._startup_chapters()
    message = str(raised.value.code)
    assert message.startswith("vectormesh_mcp: cannot read the course docs")
    assert "\n" not in message
