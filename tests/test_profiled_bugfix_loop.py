import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from agency import agdata
from examples.profiled_bugfix_loop import (
    BUG_CASES,
    REPOSITORY_ROOT,
    BugCase,
    _apply_exact_replacement_tool,
    _inspect_case_tool,
    _loop_sequence_valid,
    _make_repair_skill,
    _repair_diff,
    _replace_unique,
    _run_case_tests_tool,
    _run_pytest,
    seed_cases,
    verify_case,
)


def test_bug_case_anchors_match_current_source():
    for case in BUG_CASES:
        source = (REPOSITORY_ROOT / case.target_path).read_text()
        assert source.count(case.pristine_text) == 1
        assert case.buggy_text not in source


@pytest.mark.parametrize(
    ("text", "old_text", "new_text", "message"),
    [
        ("alpha", "", "beta", "must not be empty"),
        ("alpha", "alpha", "alpha", "must differ"),
        ("alpha", "missing", "beta", "found 0"),
        ("alpha alpha", "alpha", "beta", "found 2"),
    ],
)
def test_replace_unique_rejects_unsafe_or_ambiguous_changes(text, old_text, new_text, message):
    with pytest.raises(ValueError, match=message):
        _replace_unique(text, old_text, new_text)


def test_repair_tools_are_fresh_per_parallel_skill(tmp_path):
    state = seed_cases(REPOSITORY_ROOT, tmp_path / "cases", (BUG_CASES[0],))[0]
    first = _make_repair_skill(state)
    second = _make_repair_skill(state)
    assert first is not second
    assert [tool.name for tool in first.replace_tools] == [
        "inspect_bug_case",
        "run_focused_test",
        "apply_exact_replacement",
    ]
    assert all(a is not b for a, b in zip(first.replace_tools, second.replace_tools))
    assert all(tool.run_in_subprocess is False for tool in first.replace_tools)


def test_bound_tools_reject_another_case_id(tmp_path):
    first, second = seed_cases(REPOSITORY_ROOT, tmp_path / "cases", BUG_CASES[:2])
    result = _inspect_case_tool(
        agdata(case_id=second.definition.case_id), bound_state=first
    ).to_dict()
    assert "does not match this tool's bound case" in result["error"]


def test_seeded_case_requires_red_test_before_patch_and_verifies_green(tmp_path):
    case = next(case for case in BUG_CASES if case.case_id == "camel_json")
    state = seed_cases(REPOSITORY_ROOT, tmp_path / "cases", (case,))[0]
    seeded = state.target.read_text()
    assert state.seeded_target_text == seeded

    baseline = _run_pytest(state, case.focused_test, actor="harness_baseline")
    state.baseline = baseline
    assert baseline["passed"] is False
    assert case.expected_failure_fragment in baseline["output"]

    rejected = _apply_exact_replacement_tool(
        agdata(
            case_id=case.case_id,
            old_text=case.buggy_text,
            new_text=case.pristine_text,
            failure_token="not-observed",
        )
    ).to_dict()
    assert "error" in rejected
    assert state.target.read_text() == seeded

    inspected = _inspect_case_tool(agdata(case_id=case.case_id)).to_dict()
    assert inspected["status"] == "ok"
    first_red = _run_case_tests_tool(agdata(case_id=case.case_id)).to_dict()
    non_pristine = _apply_exact_replacement_tool(
        agdata(
            case_id=case.case_id,
            old_text=case.buggy_text,
            new_text=(
                "        parsed = json.loads(s)\n"
                "        return cls(**{_camel_to_snake(k): v for k, v in parsed.items()})\n"
            ),
            failure_token=first_red["failure_token"],
        )
    ).to_dict()
    assert "controlled repair policy" in non_pristine["error"]
    assert state.target.read_text() == seeded

    focused_red = _run_case_tests_tool(agdata(case_id=case.case_id)).to_dict()
    assert focused_red["status"] == "failed"
    assert focused_red["failure_token"]

    applied = _apply_exact_replacement_tool(
        agdata(
            case_id=case.case_id,
            old_text=case.buggy_text,
            new_text=case.pristine_text,
            failure_token=focused_red["failure_token"],
        )
    ).to_dict()
    assert applied["status"] == "applied"

    focused_green = _run_case_tests_tool(agdata(case_id=case.case_id)).to_dict()
    assert focused_green["status"] == "passed"
    state.attempt_reports.append({"repair_report": "restored camelCase normalization"})
    full_verification = _run_pytest(state, case.verification_args, actor="harness_verifier")
    result = verify_case(state, full_verification)

    assert result["verified"] is True
    assert result["matches_pristine_source"] is True
    assert result["changed_python_files"] == [case.target_path]
    assert all(result["checks"].values())
    repair_diff = _repair_diff(state)
    assert f"--- seeded/{case.target_path}" in repair_diff
    assert f"+++ repaired/{case.target_path}" in repair_diff
    assert case.buggy_text.rstrip() in repair_diff
    assert case.pristine_text.rstrip() in repair_diff


def test_seed_cases_rejects_nonempty_destination(tmp_path):
    destination = tmp_path / "cases"
    destination.mkdir()
    (destination / "keep.txt").write_text("user data")
    with pytest.raises(FileExistsError, match="not empty"):
        seed_cases(REPOSITORY_ROOT, destination, (BUG_CASES[0],))
    assert (destination / "keep.txt").read_text() == "user data"


@pytest.mark.parametrize("case_id", ["../escape", "UpperCase", "has/slash"])
def test_seed_cases_rejects_unsafe_case_ids(tmp_path, case_id):
    original = BUG_CASES[0]
    unsafe = BugCase(
        case_id=case_id,
        title=original.title,
        bug_report=original.bug_report,
        target_path=original.target_path,
        focused_test=original.focused_test,
        verification_test=original.verification_test,
        pristine_text=original.pristine_text,
        buggy_text=original.buggy_text,
        expected_failure_fragment=original.expected_failure_fragment,
    )
    with pytest.raises(ValueError, match="unsafe case_id"):
        seed_cases(REPOSITORY_ROOT, tmp_path / "cases", (unsafe,))


def test_seed_cases_rejects_target_path_escape_without_mutation(tmp_path):
    victim = tmp_path / "victim.py"
    victim.write_text("sentinel = True\n")
    original = BUG_CASES[0]
    unsafe = BugCase(
        case_id="escape",
        title=original.title,
        bug_report=original.bug_report,
        target_path=str(victim),
        focused_test=original.focused_test,
        verification_test=original.verification_test,
        pristine_text="sentinel = True\n",
        buggy_text="sentinel = False\n",
        expected_failure_fragment=original.expected_failure_fragment,
    )
    with pytest.raises(ValueError, match="relative agency"):
        seed_cases(REPOSITORY_ROOT, tmp_path / "cases", (unsafe,))
    assert victim.read_text() == "sentinel = True\n"


def test_loop_sequence_requires_green_test_after_last_patch():
    events = [
        {"sequence": 1, "kind": "inspect"},
        {"sequence": 2, "kind": "test", "actor": "agent", "passed": False},
        {"sequence": 3, "kind": "patch"},
        {"sequence": 4, "kind": "test", "actor": "agent", "passed": True},
        {"sequence": 5, "kind": "patch"},
        {"sequence": 6, "kind": "test", "actor": "harness_verifier", "passed": True},
    ]
    assert _loop_sequence_valid(events) is False

    events.append({"sequence": 7, "kind": "test", "actor": "agent", "passed": True})
    assert _loop_sequence_valid(events) is True


def test_pytest_runner_uses_fixed_argv_clean_env_and_exit_code(tmp_path, monkeypatch):
    state = seed_cases(REPOSITORY_ROOT, tmp_path / "cases", (BUG_CASES[0],))[0]
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        captured.update(kwargs)
        return SimpleNamespace(returncode=1, stdout="1 passed\n", stderr="")

    monkeypatch.setenv("LLM_API_KEY", "must-not-propagate")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "must-not-propagate")
    monkeypatch.setenv("PYTEST_ADDOPTS", "--collect-only")
    monkeypatch.setattr("examples.profiled_bugfix_loop.subprocess.run", fake_run)
    result = _run_pytest(state, state.definition.focused_test, actor="test")

    assert result["passed"] is False
    assert captured["command"][:3] == [sys.executable, "-m", "pytest"]
    assert captured["command"][-1] == state.definition.focused_test
    assert captured["cwd"] == state.workspace
    assert captured["timeout"] > 0
    assert captured["check"] is False
    assert "shell" not in captured
    assert "LLM_API_KEY" not in captured["env"]
    assert "AWS_SECRET_ACCESS_KEY" not in captured["env"]
    assert "PYTEST_ADDOPTS" not in captured["env"]


def test_pytest_runner_normalizes_timeout_bytes(tmp_path, monkeypatch):
    state = seed_cases(REPOSITORY_ROOT, tmp_path / "cases", (BUG_CASES[0],))[0]

    def time_out(*_args, **_kwargs):
        raise subprocess.TimeoutExpired(
            cmd=[sys.executable, "-m", "pytest"],
            timeout=1,
            output=b"partial stdout",
            stderr=b"partial stderr",
        )

    monkeypatch.setattr("examples.profiled_bugfix_loop.subprocess.run", time_out)
    result = _run_pytest(state, state.definition.focused_test, actor="test")

    assert result["passed"] is False
    assert result["timed_out"] is True
    assert result["exit_code"] == 124
    assert "partial stdout" in result["output"]
    assert "partial stderr" in result["output"]


def test_all_case_paths_are_scoped_to_source_and_tests():
    for case in BUG_CASES:
        assert Path(case.target_path).parts[0] == "agency"
        assert Path(case.target_path).suffix == ".py"
        assert Path(case.verification_test).parts[0] == "tests"
        assert Path(case.verification_test).suffix == ".py"
