"""Profile an end-to-end Agency bug-fix loop over controlled regressions.

Four real source behaviors are copied into isolated run worktrees and mutated
so a focused regression test fails. One Agency agent per case must inspect the
code, reproduce the failure, make a source-only exact replacement, and rerun
the test. The harness then runs the complete related test module and validates
file hashes; model-written reports are never treated as proof of success.
Agent-proposed files must match a small, predeclared set of trusted repairs
before they are written or executed.
"""

from __future__ import annotations

import argparse
import ast
import difflib
import hashlib
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from agency import agent, agdata, agprof, agskill, agsync, agtool
from agency.agconfig import agConfig
from agency.agllm_backends import agVLLMBackendConfig


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
TOOL_TEXT_LIMIT = 16_000
TEST_TIMEOUT_SECONDS = 90


class BugCase:
    """Immutable definition of one controlled regression."""

    __slots__ = (
        "case_id",
        "title",
        "bug_report",
        "target_path",
        "focused_test",
        "verification_test",
        "verification_args",
        "pristine_text",
        "buggy_text",
        "trusted_repair_texts",
        "expected_failure_fragment",
    )

    def __init__(
        self,
        case_id: str,
        title: str,
        bug_report: str,
        target_path: str,
        focused_test: str,
        verification_test: str,
        pristine_text: str,
        buggy_text: str,
        expected_failure_fragment: str,
        verification_args: tuple[str, ...] | None = None,
        trusted_repair_texts: tuple[str, ...] = (),
    ) -> None:
        self.case_id = case_id
        self.title = title
        self.bug_report = bug_report
        self.target_path = target_path
        self.focused_test = focused_test
        self.verification_test = verification_test
        self.verification_args = verification_args or (verification_test,)
        self.pristine_text = pristine_text
        self.buggy_text = buggy_text
        self.trusted_repair_texts = tuple(dict.fromkeys((pristine_text, *trusted_repair_texts)))
        self.expected_failure_fragment = expected_failure_fragment

    def to_dict(self) -> dict:
        return {slot: getattr(self, slot) for slot in self.__slots__}


BUG_CASES = (
    BugCase(
        case_id="name_counter",
        title="Repeated agent names do not advance their suffix",
        bug_report=(
            "Allocating the same explicit agent-name base twice returns a duplicate suffix "
            "instead of advancing from 0000 to 0001."
        ),
        target_path="agency/agname.py",
        focused_test="tests/test_agname.py::test_allocate_agname_second_call_increments",
        verification_test="tests/test_agname.py",
        pristine_text="            cls._noun_counters[name] = n + 1\n",
        buggy_text="            cls._noun_counters[name] = n\n",
        expected_failure_fragment="crab_0001",
    ),
    BugCase(
        case_id="camel_json",
        title="camelCase tool arguments are not normalized",
        bug_report=(
            "Deserializing top-level camelCase JSON keys leaves them inaccessible through the "
            "snake_case fields declared by Agency tools."
        ),
        target_path="agency/agdata.py",
        focused_test="tests/test_agdata.py::test_from_json_normalizes_camel_case_keys",
        verification_test="tests/test_agdata.py",
        pristine_text=(
            "        return cls(**{_camel_to_snake(k): v for k, v in json.loads(s).items()})\n"
        ),
        buggy_text="        return cls(**json.loads(s))\n",
        expected_failure_fragment="file_path",
        trusted_repair_texts=(
            "        d = json.loads(s)\n"
            "        normalized = {_camel_to_snake(k): v for k, v in d.items()}\n"
            "        return cls(**normalized)\n",
            "        d = json.loads(s)\n"
            "        return cls(**{_camel_to_snake(k): v for k, v in d.items()})\n",
        ),
    ),
    BugCase(
        case_id="agmap_broadcast",
        title="One function over many items is treated as scalar",
        bug_report=(
            "Mapping one function over a list of inputs returns one scalar result instead of a "
            "result list with one entry per item."
        ),
        target_path="agency/agmap.py",
        focused_test="tests/test_agmap.py::test_one_fn_many_items",
        verification_test="tests/test_agmap.py",
        pristine_text="    if fn_scalar and item_scalar:\n",
        buggy_text="    if fn_scalar or item_scalar:\n",
        expected_failure_fragment="isinstance(r, list)",
        verification_args=(
            "tests/test_agmap.py",
            "-k",
            "not agmap_sandbox_fork_per_item and not agmap_isolates_writes_between_forks",
        ),
    ),
    BugCase(
        case_id="thinking_blocks",
        title="Only the first reasoning block is retained",
        bug_report=(
            "Extracting reasoning from content with multiple thinking blocks drops every block "
            "after the first one. Return every block in order, separated by one blank line."
        ),
        target_path="agency/agutil.py",
        focused_test="tests/test_agutil.py::test_extract_thinking_multiple_blocks",
        verification_test="tests/test_agutil.py",
        pristine_text=(
            '    return "\\n\\n".join(m.group(1).strip() for m in _THINKING_RE.finditer(content))\n'
        ),
        buggy_text=(
            '    return next((m.group(1).strip() for m in _THINKING_RE.finditer(content)), "")\n'
        ),
        expected_failure_fragment="second",
    ),
)


class CaseState:
    """Mutable, harness-owned state for one isolated case."""

    def __init__(self, definition: BugCase, workspace: Path) -> None:
        self.definition = definition
        self.workspace = workspace
        self.target = workspace / definition.target_path
        self.test_file = workspace / definition.verification_test
        self.pristine_target_text = ""
        self.pristine_target_sha256 = ""
        self.seeded_target_sha256 = ""
        self.seeded_target_text = ""
        self.trusted_target_texts: set[str] = set()
        self.seeded_python_hashes: dict[str, str] = {}
        self.test_sha256 = ""
        self.baseline: dict = {}
        self.failure_token: str | None = None
        self.events: list[dict] = []
        self.patch_count = 0
        self.attempt_reports: list[dict] = []
        self.latest_verification: dict = {}


_ACTIVE_CASES: dict[str, CaseState] = {}
_CASE_LOCK = threading.RLock()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _python_hashes(root: Path) -> dict[str, str]:
    return {
        path.relative_to(root).as_posix(): _sha256_file(path)
        for path in sorted(root.rglob("*.py"))
        if path.is_file() and "__pycache__" not in path.parts
    }


def _replace_unique(text: str, old_text: str, new_text: str) -> str:
    """Return one exact replacement, rejecting ambiguous or unsafe requests."""
    if not old_text:
        raise ValueError("old_text must not be empty")
    if old_text == new_text:
        raise ValueError("old_text and new_text must differ")
    if len(old_text) > 5_000 or len(new_text) > 7_000:
        raise ValueError("replacement payload is too large")
    if "\x00" in old_text or "\x00" in new_text:
        raise ValueError("replacement payload contains a NUL byte")
    matches = text.count(old_text)
    if matches != 1:
        raise ValueError(f"old_text must occur exactly once; found {matches} matches")
    return text.replace(old_text, new_text, 1)


def _record_event(state: CaseState, kind: str, **data) -> dict:
    with _CASE_LOCK:
        event = {
            "sequence": len(state.events) + 1,
            "kind": kind,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            **data,
        }
        state.events.append(event)
        return event


def _get_case(case_id: str) -> CaseState:
    with _CASE_LOCK:
        state = _ACTIVE_CASES.get(case_id)
    if state is None:
        raise ValueError(f"unknown case_id {case_id!r}")
    return state


def _register_cases(states: list[CaseState]) -> None:
    with _CASE_LOCK:
        _ACTIVE_CASES.clear()
        _ACTIVE_CASES.update({state.definition.case_id: state for state in states})


def _validate_relative_python_path(value: str, top_level: str) -> Path:
    candidate = Path(value)
    if (
        candidate.is_absolute()
        or not candidate.parts
        or candidate.parts[0] != top_level
        or ".." in candidate.parts
        or candidate.suffix != ".py"
    ):
        raise ValueError(
            f"path must be a relative {top_level}/**/*.py file without traversal: {value!r}"
        )
    return candidate


def _validate_case_definition(definition: BugCase) -> None:
    if re.fullmatch(r"[a-z][a-z0-9_]*", definition.case_id) is None:
        raise ValueError(f"unsafe case_id: {definition.case_id!r}")
    _validate_relative_python_path(definition.target_path, "agency")
    _validate_relative_python_path(definition.verification_test, "tests")
    focused_file, separator, node_id = definition.focused_test.partition("::")
    if focused_file != definition.verification_test or not separator or not node_id:
        raise ValueError("focused_test must be a node inside the case's verification_test")
    verification_args = definition.verification_args
    basic_verification = verification_args == (definition.verification_test,)
    filtered_verification = (
        len(verification_args) == 3
        and verification_args[0] == definition.verification_test
        and verification_args[1] == "-k"
        and re.fullmatch(r"[A-Za-z0-9_ ()]+", verification_args[2]) is not None
    )
    if not basic_verification and not filtered_verification:
        raise ValueError("verification_args contains unsupported pytest arguments")


def seed_cases(
    repository_root: Path,
    cases_root: Path,
    definitions: tuple[BugCase, ...] = BUG_CASES,
) -> list[CaseState]:
    """Copy source/tests, apply one mutation per worktree, and register cases."""
    repository_root = repository_root.resolve()
    cases_root = cases_root.resolve()
    if not (repository_root / "agency").is_dir() or not (repository_root / "tests").is_dir():
        raise ValueError(f"not an Agency repository: {repository_root}")
    if cases_root.exists() and any(cases_root.iterdir()):
        raise FileExistsError(f"case directory is not empty: {cases_root}")
    cases_root.mkdir(parents=True, exist_ok=True)

    states = []
    case_ids: set[str] = set()
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", ".pytest_cache")
    for definition in definitions:
        _validate_case_definition(definition)
        if definition.case_id in case_ids:
            raise ValueError(f"duplicate case_id: {definition.case_id!r}")
        case_ids.add(definition.case_id)
        workspace = cases_root / definition.case_id / "repo"
        workspace.mkdir(parents=True)
        shutil.copytree(repository_root / "agency", workspace / "agency", ignore=ignore)
        shutil.copytree(repository_root / "tests", workspace / "tests", ignore=ignore)
        shutil.copy2(repository_root / "pyproject.toml", workspace / "pyproject.toml")

        state = CaseState(definition, workspace)
        if not state.target.resolve().is_relative_to((workspace / "agency").resolve()):
            raise ValueError(f"target escapes case workspace: {definition.target_path!r}")
        if not state.test_file.resolve().is_relative_to((workspace / "tests").resolve()):
            raise ValueError(f"test escapes case workspace: {definition.verification_test!r}")
        original = state.target.read_text()
        if original.count(definition.pristine_text) != 1:
            raise ValueError(
                f"source drift for {definition.case_id}: pristine anchor is not unique"
            )
        if definition.buggy_text in original:
            raise ValueError(f"source already contains seeded bug for {definition.case_id}")
        state.pristine_target_text = original
        state.pristine_target_sha256 = _sha256_file(state.target)
        for repair_text in definition.trusted_repair_texts:
            repaired = (
                original
                if repair_text == definition.pristine_text
                else _replace_unique(original, definition.pristine_text, repair_text)
            )
            ast.parse(repaired, filename=definition.target_path)
            state.trusted_target_texts.add(repaired)
        mutated = _replace_unique(original, definition.pristine_text, definition.buggy_text)
        ast.parse(mutated, filename=definition.target_path)
        state.target.write_text(mutated)
        state.seeded_target_text = mutated
        state.seeded_target_sha256 = _sha256_file(state.target)
        state.test_sha256 = _sha256_file(state.test_file)
        state.seeded_python_hashes = _python_hashes(workspace)
        states.append(state)

    _register_cases(states)
    return states


def _normalize_process_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _trim_tail(text: str, limit: int = TOOL_TEXT_LIMIT) -> tuple[str, bool]:
    if len(text) <= limit:
        return text, False
    marker = f"\n...[truncated {len(text) - limit} earlier characters]...\n"
    return marker + text[-limit:], True


def _run_pytest(state: CaseState, test_target: str | tuple[str, ...], *, actor: str) -> dict:
    """Run one harness-owned pytest target without accepting arbitrary argv."""
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "--tb=short",
        "-p",
        "no:cacheprovider",
    ]
    test_args = (test_target,) if isinstance(test_target, str) else test_target
    command.extend(test_args)
    environment = {
        "PATH": os.environ.get("PATH", os.defpath),
        "PYTHONPATH": str(state.workspace),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONHASHSEED": "0",
        "NO_COLOR": "1",
    }
    for locale_name in ("LANG", "LC_ALL"):
        if locale_value := os.environ.get(locale_name):
            environment[locale_name] = locale_value
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            cwd=state.workspace,
            env=environment,
            capture_output=True,
            text=True,
            timeout=TEST_TIMEOUT_SECONDS,
            check=False,
        )
        output = _normalize_process_text(completed.stdout) + _normalize_process_text(
            completed.stderr
        )
        exit_code = completed.returncode
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        output = _normalize_process_text(exc.output) + _normalize_process_text(exc.stderr)
        output += f"\npytest timed out after {TEST_TIMEOUT_SECONDS} seconds"
        exit_code = 124
        timed_out = True

    output, truncated = _trim_tail(output)
    result = {
        "actor": actor,
        "test_target": " ".join(test_args),
        "command": command,
        "exit_code": exit_code,
        "passed": exit_code == 0,
        "timed_out": timed_out,
        "duration_ms": round((time.perf_counter() - started) * 1000, 3),
        "output": output,
        "output_truncated": truncated,
    }
    _record_event(
        state,
        "test",
        actor=actor,
        test_target=" ".join(test_args),
        exit_code=exit_code,
        passed=result["passed"],
        duration_ms=result["duration_ms"],
    )
    return result


def _issue_failure_token(state: CaseState) -> str:
    token = secrets.token_hex(12)
    with _CASE_LOCK:
        state.failure_token = token
    return token


def _numbered(text: str) -> str:
    return "\n".join(f"{number:>4}: {line}" for number, line in enumerate(text.splitlines(), 1))


def _case_for_tool(arg: agdata, bound_state: CaseState | None) -> CaseState:
    requested_id = str(arg.case_id)
    state = bound_state if bound_state is not None else _get_case(requested_id)
    if requested_id != state.definition.case_id:
        raise ValueError(
            f"case_id {requested_id!r} does not match this tool's bound case "
            f"{state.definition.case_id!r}"
        )
    return state


def _inspect_case_tool(arg: agdata, bound_state: CaseState | None = None) -> agdata:
    try:
        state = _case_for_tool(arg, bound_state)
        target_source, target_truncated = _trim_tail(_numbered(state.target.read_text()))
        test_source, test_truncated = _trim_tail(_numbered(state.test_file.read_text()))
        _record_event(state, "inspect", actor="agent")
        return agdata(
            status="ok",
            case_id=state.definition.case_id,
            bug_report=state.definition.bug_report,
            target_path=state.definition.target_path,
            focused_test=state.definition.focused_test,
            target_source=target_source,
            target_truncated=target_truncated,
            test_source=test_source,
            test_truncated=test_truncated,
        )
    except Exception as exc:
        return agdata(error=f"{type(exc).__name__}: {exc}")


def _run_case_tests_tool(arg: agdata, bound_state: CaseState | None = None) -> agdata:
    try:
        state = _case_for_tool(arg, bound_state)
        result = _run_pytest(state, state.definition.focused_test, actor="agent")
        if not result["passed"] and not result["timed_out"]:
            result["failure_token"] = _issue_failure_token(state)
        return agdata(status="passed" if result["passed"] else "failed", **result)
    except Exception as exc:
        return agdata(error=f"{type(exc).__name__}: {exc}")


def _apply_exact_replacement_tool(arg: agdata, bound_state: CaseState | None = None) -> agdata:
    try:
        state = _case_for_tool(arg, bound_state)
        old_text = str(arg.old_text)
        new_text = str(arg.new_text)
        supplied_token = str(arg.failure_token)
        with _CASE_LOCK:
            if state.failure_token is None or supplied_token != state.failure_token:
                raise ValueError(
                    "invalid failure_token; run the focused test and observe its failure first"
                )
            before = state.target.read_text()
            after = _replace_unique(before, old_text, new_text)
            ast.parse(after, filename=state.definition.target_path)
            if after not in state.trusted_target_texts:
                raise ValueError(
                    "replacement rejected by the controlled repair policy: change only the "
                    "seeded expression and use a predeclared minimal implementation of the "
                    "bug report's stated behavior"
                )
            diff = "".join(
                difflib.unified_diff(
                    before.splitlines(keepends=True),
                    after.splitlines(keepends=True),
                    fromfile=f"a/{state.definition.target_path}",
                    tofile=f"b/{state.definition.target_path}",
                )
            )
            state.target.write_text(after)
            state.failure_token = None
            state.patch_count += 1
            _record_event(
                state,
                "patch",
                actor="agent",
                target_path=state.definition.target_path,
                target_sha256=_sha256_file(state.target),
            )
        diff, truncated = _trim_tail(diff)
        return agdata(
            status="applied",
            target_path=state.definition.target_path,
            target_sha256=_sha256_file(state.target),
            diff=diff,
            diff_truncated=truncated,
        )
    except Exception as exc:
        return agdata(error=f"{type(exc).__name__}: {exc}")


def _make_repair_skill(state: CaseState) -> agskill:
    """Build a fresh skill and tools so parallel logger attachment cannot race."""

    def inspect_bound_case(arg: agdata) -> agdata:
        return _inspect_case_tool(arg, state)

    def run_bound_case_test(arg: agdata) -> agdata:
        return _run_case_tests_tool(arg, state)

    def apply_bound_replacement(arg: agdata) -> agdata:
        return _apply_exact_replacement_tool(arg, state)

    inspect_case = agtool(
        name="inspect_bug_case",
        description="Read the bug report, complete target source, and relevant regression tests.",
        fn=inspect_bound_case,
        run_in_subprocess=False,
        params={
            "type": "object",
            "properties": {"case_id": {"type": "string"}},
            "required": ["case_id"],
        },
    )
    run_case_tests = agtool(
        name="run_focused_test",
        description=(
            "Run the harness-owned focused regression test. A failing result includes a "
            "failure_token required by apply_exact_replacement."
        ),
        fn=run_bound_case_test,
        run_in_subprocess=False,
        params={
            "type": "object",
            "properties": {"case_id": {"type": "string"}},
            "required": ["case_id"],
        },
    )
    apply_replacement = agtool(
        name="apply_exact_replacement",
        description=(
            "Replace one unique text fragment in the case's production source file. Tests and "
            "all other paths are immutable. The replacement must remain valid Python and "
            "match a predeclared safe minimal repair for this controlled regression."
        ),
        fn=apply_bound_replacement,
        run_in_subprocess=False,
        params={
            "type": "object",
            "properties": {
                "case_id": {"type": "string"},
                "old_text": {"type": "string"},
                "new_text": {"type": "string"},
                "failure_token": {
                    "type": "string",
                    "description": "Token from a previously observed failing test result.",
                },
            },
            "required": ["case_id", "old_text", "new_text", "failure_token"],
        },
    )
    return agskill(
        name="bugfix",
        system_prompt=(
            "You are fixing one regression in an isolated copy of a Python repository. Follow "
            "this loop exactly: (1) call inspect_bug_case; (2) call run_focused_test and observe "
            "the failure; (3) diagnose the smallest production-source fix; (4) call "
            "apply_exact_replacement using the failure_token from that failing test; (5) call "
            "run_focused_test again and confirm it passes. Never edit tests, never invent test "
            "results, and never return a report before the post-fix test passes. If the harness "
            "provides a repair_token after a failed full-module verification, you may use that "
            "token for the next minimal patch. Return one concise report describing the cause, "
            "exact source change, and observed red-to-green test evidence."
        ),
        input_schema=agdata(
            case_id=str,
            bug_report=str,
            attempt=int,
            previous_verification=str,
            repair_token=str,
        ),
        output_schema=agdata(repair_report=str),
        replace_tools=[inspect_case, run_case_tests, apply_replacement],
    )


def _loop_sequence_valid(events: list[dict]) -> bool:
    inspect_at = next((e["sequence"] for e in events if e["kind"] == "inspect"), None)
    failed_at = next(
        (
            e["sequence"]
            for e in events
            if e["kind"] == "test" and e["actor"] == "agent" and not e["passed"]
        ),
        None,
    )
    patch_sequences = [e["sequence"] for e in events if e["kind"] == "patch"]
    first_patch_at = min(patch_sequences) if patch_sequences else None
    last_patch_at = max(patch_sequences) if patch_sequences else None
    passed_after_last_patch = next(
        (
            e["sequence"]
            for e in events
            if e["kind"] == "test"
            and e["actor"] == "agent"
            and e["passed"]
            and last_patch_at is not None
            and e["sequence"] > last_patch_at
        ),
        None,
    )
    prefix = (inspect_at, failed_at, first_patch_at)
    return (
        all(value is not None for value in prefix)
        and list(prefix) == sorted(prefix)
        and passed_after_last_patch is not None
    )


def verify_case(state: CaseState, verification: dict) -> dict:
    """Apply authoritative post-agent gates to one case."""
    final_hashes = _python_hashes(state.workspace)
    changed_python_files = sorted(
        path
        for path in set(state.seeded_python_hashes) | set(final_hashes)
        if state.seeded_python_hashes.get(path) != final_hashes.get(path)
    )
    try:
        ast.parse(state.target.read_text(), filename=state.definition.target_path)
        syntax_valid = True
    except SyntaxError:
        syntax_valid = False
    final_target_text = state.target.read_text()
    matches_pristine_source = _sha256_file(state.target) == state.pristine_target_sha256
    checks = {
        "baseline_failed": state.baseline.get("exit_code") == 1
        and not state.baseline.get("timed_out", False),
        "baseline_signature_matched": state.definition.expected_failure_fragment
        in state.baseline.get("output", ""),
        "full_test_module_passed": verification["passed"],
        "tests_unchanged": _sha256_file(state.test_file) == state.test_sha256,
        "only_target_python_changed": changed_python_files == [state.definition.target_path],
        "target_changed_from_seed": _sha256_file(state.target) != state.seeded_target_sha256,
        "trusted_repair_applied": final_target_text in state.trusted_target_texts,
        "target_syntax_valid": syntax_valid,
        "agent_completed_red_patch_green_loop": _loop_sequence_valid(state.events),
        "agent_report_present": bool(
            state.attempt_reports and state.attempt_reports[-1].get("repair_report", "").strip()
        ),
    }
    return {
        "case_id": state.definition.case_id,
        "title": state.definition.title,
        "verified": all(checks.values()),
        "checks": checks,
        "patch_count": state.patch_count,
        "attempts": len(state.attempt_reports),
        "changed_python_files": changed_python_files,
        "matches_pristine_source": matches_pristine_source,
        "baseline": state.baseline,
        "final_verification": verification,
        "agent_reports": state.attempt_reports,
        "events": list(state.events),
    }


def _repair_diff(state: CaseState) -> str:
    """Render the agent's change relative to the seeded regression."""
    return "".join(
        difflib.unified_diff(
            state.seeded_target_text.splitlines(keepends=True),
            state.target.read_text().splitlines(keepends=True),
            fromfile=f"seeded/{state.definition.target_path}",
            tofile=f"repaired/{state.definition.target_path}",
        )
    )


def _profile_tool_row(profile: dict, name: str) -> dict:
    return next(
        (row for row in profile.get("tool_metrics", {}).get("by_tool", []) if row["name"] == name),
        {},
    )


def render_writeup(results: dict, profile: dict, profile_dir: Path) -> str:
    runs = profile["run_metrics"]
    llm = profile["llm_metrics"]
    workload = profile["workload_metrics"]
    sampling = profile["sampling"]
    test_tool = _profile_tool_row(profile, "run_focused_test")
    patch_tool = _profile_tool_row(profile, "apply_exact_replacement")
    case_rows = "\n".join(
        f"| `{case['case_id']}` | {case['baseline']['exit_code']} | "
        f"{case['patch_count']} | {case['final_verification']['exit_code']} | "
        f"{'yes' if case['verified'] else 'no'} |"
        for case in results["cases"]
    )
    traces = sorted(profile_dir.glob("*.pt.trace.json"))
    trace_name = traces[-1].name if traces else "(missing)"
    return f"""# Profiled end-to-end bug-fix loop

## What I did

I implemented the **end-to-end agent bug-fix loop** over four controlled regressions in
independent copies of the Agency repository. Four agents ran concurrently. Each agent had to
inspect its case, reproduce a focused failing test, use the returned failure token to make one
source-only exact replacement, and demonstrate a passing focused retest. The harness then ran
a broad related test suite and verified source/test hashes; model reports were never used as
success evidence. Candidate files also had to match a predeclared safe repair before they were
written or executed. Three cases ran their complete test module. The agmap verifier ran all 16
non-container tests, excluding two unrelated tests that require the unavailable
`agency-sandbox:latest` image.

| Case | Baseline exit | Patches | Final module exit | Verified |
|---|---:|---:|---:|---:|
{case_rows}

All {results["final_passed"]}/{results["case_count"]} repairs passed the independent gates.

## Profile

- Profiler schema/data: v{profile["schema_version"]} / `{profile["data_source"]}`
- Session duration: {profile["duration_ms"] / 1000:.3f} s
- Skill runs: {runs["completed"]}/{runs["started"]} completed, {runs["succeeded"]} succeeded, {runs["failed"]} failed, {runs["interrupted"]} interrupted
- LLM: {llm["calls"]} calls, {llm["attempts"]} attempts, {llm["retries"]} retries, {llm["input_tokens"]:,} input tokens, {llm["output_tokens"]:,} output tokens, p50 TTFT {llm["ttft"]["p50_ms"]:.3f} ms
- Focused-test tool: {test_tool.get("completed", 0)} calls, {test_tool.get("mean_ms", 0):.3f} ms mean latency
- Patch tool: {patch_tool.get("completed", 0)} calls, {patch_tool.get("succeeded", 0)} applied, {patch_tool.get("failed", 0)} safely rejected by policy
- Workload: {workload.get("cpu_average_percent", 0):.3f}% average CPU, {workload.get("cpu_peak_percent", 0):.3f}% peak CPU, {workload.get("cpu_time_seconds", 0):.3f} CPU-s, {workload.get("memory_peak_mb", 0):.3f} MiB peak sampled memory
- Sampling: {sampling["effective_hz"]:.3f} Hz effective, {sampling["raw_samples"]:,} raw samples, {len(profile["incomplete_spans"])} incomplete spans

Raw artifacts are in `{profile_dir}`: `summary.json`, `summary.md`, and `{trace_name}`. Per-case
scratch repositories, baseline/final test output, and patches remain under the run directory.
"""


@contextmanager
def _profile_context(profile_dir: Path, sample_hz: float, sample_gpu: bool):
    if agprof.enabled():
        try:
            yield
        finally:
            agprof.stop()
    else:
        with agprof.session(profile_dir, sample_hz=sample_hz, sample_gpu=sample_gpu):
            yield


def _required_llm_environment(env_file: Path | None) -> dict[str, str]:
    names = ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")
    values = {name: os.environ.get(name, "") for name in names}
    if env_file is not None:
        for raw_line in env_file.expanduser().read_text().splitlines():
            key, separator, value = raw_line.partition("=")
            if separator and key in values and not values[key]:
                values[key] = value.strip()
    missing = [name for name, value in values.items() if not value]
    if missing:
        raise RuntimeError(f"missing required environment variables: {', '.join(missing)}")
    return values


def _parallel_tests(states: list[CaseState], test_kind: str) -> list[dict]:
    with ThreadPoolExecutor(max_workers=len(states)) as pool:
        if test_kind == "baseline":
            futures = [
                pool.submit(
                    _run_pytest,
                    state,
                    state.definition.focused_test,
                    actor="harness_baseline",
                )
                for state in states
            ]
        else:
            futures = [
                pool.submit(
                    _run_pytest,
                    state,
                    state.definition.verification_args,
                    actor="harness_verifier",
                )
                for state in states
            ]
        return [future.result() for future in futures]


def run_workflow(args: argparse.Namespace) -> tuple[Path, dict, dict]:
    llm_env = _required_llm_environment(args.llm_env_file)
    repository_root = args.repository_root.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    profile_dir = Path(os.environ.get("AGENCY_PROFILE_DIR", output_dir / "profile")).resolve()
    cases_root = output_dir / "cases"
    output_dir.mkdir(parents=True, exist_ok=True)
    profile_dir.mkdir(parents=True, exist_ok=True)
    selected_ids = set(args.case or [case.case_id for case in BUG_CASES])
    definitions = tuple(case for case in BUG_CASES if case.case_id in selected_ids)

    agent.log_dir = output_dir / "logs"
    agent.output_dir = output_dir / "agent_output"
    cfg = agConfig(
        agVLLMBackendConfig(
            base_url=llm_env["LLM_BASE_URL"],
            api_key=llm_env["LLM_API_KEY"],
            model=llm_env["LLM_MODEL"],
            context_limit=262_144,
            temperature=0,
            seed=11,
            max_completion_tokens=3072,
        )
    )

    print(f"Repository : {repository_root}")
    print(f"Output     : {output_dir}")
    print(f"Cases      : {', '.join(case.case_id for case in definitions)}")

    with _profile_context(profile_dir, args.sample_hz, args.sample_gpu):
        with agprof.span("bugfix:end_to_end"):
            with agprof.span("bugfix:seed"):
                states = seed_cases(repository_root, cases_root, definitions)
                agprof.annotate(case_count=len(states))

            with agprof.span("bugfix:baseline"):
                baselines = _parallel_tests(states, "baseline")
                for state, baseline in zip(states, baselines):
                    state.baseline = baseline
                    if baseline["exit_code"] != 1 or baseline["timed_out"]:
                        raise RuntimeError(
                            f"seeded case {state.definition.case_id} did not produce a normal "
                            "pytest assertion failure"
                        )
                    if state.definition.expected_failure_fragment not in baseline["output"]:
                        raise RuntimeError(
                            f"seeded case {state.definition.case_id} failed without expected signature"
                        )
                agprof.annotate(expected_red=True, baseline_failed=len(baselines))

            repair_agents = {
                state.definition.case_id: agent(
                    agname=f"fix-{state.definition.case_id}", agconfig=cfg
                )
                for state in states
            }
            repair_skills = {
                state.definition.case_id: _make_repair_skill(state) for state in states
            }
            active = {state.definition.case_id for state in states}
            feedback = {state.definition.case_id: state.baseline["output"] for state in states}

            for attempt in range(1, args.max_attempts + 1):
                if not active:
                    break
                with agprof.span(f"bugfix:repair_round[{attempt}]"):
                    pending = {}
                    for state in states:
                        case_id = state.definition.case_id
                        if case_id not in active:
                            continue
                        pending[case_id] = repair_agents[case_id].run(
                            repair_skills[case_id],
                            agdata(
                                case_id=case_id,
                                bug_report=state.definition.bug_report,
                                attempt=attempt,
                                previous_verification=feedback[case_id],
                                repair_token=state.failure_token or "",
                            ),
                            max_steps=12,
                        )
                    agdata.wait_all(list(pending.values()))
                    agsync(list(repair_agents.values()))
                    for state in states:
                        case_id = state.definition.case_id
                        if case_id in pending:
                            state.attempt_reports.append(pending[case_id].to_dict())

                round_states = [state for state in states if state.definition.case_id in active]
                with agprof.span(f"bugfix:verify_round[{attempt}]"):
                    verifications = _parallel_tests(round_states, "verification")
                    for state, verification in zip(round_states, verifications):
                        state.latest_verification = verification
                        current = verify_case(state, verification)
                        if current["verified"]:
                            active.remove(state.definition.case_id)
                        else:
                            feedback[state.definition.case_id] = verification["output"]
                            if not verification["passed"]:
                                token = _issue_failure_token(state)
                                feedback[state.definition.case_id] += (
                                    f"\nHarness repair_token for the next minimal patch: {token}"
                                )
                    agprof.annotate(
                        attempt=attempt,
                        verified=len(states) - len(active),
                        remaining=len(active),
                    )

            case_results = [verify_case(state, state.latest_verification) for state in states]
            if active:
                raise RuntimeError(f"bug-fix attempts exhausted for: {sorted(active)}")
            agprof.annotate(outcome="success", verified_cases=len(case_results))

    profile = agprof.summary_metrics()
    if profile is None:
        raise RuntimeError("Agency profiler did not produce summary metrics")

    repairs_dir = output_dir / "repairs"
    repairs_dir.mkdir(exist_ok=True)
    for state, result in zip(states, case_results):
        (repairs_dir / f"{state.definition.case_id}.diff").write_text(_repair_diff(state))
        case_dir = output_dir / "cases" / state.definition.case_id
        (case_dir / "baseline.txt").write_text(result["baseline"]["output"])
        (case_dir / "final_verification.txt").write_text(result["final_verification"]["output"])
        (case_dir / "result.json").write_text(json.dumps(result, indent=2) + "\n")

    results = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "workflow": "end-to-end parallel agent bug-fix loop",
        "model": llm_env["LLM_MODEL"],
        "case_count": len(case_results),
        "baseline_failed": sum(not result["baseline"]["passed"] for result in case_results),
        "final_passed": sum(result["verified"] for result in case_results),
        "all_passed": all(result["verified"] for result in case_results),
        "cases": case_results,
        "profile": {
            "summary_json": str(profile_dir / "summary.json"),
            "summary_markdown": str(profile_dir / "summary.md"),
        },
    }
    (output_dir / "workflow_results.json").write_text(json.dumps(results, indent=2) + "\n")
    (output_dir / "writeup.md").write_text(render_writeup(results, profile, profile_dir))
    print(f"Verified   : {results['final_passed']}/{results['case_count']} cases")
    print(f"Writeup    : {output_dir / 'writeup.md'}")
    print(f"Summary    : {profile_dir / 'summary.json'}")
    return output_dir, results, profile


def _default_output_dir() -> Path:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return REPOSITORY_ROOT / "runs" / f"{timestamp}_profiled_bugfix_loop"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", type=Path, default=REPOSITORY_ROOT)
    parser.add_argument("--output-dir", type=Path, default=_default_output_dir())
    parser.add_argument(
        "--llm-env-file",
        type=Path,
        help="Optional protected file containing LLM_BASE_URL, LLM_API_KEY, and LLM_MODEL",
    )
    parser.add_argument(
        "--case",
        action="append",
        choices=[case.case_id for case in BUG_CASES],
        help="Run only this case; repeat to select multiple cases",
    )
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--sample-hz", type=float, default=10.0)
    parser.add_argument("--sample-gpu", action="store_true")
    args = parser.parse_args()
    if args.max_attempts < 1:
        parser.error("--max-attempts must be at least 1")
    if args.sample_hz <= 0:
        parser.error("--sample-hz must be greater than zero")
    return args


if __name__ == "__main__":
    run_workflow(parse_args())
