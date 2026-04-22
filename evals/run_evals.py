from __future__ import annotations

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from custom_layer.assistant import CustomAssistant  # noqa: E402


def main() -> int:
    cases_path = Path(__file__).resolve().parent / "cases.json"
    results_dir = Path(__file__).resolve().parent / "results"
    latest_report_path = results_dir / "latest.json"
    history_report_path = results_dir / "history.jsonl"

    cases = json.loads(cases_path.read_text(encoding="utf-8"))

    passed = 0
    case_results: list[dict[str, object]] = []
    run_started = datetime.now(timezone.utc)
    run_started_perf = time.perf_counter()

    original_memory_store_path = os.environ.get("MEMORY_STORE_PATH")

    for index, case in enumerate(cases, start=1):
        case_started = time.perf_counter()
        memory_path = ROOT / "evals" / f".tmp_memory_case_{index}.json"
        if memory_path.exists():
            memory_path.unlink()
        os.environ["MEMORY_STORE_PATH"] = str(memory_path)

        assistant = CustomAssistant()
        conversation = case.get("conversation")
        if conversation:
            result = None
            for message in conversation:
                result = assistant.respond(message)
            assert result is not None
        else:
            result = assistant.respond(case["input"])

        ok_target = result.route.target == case["expected_target"]
        ok_tool = result.route.tool_name == case["expected_tool"]
        expected_fragment = case.get("expect_contains", "")
        ok_contains = expected_fragment.lower() in result.answer.lower()
        expected_source_prefix = case.get("expected_source_prefix", "")
        ok_source = result.source.startswith(expected_source_prefix)
        expected_source_contains = case.get("expected_source_contains")
        ok_source_contains = (
            True
            if expected_source_contains is None
            else expected_source_contains in result.source
        )

        min_confidence = case.get("min_confidence")
        max_confidence = case.get("max_confidence")
        ok_min_confidence = (
            True if min_confidence is None else result.confidence >= min_confidence
        )
        ok_max_confidence = (
            True if max_confidence is None else result.confidence <= max_confidence
        )

        expected_plan_steps = case.get("expected_plan_steps")
        expected_plan_stopped_early = case.get("expected_plan_stopped_early")
        min_memory_hits = case.get("min_memory_hits")
        ok_min_memory_hits = (
            True if min_memory_hits is None else result.memory_hits >= min_memory_hits
        )
        max_context_messages = case.get("max_context_messages")
        ok_max_context_messages = (
            True
            if max_context_messages is None
            else result.context_messages_used <= max_context_messages
        )
        expected_safety_blocked = case.get("expected_safety_blocked")
        ok_safety_blocked = (
            True
            if expected_safety_blocked is None
            else result.safety_blocked == expected_safety_blocked
        )
        expected_confirmation_required = case.get("expected_confirmation_required")
        ok_confirmation_required = (
            True
            if expected_confirmation_required is None
            else result.confirmation_required == expected_confirmation_required
        )
        expected_safety_reason_contains = case.get("expected_safety_reason_contains")
        ok_safety_reason_contains = (
            True
            if expected_safety_reason_contains is None
            else expected_safety_reason_contains in result.safety_reason
        )
        ok_plan_steps = (
            True
            if expected_plan_steps is None
            else result.plan_steps_executed == expected_plan_steps
        )
        ok_plan_stopped_early = (
            True
            if expected_plan_stopped_early is None
            else result.plan_stopped_early == expected_plan_stopped_early
        )

        ok = (
            ok_target
            and ok_tool
            and ok_contains
            and ok_source
            and ok_source_contains
            and ok_min_confidence
            and ok_max_confidence
            and ok_plan_steps
            and ok_plan_stopped_early
            and ok_min_memory_hits
            and ok_max_context_messages
            and ok_safety_blocked
            and ok_confirmation_required
            and ok_safety_reason_contains
        )
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {case['name']}")

        case_duration_ms = round((time.perf_counter() - case_started) * 1000, 2)
        case_results.append(
            {
                "name": case["name"],
                "status": status,
                "duration_ms": case_duration_ms,
                "route_target": result.route.target,
                "source": result.source,
                "confidence": result.confidence,
            }
        )

        if not ok:
            input_display = case.get("input", case.get("conversation", []))
            print(f"  input: {input_display}")
            print(
                f"  expected_target: {case['expected_target']}, got: {result.route.target}"
            )
            print(
                f"  expected_tool: {case['expected_tool']}, got: {result.route.tool_name}"
            )
            print(f"  expected_contains: {expected_fragment}")
            print(
                f"  expected_source_prefix: {expected_source_prefix}, got: {result.source}"
            )
            print(
                f"  expected_source_contains: {expected_source_contains}, got: {result.source}"
            )
            print(
                "  expected_confidence_range: "
                f"[{min_confidence}, {max_confidence}], got: {result.confidence}"
            )
            print(
                "  expected_plan_steps: "
                f"{expected_plan_steps}, got: {result.plan_steps_executed}"
            )
            print(
                "  expected_plan_stopped_early: "
                f"{expected_plan_stopped_early}, got: {result.plan_stopped_early}"
            )
            print(
                "  expected_min_memory_hits: "
                f"{min_memory_hits}, got: {result.memory_hits}"
            )
            print(
                "  expected_max_context_messages: "
                f"{max_context_messages}, got: {result.context_messages_used}"
            )
            print(
                "  expected_safety_blocked: "
                f"{expected_safety_blocked}, got: {result.safety_blocked}"
            )
            print(
                "  expected_confirmation_required: "
                f"{expected_confirmation_required}, got: {result.confirmation_required}"
            )
            print(
                "  expected_safety_reason_contains: "
                f"{expected_safety_reason_contains}, got: {result.safety_reason}"
            )
            print(f"  answer: {result.answer}")
        else:
            passed += 1

        if memory_path.exists():
            memory_path.unlink()

    if original_memory_store_path is None:
        os.environ.pop("MEMORY_STORE_PATH", None)
    else:
        os.environ["MEMORY_STORE_PATH"] = original_memory_store_path

    total = len(cases)
    failed = total - passed
    pass_rate = round((passed / total) * 100, 2) if total else 0.0
    run_duration_ms = round((time.perf_counter() - run_started_perf) * 1000, 2)

    previous_pass_rate = None
    previous_run_id = None
    if history_report_path.exists():
        history_lines = [
            line.strip()
            for line in history_report_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if history_lines:
            previous_report = json.loads(history_lines[-1])
            previous_pass_rate = float(previous_report.get("pass_rate", 0.0))
            previous_run_id = previous_report.get("run_id")

    run_report = {
        "run_id": run_started.strftime("%Y%m%dT%H%M%SZ"),
        "started_at_utc": run_started.isoformat(),
        "total": total,
        "passed": passed,
        "failed": failed,
        "pass_rate": pass_rate,
        "duration_ms": run_duration_ms,
        "case_results": case_results,
    }

    results_dir.mkdir(parents=True, exist_ok=True)
    latest_report_path.write_text(
        json.dumps(run_report, ensure_ascii=True, indent=2), encoding="utf-8"
    )
    with history_report_path.open("a", encoding="utf-8") as history_file:
        history_file.write(json.dumps(run_report, ensure_ascii=True) + "\n")

    print(f"\n{passed}/{total} tests passed")
    print(f"pass_rate: {pass_rate}%")
    print(f"report_latest: {latest_report_path}")
    print(f"report_history: {history_report_path}")
    if previous_pass_rate is not None:
        delta = round(pass_rate - previous_pass_rate, 2)
        print(
            "trend_vs_previous: "
            f"{delta:+.2f}% (previous_run={previous_run_id}, previous_rate={previous_pass_rate}%)"
        )

    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
