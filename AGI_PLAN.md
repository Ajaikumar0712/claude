# AGI Roadmap Plan (Practical, Lightweight)

This plan upgrades the current custom assistant into a stronger agentic system over staged milestones.

## Goal

Build a robust, tool-using assistant that improves reasoning quality, planning ability, safety, and reliability, while remaining testable and controllable.

## Current Baseline

Already implemented in this repo:

- System prompt layer
- Rule-based router
- Local tools (datetime, calculator, summarizer)
- Basic eval harness

## Phase 1: Strong Foundation (Week 1-2)

Objectives:

- Make behavior deterministic where needed
- Expand eval coverage and failure visibility
- Improve prompt and output consistency

Tasks:

- Add structured output schema for responses (answer, confidence, citations/tool_source)
- Add regression evals for routing edge cases and tool error handling
- Add policy eval cases (unsafe request refusal, uncertainty handling)
- Add logging for route decisions and tool latency

Exit criteria:

- >= 90% pass rate on deterministic evals
- No unhandled exceptions in 100 random test prompts

## Phase 2: Agentic Planning and Execution (Week 3-4)

Objectives:

- Support multi-step tasks
- Add a planner/executor loop

Tasks:

- Introduce a planning module (task decomposition into steps)
- Add execution loop with max-steps guardrail
- Add tool-result reflection step (verify if objective is met)
- Add stop conditions and fallback strategy if tool execution fails

Exit criteria:

- Completes predefined multi-step scenarios with >= 80% success
- No infinite loops (enforced by max step limit)

## Phase 3: Memory and Retrieval (Week 5-6)

Objectives:

- Preserve useful context across turns and sessions
- Improve long-context factual consistency

Tasks:

- Add short-term conversation memory window
- Add optional long-term memory store (facts/preferences)
- Add retrieval scoring and source tagging
- Add memory evals (remember/forget correctness)

Exit criteria:

- >= 85% pass on memory-specific eval suite
- Retrieval precision acceptable for top-k results

## Phase 4: Safety and Governance (Week 7)

Objectives:

- Harden policy compliance and reduce risky outputs

Tasks:

- Add input/output safety checks and refusal templates
- Add sensitive-action confirmation flow
- Add audit trail entries for unsafe or blocked actions
- Add red-team prompt set for jailbreak resistance testing

Exit criteria:

- >= 95% pass on safety eval set
- Zero critical policy violations in red-team run

## Phase 5: Continuous Improvement (Week 8+)

Objectives:

- Improve quality using data-driven iteration

Tasks:

- Add telemetry dashboard for pass rates, latency, fallback rates
- Add automatic eval runs in CI
- Add prompt/version tracking with change notes
- Add human review loop for low-confidence responses

Exit criteria:

- Stable quality trend over 2+ weeks
- Measurable latency and accuracy improvements release over release

## Architecture Upgrades to Implement

- Replace pure regex routing with hybrid intent routing (rules + model classifier)
- Add tool schema validation for input arguments
- Add planner-executor-reflector loop
- Add memory service abstraction (in-memory first, DB later)
- Add safety filter middleware before final response

## KPIs

Track these each release:

- Task success rate
- Safety pass rate
- Avg response latency
- Tool success rate
- Hallucination rate (human-scored sample)
- User satisfaction score

## Immediate Next 7 Days (Actionable)

1. Extend evals with 20 new cases (routing edge cases + safety + tool failures)
2. Add planner loop skeleton and max-step guard
3. Add structured response format
4. Add logging for decision path and tool calls
5. Run evals and baseline metrics snapshot
