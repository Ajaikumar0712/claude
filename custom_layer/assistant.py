from __future__ import annotations

from dataclasses import dataclass, field
import logging
import re
import time

from .config import is_running_in_colab, load_settings, load_system_prompt
from .memory import infer_memory_kind, MemoryStore
from .model import Message, ModelClient
from .planner import build_plan
from .router import RouteDecision, route_message
from .safety import (
    confirmation_message,
    evaluate_input,
    evaluate_output,
    refusal_message,
)
from .tools import TOOL_REGISTRY


LOGGER = logging.getLogger(__name__)


@dataclass
class TurnResult:
    answer: str
    route: RouteDecision
    confidence: float
    source: str
    plan_steps_executed: int = 0
    plan_stopped_early: bool = False
    memory_hits: int = 0
    context_messages_used: int = 0
    safety_blocked: bool = False
    safety_reason: str = ""
    confirmation_required: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "answer": self.answer,
            "confidence": self.confidence,
            "source": self.source,
            "plan_steps_executed": self.plan_steps_executed,
            "plan_stopped_early": self.plan_stopped_early,
            "memory_hits": self.memory_hits,
            "context_messages_used": self.context_messages_used,
            "safety_blocked": self.safety_blocked,
            "safety_reason": self.safety_reason,
            "confirmation_required": self.confirmation_required,
            "route": {
                "target": self.route.target,
                "tool_name": self.route.tool_name,
                "reason": self.route.reason,
            },
        }


@dataclass
class CustomAssistant:
    history: list[Message] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.settings = load_settings()
        if self.settings.colab_only_mode and not is_running_in_colab():
            raise RuntimeError(
                "COLAB_ONLY_MODE is enabled. This assistant can only run inside Google Colab."
            )
        self.system_prompt = load_system_prompt(self.settings.system_prompt_path)
        self.model = ModelClient(
            model_provider=self.settings.model_provider,
            model_name=self.settings.model_name,
            anthropic_api_key=self.settings.anthropic_api_key,
            hf_model_id=self.settings.hf_model_id,
            hf_api_token=self.settings.hf_api_token,
            hf_api_url=self.settings.hf_api_url,
            generation_max_new_tokens=self.settings.generation_max_new_tokens,
            generation_temperature=self.settings.generation_temperature,
            generation_top_p=self.settings.generation_top_p,
        )
        self.memory_store = MemoryStore(self.settings.memory_store_path)
        self.max_plan_steps = 3

    def _apply_output_safety(self, result: TurnResult) -> TurnResult:
        if not self.settings.safety_enabled:
            return result

        verdict = evaluate_output(result.answer)
        if not verdict.blocked:
            return result

        LOGGER.warning("safety_output_blocked reason=%s", verdict.reason)
        return TurnResult(
            answer=refusal_message(verdict.reason),
            route=RouteDecision(target="safety", reason="Output blocked"),
            confidence=1.0,
            source="safety:output",
            safety_blocked=True,
            safety_reason=verdict.reason,
        )

    def _short_term_history(self) -> list[Message]:
        if self.settings.short_term_window <= 0:
            return []
        return self.history[-self.settings.short_term_window :]

    def _extract_memory_write(self, user_text: str) -> str | None:
        trimmed = user_text.strip()
        lowered = trimmed.lower()

        if lowered.startswith("remember:"):
            return trimmed.split(":", 1)[1].strip()

        if lowered.startswith("remember that "):
            return trimmed[len("remember that ") :].strip()

        return None

    def _is_memory_recall(self, user_text: str) -> bool:
        lowered = user_text.strip().lower()
        return bool(
            re.search(
                r"\b(what do you remember|recall|memory|remember about)\b", lowered
            )
        )

    def _handle_memory_write(self, user_text: str) -> TurnResult | None:
        memory_text = self._extract_memory_write(user_text)
        if memory_text is None:
            return None

        if not memory_text:
            answer = "Please provide something after 'remember:' so I can store it."
            decision = RouteDecision(target="memory", reason="Empty memory write")
            return TurnResult(
                answer=answer,
                route=decision,
                confidence=0.95,
                source="memory:long-term",
            )

        kind = infer_memory_kind(memory_text)
        self.memory_store.add(memory_text, kind=kind)
        answer = f"Saved to long-term memory ({kind}): {memory_text}"
        decision = RouteDecision(target="memory", reason="Memory write")
        self.history.extend(
            [
                Message(role="user", content=user_text),
                Message(role="assistant", content=answer),
            ]
        )
        return TurnResult(
            answer=answer,
            route=decision,
            confidence=0.98,
            source="memory:long-term",
        )

    def _handle_memory_recall(self, user_text: str) -> TurnResult | None:
        if not self._is_memory_recall(user_text):
            return None

        matches = self.memory_store.search(user_text, limit=3)
        if not matches:
            answer = "I do not have any relevant long-term memories yet."
            decision = RouteDecision(target="memory", reason="Memory recall")
            return TurnResult(
                answer=answer,
                route=decision,
                confidence=0.9,
                source="memory:long-term",
                memory_hits=0,
            )

        lines = ["Relevant long-term memory:"]
        for idx, (entry, score) in enumerate(matches, start=1):
            lines.append(f"{idx}. ({entry.kind}, score={score:.2f}) {entry.text}")

        answer = "\n".join(lines)
        decision = RouteDecision(target="memory", reason="Memory recall")
        self.history.extend(
            [
                Message(role="user", content=user_text),
                Message(role="assistant", content=answer),
            ]
        )
        return TurnResult(
            answer=answer,
            route=decision,
            confidence=0.95,
            source="memory:long-term",
            memory_hits=len(matches),
        )

    def _retrieve_memory_context(self, user_text: str) -> tuple[str, int]:
        matches = self.memory_store.search(user_text, limit=3)
        if not matches:
            return user_text, 0

        context_lines = ["Relevant memory context:"]
        for entry, score in matches:
            context_lines.append(f"- ({entry.kind}, score={score:.2f}) {entry.text}")

        augmented = f"{user_text}\n\n" + "\n".join(context_lines)
        return augmented, len(matches)

    def _run_tool(self, tool_name: str, user_text: str) -> tuple[str, float]:
        tool_fn = TOOL_REGISTRY[tool_name]
        start = time.perf_counter()
        try:
            tool_output = tool_fn(user_text)
            answer = f"[{tool_name}] {tool_output}"
            confidence = 0.98
        except Exception as exc:
            tool_output = f"Tool error: {exc}"
            answer = f"[{tool_name}] {tool_output}"
            confidence = 0.2
            LOGGER.exception("tool_failed tool=%s", tool_name)

        elapsed_ms = (time.perf_counter() - start) * 1000
        LOGGER.info("tool_latency tool=%s elapsed_ms=%.2f", tool_name, elapsed_ms)
        return answer, confidence

    def _run_plan(self, user_text: str) -> TurnResult | None:
        plan = build_plan(user_text)
        if not plan:
            return None

        LOGGER.info("planner_created steps=%s reason=%s", len(plan.steps), plan.reason)
        outputs: list[str] = []
        confidence_values: list[float] = []
        stopped_early = False

        for step in plan.steps[: self.max_plan_steps]:
            step_answer, step_confidence = self._run_tool(
                step.tool_name, step.input_text
            )
            outputs.append(f"Step {step.index}: {step_answer}")
            confidence_values.append(step_confidence)

        if len(plan.steps) > self.max_plan_steps:
            stopped_early = True
            outputs.append(
                f"Stopped early after {self.max_plan_steps} steps (max plan step limit)."
            )
            LOGGER.warning(
                "planner_stopped_early total_steps=%s max_steps=%s",
                len(plan.steps),
                self.max_plan_steps,
            )

        answer = "\n".join(outputs)
        confidence = (
            sum(confidence_values) / len(confidence_values)
            if confidence_values
            else 0.2
        )
        decision = RouteDecision(target="planner", reason=plan.reason)

        self.history.extend(
            [
                Message(role="user", content=user_text),
                Message(role="assistant", content=answer),
            ]
        )

        return TurnResult(
            answer=answer,
            route=decision,
            confidence=confidence,
            source="planner:tool-chain",
            plan_steps_executed=min(len(plan.steps), self.max_plan_steps),
            plan_stopped_early=stopped_early,
        )

    def respond(self, user_text: str) -> TurnResult:
        processed_text = user_text
        if self.settings.safety_enabled:
            input_verdict = evaluate_input(user_text)
            if input_verdict.blocked:
                LOGGER.warning("safety_input_blocked reason=%s", input_verdict.reason)
                return TurnResult(
                    answer=refusal_message(input_verdict.reason),
                    route=RouteDecision(target="safety", reason="Input blocked"),
                    confidence=1.0,
                    source="safety:input",
                    safety_blocked=True,
                    safety_reason=input_verdict.reason,
                )

            if input_verdict.requires_confirmation:
                LOGGER.info("safety_confirmation_required")
                return TurnResult(
                    answer=confirmation_message(),
                    route=RouteDecision(
                        target="safety", reason="Confirmation required"
                    ),
                    confidence=0.95,
                    source="safety:confirmation",
                    safety_blocked=False,
                    safety_reason=input_verdict.reason,
                    confirmation_required=True,
                )

            processed_text = input_verdict.safe_input

        memory_write = self._handle_memory_write(processed_text)
        if memory_write:
            return self._apply_output_safety(memory_write)

        memory_recall = self._handle_memory_recall(processed_text)
        if memory_recall:
            return self._apply_output_safety(memory_recall)

        planned_result = self._run_plan(processed_text)
        if planned_result:
            return self._apply_output_safety(planned_result)

        decision = route_message(processed_text)
        LOGGER.info(
            "route_decision target=%s tool=%s reason=%s",
            decision.target,
            decision.tool_name,
            decision.reason,
        )

        if decision.target == "tool" and decision.tool_name:
            answer, confidence = self._run_tool(decision.tool_name, processed_text)

            self.history.extend(
                [
                    Message(role="user", content=processed_text),
                    Message(role="assistant", content=answer),
                ]
            )
            result = TurnResult(
                answer=answer,
                route=decision,
                confidence=confidence,
                source=f"tool:{decision.tool_name}",
            )
            return self._apply_output_safety(result)

        self.history.append(Message(role="user", content=processed_text))
        short_term = self._short_term_history()
        augmented_user_text, memory_hits = self._retrieve_memory_context(processed_text)
        model_messages = list(short_term)
        if model_messages:
            model_messages[-1] = Message(role="user", content=augmented_user_text)
        else:
            model_messages = [Message(role="user", content=augmented_user_text)]

        LOGGER.info(
            "model_context history_messages=%s memory_hits=%s",
            len(model_messages),
            memory_hits,
        )
        assistant_text = self.model.generate(self.system_prompt, model_messages)
        self.history.append(Message(role="assistant", content=assistant_text))

        source = f"model:{self.settings.model_name}"
        if memory_hits > 0:
            source = f"{source}+memory"

        result = TurnResult(
            answer=assistant_text,
            route=decision,
            confidence=0.7,
            source=source,
            memory_hits=memory_hits,
            context_messages_used=len(model_messages),
        )
        return self._apply_output_safety(result)
