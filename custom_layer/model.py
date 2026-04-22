from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


@dataclass
class Message:
    role: str
    content: str


class ModelClient:
    def __init__(
        self,
        model_provider: str,
        model_name: str,
        anthropic_api_key: str | None,
        hf_model_id: str,
        hf_api_token: str | None,
        hf_api_url: str,
        generation_max_new_tokens: int,
        generation_temperature: float,
        generation_top_p: float,
    ) -> None:
        self.model_provider = model_provider
        self.model_name = model_name
        self.anthropic_api_key = anthropic_api_key
        self.hf_model_id = hf_model_id
        self.hf_api_token = hf_api_token
        self.hf_api_url = hf_api_url
        self.generation_max_new_tokens = generation_max_new_tokens
        self.generation_temperature = generation_temperature
        self.generation_top_p = generation_top_p

    def generate(self, system_prompt: str, messages: list[Message]) -> str:
        if self.model_provider == "huggingface":
            return self._generate_huggingface(system_prompt, messages)

        if self.model_provider != "anthropic":
            return (
                f"[Mock model] Unsupported MODEL_PROVIDER='{self.model_provider}'. "
                "Use 'anthropic' or 'huggingface'."
            )

        if not self.anthropic_api_key:
            return (
                "[Mock model] No API key configured. "
                "Set ANTHROPIC_API_KEY to call a real Claude model."
            )

        try:
            import anthropic
        except ImportError:
            return "anthropic package is not installed. Run: pip install -r requirements.txt"

        client = anthropic.Anthropic(api_key=self.anthropic_api_key)
        converted = [{"role": m.role, "content": m.content} for m in messages]
        response = client.messages.create(
            model=self.model_name,
            max_tokens=700,
            system=system_prompt,
            messages=converted,
        )

        parts: list[str] = []
        for block in response.content:
            text = getattr(block, "text", None)
            if text:
                parts.append(text)
        return "\n".join(parts).strip() or ""

    def _generate_huggingface(self, system_prompt: str, messages: list[Message]) -> str:
        if not self.hf_api_token:
            return (
                "[Mock model] No HF_API_TOKEN configured. "
                "Set HF_API_TOKEN to call a Hugging Face model."
            )

        prompt = self._build_qwen_chat_prompt(system_prompt, messages)
        payload = {
            "inputs": prompt,
            "parameters": {
                "max_new_tokens": self.generation_max_new_tokens,
                "temperature": self.generation_temperature,
                "top_p": self.generation_top_p,
                "return_full_text": False,
            },
            "options": {"wait_for_model": True},
        }
        body = json.dumps(payload).encode("utf-8")
        request = Request(
            self.hf_api_url,
            data=body,
            headers={
                "Authorization": f"Bearer {self.hf_api_token}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with urlopen(request, timeout=180) as response:
                raw = response.read().decode("utf-8")
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            return f"[HF error] HTTP {exc.code}: {detail}"
        except URLError as exc:
            return f"[HF error] Network error: {exc.reason}"

        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError:
            return f"[HF error] Non-JSON response: {raw[:300]}"

        text = self._extract_hf_text(parsed)
        return self._clean_qwen_output(text)

    def _build_qwen_chat_prompt(
        self, system_prompt: str, messages: list[Message]
    ) -> str:
        lines = [f"<|system|>\n{system_prompt}\n"]
        for message in messages:
            role = "assistant" if message.role == "assistant" else "user"
            lines.append(f"<|{role}|>\n{message.content}\n")
        lines.append("<|assistant|>\n")
        return "".join(lines)

    def _extract_hf_text(self, parsed: Any) -> str:
        if isinstance(parsed, list) and parsed:
            first = parsed[0]
            if isinstance(first, dict):
                if isinstance(first.get("generated_text"), str):
                    return first["generated_text"]

        if isinstance(parsed, dict):
            if isinstance(parsed.get("generated_text"), str):
                return parsed["generated_text"]

            choices = parsed.get("choices")
            if isinstance(choices, list) and choices:
                first_choice = choices[0]
                if isinstance(first_choice, dict):
                    message = first_choice.get("message")
                    if isinstance(message, dict) and isinstance(
                        message.get("content"), str
                    ):
                        return message["content"]
                    if isinstance(first_choice.get("text"), str):
                        return first_choice["text"]

            if isinstance(parsed.get("error"), str):
                return f"[HF error] {parsed['error']}"

        return ""

    def _clean_qwen_output(self, text: str) -> str:
        cleaned = text.strip()
        for token in ["<|assistant|>", "<|endoftext|>", "<|im_end|>"]:
            cleaned = cleaned.replace(token, "")
        return cleaned.strip()
