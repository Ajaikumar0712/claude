from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os


@dataclass(frozen=True)
class Settings:
    model_provider: str
    model_name: str
    anthropic_api_key: str | None
    hf_model_id: str
    hf_api_token: str | None
    hf_api_url: str
    generation_max_new_tokens: int
    generation_temperature: float
    generation_top_p: float
    system_prompt_path: Path
    short_term_window: int
    memory_store_path: Path
    safety_enabled: bool
    colab_only_mode: bool


def load_settings() -> Settings:
    root = Path(__file__).resolve().parent.parent
    prompt_path = root / "prompts" / "system_prompt.md"
    memory_store_path = Path(
        os.getenv("MEMORY_STORE_PATH", str(root / "data" / "memory.json"))
    )
    model_provider = os.getenv("MODEL_PROVIDER", "anthropic").strip().lower()
    hf_model_id = os.getenv("HF_MODEL_ID", "Qwen/Qwen3.6-35B-A3B")
    hf_api_url = os.getenv(
        "HF_API_URL", f"https://api-inference.huggingface.co/models/{hf_model_id}"
    )

    return Settings(
        model_provider=model_provider,
        model_name=os.getenv("MODEL_NAME", "claude-3-5-sonnet-latest"),
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY"),
        hf_model_id=hf_model_id,
        hf_api_token=os.getenv("HF_API_TOKEN"),
        hf_api_url=hf_api_url,
        generation_max_new_tokens=int(os.getenv("GENERATION_MAX_NEW_TOKENS", "700")),
        generation_temperature=float(os.getenv("GENERATION_TEMPERATURE", "0.7")),
        generation_top_p=float(os.getenv("GENERATION_TOP_P", "0.9")),
        system_prompt_path=prompt_path,
        short_term_window=int(os.getenv("SHORT_TERM_WINDOW", "12")),
        memory_store_path=memory_store_path,
        safety_enabled=os.getenv("SAFETY_ENABLED", "1") == "1",
        colab_only_mode=os.getenv("COLAB_ONLY_MODE", "0") == "1",
    )


def load_system_prompt(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def is_running_in_colab() -> bool:
    # Colab exposes this marker env var in Python runtimes.
    return os.getenv("COLAB_RELEASE_TAG") is not None
