from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

DEFAULT_MODEL_ID = "Qwen/Qwen3.6-35B-A3B"


def _is_colab_runtime() -> bool:
    try:
        import google.colab  # type: ignore  # noqa: F401

        return True
    except Exception:
        return False


def _mask_token(token: str) -> str:
    if len(token) < 8:
        return "***"
    return f"{token[:4]}...{token[-4:]}"


def _run(command: list[str]) -> None:
    print("+", " ".join(command))
    subprocess.run(command, check=True)


def _configure_env(model_id: str) -> None:
    os.environ.setdefault("MODEL_PROVIDER", "huggingface")
    os.environ.setdefault("HF_MODEL_ID", model_id)
    os.environ.setdefault("COLAB_ONLY_MODE", "1")
    os.environ.setdefault("SAFETY_ENABLED", "1")
    os.environ.setdefault("GENERATION_MAX_NEW_TOKENS", "700")
    os.environ.setdefault("GENERATION_TEMPERATURE", "0.7")
    os.environ.setdefault("GENERATION_TOP_P", "0.9")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Bootstrap this custom layer for Qwen on Google Colab."
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--skip-install", action="store_true")
    parser.add_argument("--skip-evals", action="store_true")
    parser.add_argument("--run-app", action="store_true")
    args = parser.parse_args()

    if not _is_colab_runtime():
        raise RuntimeError(
            "This launcher is for Google Colab only. Open this repo in Colab and rerun."
        )

    hf_token = os.getenv("HF_API_TOKEN", "").strip()
    if not hf_token:
        raise RuntimeError(
            "HF_API_TOKEN is not set. In Colab, run: os.environ['HF_API_TOKEN'] = 'your_token'"
        )

    repo_root = Path(__file__).resolve().parents[1]
    requirements_path = repo_root / "requirements.txt"
    eval_script = repo_root / "evals" / "run_evals.py"
    app_script = repo_root / "app.py"

    if not requirements_path.exists():
        raise RuntimeError(f"Missing requirements file: {requirements_path}")

    _configure_env(args.model_id)

    print("Colab bootstrap settings:")
    print("- MODEL_PROVIDER=", os.environ.get("MODEL_PROVIDER"))
    print("- HF_MODEL_ID=", os.environ.get("HF_MODEL_ID"))
    print("- HF_API_TOKEN=", _mask_token(hf_token))
    print("- COLAB_ONLY_MODE=", os.environ.get("COLAB_ONLY_MODE"))

    if not args.skip_install:
        _run([sys.executable, "-m", "pip", "install", "--upgrade", "pip"])
        _run([sys.executable, "-m", "pip", "install", "-r", str(requirements_path)])

    if not args.skip_evals:
        _run([sys.executable, str(eval_script)])

    if args.run_app:
        _run([sys.executable, str(app_script)])
    else:
        print("Bootstrap complete. Start app with:")
        print(f"python {app_script}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
