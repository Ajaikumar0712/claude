# Lightweight Custom Model Layer

This project gives you a small "custom model layer" around Claude-style usage with:

- A configurable **system prompt** (`prompts/system_prompt.md`)
- A tiny **tooling layer** (`custom_layer/tools.py`)
- Rule-based **routing** (`custom_layer/router.py`)
- Repeatable **evals** (`evals/run_evals.py`)

## Quick start

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. (Optional) set API key to call a real Claude model:

```bash
set ANTHROPIC_API_KEY=your_key_here
set MODEL_NAME=claude-3-5-sonnet-latest
```

4. Run the assistant:

```bash
python app.py
```

5. Run evals:

```bash
python evals/run_evals.py
```

6. Inspect eval reports:

- Latest run report: `evals/results/latest.json`
- Historical run log: `evals/results/history.jsonl`

## How it works

- `CustomAssistant.respond()` routes each user message.
- Tool-eligible requests are handled locally and deterministically.
- Multi-step tool requests can run through a planner-executor loop.
- General requests go to the model client.
- If no API key is set, the model client returns a mock response so the system remains runnable.

## Planner usage

- Automatic planner route: multi-step requests such as `what time is it and calc 2+2`.
- Explicit planner route: start with `plan:` to force plan mode.
- Step guardrail: planner executes up to 3 steps, then stops early with a note.

## Memory usage

- Save memory: `remember: your note here` or `remember that your note here`.
- Recall memory: ask `what do you remember ...`.
- Retrieval-augmented model path: if relevant memory exists, model source includes `+memory`.
- Short-term context window defaults to 12 recent messages for model calls.

## Safety usage

- High-risk harmful requests are blocked with a refusal response.
- Sensitive destructive actions require confirmation with `confirm: <request>`.
- Safety checks run on both input and output paths.
- Safety metadata is available in response meta: `safety_blocked`, `safety_reason`, `confirmation_required`.

## Eval telemetry

- Each eval run writes machine-readable metrics to `evals/results/latest.json`.
- A summary row is appended to `evals/results/history.jsonl` for trend analysis.
- Console output includes pass rate and trend versus previous run.

## CI automation

- GitHub Actions workflow: `.github/workflows/evals.yml`
- Triggers on push, pull request, and manual dispatch.
- Runs `python evals/run_evals.py` and uploads `evals/results/latest.json` and `evals/results/history.jsonl` as artifacts.

## Colab-only enforcement

- To prevent local execution, set `COLAB_ONLY_MODE=1`.
- When enabled, assistant startup fails outside Google Colab.
- Keep it `0` for local development and CI.

## Qwen on Hugging Face

- This layer supports `MODEL_PROVIDER=anthropic` and `MODEL_PROVIDER=huggingface`.
- To use Qwen on Colab, set:
	- `MODEL_PROVIDER=huggingface`
	- `HF_MODEL_ID=Qwen/Qwen3.6-35B-A3B`
	- `HF_API_TOKEN=<your token>`
- Optional tuning:
	- `GENERATION_MAX_NEW_TOKENS`
	- `GENERATION_TEMPERATURE`
	- `GENERATION_TOP_P`
- For strict Colab usage, set `COLAB_ONLY_MODE=1`.

## Colab launcher

- Quickstart guide: `colab/COLAB_QUICKSTART.md`
- Bootstrap command in Colab:
	- `python colab/run_qwen_layer.py --run-app`
- The launcher sets provider env vars for Qwen and enforces `COLAB_ONLY_MODE=1`.

## Next customization ideas

- Add new tools to `TOOL_REGISTRY`.
- Replace rule-based routing with LLM-based intent classification.
- Add quality rubrics to evals (conciseness, correctness, policy compliance).
- Add conversation memory windows and retrieval.

## AGI roadmap

See `AGI_PLAN.md` for a staged plan to evolve this lightweight assistant into a more capable agentic system (planning, memory, safety, and continuous eval-driven improvement).
