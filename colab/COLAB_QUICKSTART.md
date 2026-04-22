# Google Colab Quickstart (Qwen)

This guide runs the existing custom layer on Hugging Face Qwen from Google Colab only.

## 1. Open a Colab runtime

Use a GPU runtime in Colab.

## 2. Clone repo in Colab

```python
!git clone <your-repo-url>
%cd claude
```

## 3. Set your Hugging Face token

```python
import os
os.environ["HF_API_TOKEN"] = "your_hf_token"
```

## 4. Run bootstrap launcher

```python
!python colab/run_qwen_layer.py --run-app
```

## 5. Optional flags

- `--skip-install` to skip pip install step.
- `--skip-evals` to skip eval run.
- `--model-id` to override model id.

## Notes

- `COLAB_ONLY_MODE` is set to `1` by the launcher, which blocks local execution.
- The custom layer is orchestration logic (routing/planning/memory/safety). It is not a model training script.
