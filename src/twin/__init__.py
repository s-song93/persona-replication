"""twin: evaluation harness for persona-conditioned LLM agents on Twin-2K-500.

Modules
-------
data     paths (TWIN_DATA_DIR / TWIN_RESULTS_DIR), dataset loaders, persona JSON -> text renderer
score    port of the original MAD accuracy evaluation (ranges, deciles, 17 tasks, CIs) + consistency
prompts  baseline-faithful prompt builder (all questions, or a subset; full / none / demographics persona)
parse    strict parsing + validation of model JSON answers; repair prompt; answers -> CSV columns
client   OpenAI-compatible chat client for vLLM; resumable JSONL job runner with retries and repair
"""

__version__ = "0.1.0"
