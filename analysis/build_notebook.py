import json
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

old = json.load(open("llmvisualizationmethod.ipynb", encoding="utf-8"))
old_cells = old["cells"]


def src_of(i):
    return "".join(old_cells[i].get("source", []))


def read(path):
    return open(path, encoding="utf-8").read()


sweep = read("experiments/03_scaling_sweeps/kaggle_sweep_runner.py")
sweep = sweep.replace(
    'MODEL_QUEUE = [\n    ("Qwen/Qwen2.5-7B",           "float16"),  # others already done; see kaggle_transport_*.json\n]',
    'MODEL_QUEUE = [\n    ("Qwen/Qwen3-1.7B-Base",      "float32"),\n'
    '    ("Qwen/Qwen2.5-3B",           "float32"),\n'
    '    ("HuggingFaceTB/SmolLM3-3B",  "float32"),\n'
    '    ("Qwen/Qwen3-4B-Base",        "float16"),\n'
    '    ("Qwen/Qwen2.5-7B",           "float16"),\n]',
)
assert "Qwen3-1.7B-Base" in sweep and "force_recompute" in sweep, "sweep patch failed"

intro = """# Exact Transport Microscope — Kaggle Runner Notebook

Reproduces every Kaggle JSON in this repo by running cells top-to-bottom (GPU T4×2 recommended).
Each code cell is a **standalone script** (same code as the repo files noted); run them in a fresh
kernel session each if downloads/cache behave oddly — several cells set `HF_HOME` and wipe caches.

| Cell | Script (repo path) | Models | Output JSON(s) |
|---|---|---|---|
| 2 | `experiments/03_scaling_sweeps/kaggle_scaling_transport.py` | SmolLM2-1.7B, Qwen2.5-1.5B | `kaggle_transport_smollm2-1_7b.json`, `kaggle_transport_qwen2_5-1_5b.json` |
| 3 | `experiments/03_scaling_sweeps/kaggle_sweep_runner.py` (full 5-model queue) | Qwen3-1.7B, Qwen2.5-3B, SmolLM3-3B, Qwen3-4B (fp16), Qwen2.5-7B (fp16) | `kaggle_transport_*.json` ×5, `scaling_leaderboard.csv` |
| 4 | `experiments/04_instruct_pair/kaggle_instruct_runner.py` | Qwen2.5-3B-Instruct (raw) | `kaggle_transport_qwen2_5-3b-instruct.json` |
| 5 | chat-template instruct runner (verbatim, only copy) | Qwen2.5-3B-Instruct (chat) | `kaggle_transport_qwen2_5-3b-instruct_chat.json` |
| 6 | `experiments/04_instruct_pair/kaggle_l32h7_microscope.py` | Qwen2.5-3B-Instruct L32H7 trace | `microscope_trace_l32h7.json` |
| 7 | `experiments/05_harder_regimes/kaggle_harder_regimes.py` | 2-hop composition + CoT rollout | `kaggle_2hop_composition.json`, `kaggle_multitoken_cot_rollout.json` |
| 8 | CoT faithfulness patch (verbatim, only copy) | digit-corruption checks | `kaggle_cot_faithfulness_patch.json` |

Notes: fp16 cells (4B/7B) trigger the SDPA-rerun + float64-A-recompute fallback at NaN layers
(expected log line `capture_gamma: eager A non-finite...`); `res_live` ~1e-2 at fp16 is rounding,
`res_sym` should stay ≤1e-13. Full results discussion: `EXACT_TRANSPORT_TECHNICAL.md` + `DOCUMENTATION.md`.
Total runtime ≈ 25–40 min on T4×2 (downloads dominate first run)."""

boiler = """# Kaggle T4 x2 recommended (GPU). CPU also works, much slower.
import os, torch
print("cuda:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu")
print("working dir:", os.getcwd())"""

closing = """## Done — outputs to download from this Kaggle session

`kaggle_transport_*.json`, `scaling_leaderboard.csv`, `microscope_trace_l32h7.json`,
`kaggle_2hop_composition.json`, `kaggle_multitoken_cot_rollout.json`,
`kaggle_cot_faithfulness_patch.json` — copy them into the repo's `results/` (and
`viewer/microscope_trace_l32h7.json` for the last trace) to archive alongside the existing runs.
Then load the trace into `viewer/control_value_exact_transport_microscope.html` locally."""


def code_cell(src):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
            "source": src.splitlines(keepends=True)}


def md_cell(src):
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


cells = [
    md_cell(intro),
    code_cell(boiler),
    code_cell(read("experiments/03_scaling_sweeps/kaggle_scaling_transport.py")),
    code_cell(sweep),
    code_cell(read("experiments/04_instruct_pair/kaggle_instruct_runner.py")),
    code_cell(src_of(5)),   # chat instruct (verbatim, only copy)
    code_cell(read("experiments/04_instruct_pair/kaggle_l32h7_microscope.py")),
    code_cell(read("experiments/05_harder_regimes/kaggle_harder_regimes.py")),
    code_cell(src_of(8)),   # faithfulness patch (verbatim, only copy)
    md_cell(closing),
]

nb = {
    "cells": cells,
    "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                 "language_info": {"name": "python", "version": "3"}},
    "nbformat": 4,
    "nbformat_minor": 5,
}
with open("llmvisualizationmethod.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("built notebook with", len(cells), "cells")
for i, c in enumerate(cells):
    if c["cell_type"] == "code":
        compile("".join(c["source"]), f"<cell{i}>", "exec")
print("all code cells compile clean (syntax)")
