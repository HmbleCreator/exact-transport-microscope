import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.environ["HF_HOME"] = r"C:\Users\amiku\.cache\huggingface"
import transformers  # init hub cache constants from existing local cache first

import kaggle_sweep_runner as K

K.HF_CACHE = r"C:\Users\amiku\AppData\Local\Temp\opencode\no_such_cache_dir_smoke"
K.LEADERBOARD_CSV = "smoke_leaderboard.csv"
K.run_one_model("HuggingFaceTB/SmolLM-135M", "float32")
print("SWEEP_SMOKE_DONE")
