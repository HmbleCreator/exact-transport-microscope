import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import kaggle_scaling_transport as K

K.run_model("HuggingFaceTB/SmolLM-135M")
print("PATCHED_RUNMODEL_DONE")
