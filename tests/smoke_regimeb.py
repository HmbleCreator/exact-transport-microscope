import os
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
os.environ["HF_HOME"] = r"C:\Users\amiku\.cache\huggingface"
import transformers  # noqa
import importlib.util

spec = importlib.util.spec_from_file_location(
    "harder", r"C:\Users\amiku\Downloads\NewVisualMethod\experiments\05_harder_regimes\kaggle_harder_regimes.py")
K = importlib.util.module_from_spec(spec)
spec.loader.exec_module(K)
K.HF_CACHE = r"C:\Users\amiku\.cache\huggingface\hub"
K.OUT_COT = r"C:\Users\amiku\Downloads\NewVisualMethod\tests\smoke_cot_out.json"

eng = K.HarderRegimesEngine("HuggingFaceTB/SmolLM-135M")
if not eng.tok.chat_template:
    eng.tok.chat_template = ("{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n"
                             "{% endfor %}<|im_start|>assistant\n")
    print("smoke: installed fallback chat template (135M tokenizer has none)")
K.run_regime_b_cot_rollout(eng)
print("REGIMEB_SMOKE_DONE")
