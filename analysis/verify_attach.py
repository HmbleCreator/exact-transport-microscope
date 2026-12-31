import glob, json, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np

# 1) diag entries vs JSON top_last_neuron_diag
files = {
    "Qwen2.5-7B": "kaggle_transport_qwen2_5-7b.json",
    "Qwen3-4B": "kaggle_transport_qwen3-4b-base.json",
    "Qwen2.5-3B": "kaggle_transport_qwen2_5-3b.json",
    "Qwen3-1.7B": "kaggle_transport_qwen3-1_7b-base.json",
}
total = 0
for name, path in files.items():
    r = json.load(open(path))
    n = sum(1 for t in r["per_topic"] if t.get("top_last_neuron_diag"))
    total += n
    print(name, "diag entries:", n)
    for t in r["per_topic"][:2]:
        d = t.get("top_last_neuron_diag")
        if d:
            print("  ", t["topic"], d)
print("total diag entries across 4 JSONs:", total)

# 2) correlations from leaderboard (8 models incl 135M 10-topic smoke values)
rows = []
import csv
for row in csv.DictReader(open("results/scaling_leaderboard.csv")):
    rows.append(row)
# params (B) by model name
P = {"SmolLM-135M":0.135,"Qwen2.5-1.5B":1.5,"SmolLM2-1.7B":1.7,"Qwen3-1.7B-Base":1.7,
     "Qwen2.5-3B":3.0,"SmolLM3-3B":3.0,"Qwen3-4B-Base":4.0,"Qwen2.5-7B":7.0}
params = np.array([P[r["model"]] for r in rows])
H = np.array([float(r["L"]) * 0 + {"SmolLM-135M":9,"Qwen2.5-1.5B":12,"SmolLM2-1.7B":32,"Qwen3-1.7B-Base":16,"Qwen2.5-3B":16,"SmolLM3-3B":16,"Qwen3-4B-Base":32,"Qwen2.5-7B":28}[r["model"]] for r in rows])
cosA = np.array([float(r["cos_A"]) for r in rows])
medctl = np.array([float(r["med_ctl_pct"]) / 100 for r in rows])
print("corr(logH,cos_A) %+.4f" % np.corrcoef(np.log(H), cosA)[0,1])
print("corr(1/sqrtH,cos_A) %+.4f" % np.corrcoef(1/np.sqrt(H), cosA)[0,1])
print("corr(logP,cos_A) %+.4f" % np.corrcoef(np.log(params), cosA)[0,1])
print("corr(logP,med_ctl) %+.4f" % np.corrcoef(np.log(params), medctl)[0,1])
