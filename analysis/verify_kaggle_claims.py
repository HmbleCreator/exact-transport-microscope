import json, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np

for path in [r"C:\Users\amiku\Downloads\kaggle_transport_smollm2-1_7b.json",
             r"C:\Users\amiku\Downloads\kaggle_transport_qwen2_5-1_5b.json"]:
    r = json.load(open(path))
    names = r["topics"]
    def ix(n): return names.index(n)
    cg = np.array(r["cos_neuron_g"]); ca = np.array(r["cos_head_A"])
    print(r["model"])
    print(" cos_g sky-grass %.3f" % cg[ix("sky"), ix("grass")],
          "| cos_A capital-japan %.3f" % ca[ix("capital"), ix("japan")])
    cols = ["sky", "grass", "snow", "coal"]
    print(" cos_A colour cluster:", {f"{a}-{b}": round(float(ca[ix(a), ix(b)]), 2)
                                     for i, a in enumerate(cols) for b in cols[i+1:]})
    pos = sum(1 for t in r["per_topic"]
              if t["ablation_top3"]["indirect_frozen"] + t["ablation_top3"]["dynamic_dGamma"] > 0)
    print(" ind+dyn > 0 on %d/10 topics" % pos)
    by = {t["topic"]: t for t in r["per_topic"]}
    for pair in [("snow", "coal"), ("ice", "fire")]:
        for tname in pair:
            tn = by[tname]["top_neurons"][:2]
            print(f"  {tname} top_neurons {[(x[0], x[1], round(x[2], 2)) for x in tn]}")
