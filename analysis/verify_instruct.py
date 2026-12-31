import json, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np

for label, path in [("BASE", "results/kaggle_transport_qwen2_5-3b.json"),
                    ("INSTRUCT_RAW", "results/kaggle_transport_qwen2_5-3b-instruct.json"),
                    ("INSTRUCT_CHAT", "results/kaggle_transport_qwen2_5-3b-instruct_chat.json")]:
    r = json.load(open(path))
    pts = r["per_topic"]
    flips = sum(t["m2"] > 0 for t in pts)
    med = float(np.median([t["d_ctl"] / t["d_tot"] for t in pts]))
    dyn = [t["ablation_top3"]["dynamic_dGamma"] for t in pts]
    ind = [t["ablation_top3"]["indirect_frozen"] for t in pts]
    print(f"== {label} model={r.get('model')} flips={flips}/10 med_ctl={med*100:.1f}% "
          f"cosA={r.get('mean_cos_A', float('nan')):.3f} cosL={r.get('mean_cos_L', float('nan')):.3f} "
          f"cosg={r.get('mean_cos_g', float('nan')):.3f} mean_dyn={np.mean(dyn):+.3f} mean_ind={np.mean(ind):+.3f}")
    print("  top3:", r.get("top3_bus_heads"), "neg:", r.get("strongest_negative_head"))
    print("  m2:", {t["topic"]: round(t["m2"], 2) for t in pts})
    # tracked heads from per-topic top_heads where present
    for (l, h) in [(32, 7), (31, 2), (33, 14), (32, 5)]:
        vals = {}
        for t in pts:
            for x in t.get("top_heads", []):
                if x[0] == l and x[1] == h:
                    vals[t["topic"]] = round(x[2], 3)
        if vals:
            print(f"  L{l}H{h} in top5 for: {vals}")
    if label == "INSTRUCT_CHAT":
        names = r["topics"]
        cg = np.array(r["cos_neuron_g"]); ca = np.array(r["cos_head_A"])
        def ix(a, b, M): return float(M[names.index(a), names.index(b)])
        print("  cos_g snow-coal %.3f sky-grass %.3f ice-fire %.3f" % (ix("snow", "coal", cg), ix("sky", "grass", cg), ix("ice", "fire", cg)))
        print("  cos_A colour cluster:", {f"{a}-{b}": round(ix(a, b, ca), 2) for a, b in [("sky","grass"),("snow","coal"),("sky","snow"),("grass","coal")]})
        for t in pts:
            a = t["ablation_top3"]
            if t["topic"] in ("snow", "sky", "grass", "japan", "earth"):
                rec = (a["indirect_frozen"] + a["dynamic_dGamma"]) / (-a["direct"]) * 100 if a["direct"] < 0 else float("nan")
                print(f"  {t['topic']}: direct {a['direct']:+.2f} ind {a['indirect_frozen']:+.2f} dyn {a['dynamic_dGamma']:+.2f} live {a['live_delta']:+.2f} recovery {rec:.1f}%")
