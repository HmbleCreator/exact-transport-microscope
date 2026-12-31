import json, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
for path in [r"C:\Users\amiku\Downloads\kaggle_transport_smollm2-1_7b.json",
             r"C:\Users\amiku\Downloads\kaggle_transport_qwen2_5-1_5b.json"]:
    r = json.load(open(path))
    print("=" * 20, r["model"], "elapsed %.1fs" % r["elapsed_sec"])
    print("top3 bus:", r["top3_bus_heads"], "neg:", r["strongest_negative_head"])
    print("mean cos A/g/L: %.3f %.3f %.3f" % (r["mean_cos_A"], r["mean_cos_g"], r["mean_cos_L"]))
    topics = r["topics"]
    def idx(n): return topics.index(n)
    for a, b in [("ice", "fire"), ("snow", "coal")]:
        print(f"cos_g({a},{b})={r['cos_neuron_g'][idx(a)][idx(b)]:.3f} cos_A={r['cos_head_A'][idx(a)][idx(b)]:.3f}")
    dyn = [t["ablation_top3"]["dynamic_dGamma"] for t in r["per_topic"]]
    print("dynamic terms:", {t["topic"]: round(t["ablation_top3"]["dynamic_dGamma"], 2) for t in r["per_topic"]},
          "mean %.3f" % (sum(dyn) / len(dyn)), "positive %d/10" % sum(d > 0 for d in dyn))
    print("value fraction per topic:", {t["topic"]: round(t["d_val"] / t["d_tot"], 2) if t["d_tot"] else None for t in r["per_topic"]})
    print("m2 positive:", sum(t["m2"] > 0 for t in r["per_topic"]), "/10")
    by = {t["topic"]: t for t in r["per_topic"]}
    for a, b in [("ice", "fire"), ("snow", "coal")]:
        na = {(x[0], x[1]) for x in by[a]["top_neurons"]}; nb = {(x[0], x[1]) for x in by[b]["top_neurons"]}
        ha = {(x[0], x[1]) for x in by[a]["top_heads"]}; hb = {(x[0], x[1]) for x in by[b]["top_heads"]}
        print(f"{a} top_neurons {by[a]['top_neurons']}")
        print(f"{b} top_neurons {by[b]['top_neurons']}")
        print(f" overlap neurons {na & nb} heads {ha & hb}")
    for n in ["capital", "earth", "japan"]:
        t = by[n]
        print(n, "top_heads", [(x[0], x[1], round(x[2], 3)) for x in t["top_heads"][:3]],
              "top_neurons", [(x[0], x[1], round(x[2], 3)) for x in t["top_neurons"][:3]])
