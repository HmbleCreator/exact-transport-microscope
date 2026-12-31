import csv, glob, json
import numpy as np

rows = []
for path in sorted(glob.glob("results/kaggle_transport_*.json")):
    if "135m" in path and "smollm-135m" not in path:
        pass
    r = json.load(open(path))
    pts = r.get("per_topic", [])
    topics = r.get("topics", [t["topic"] for t in pts])
    flips = r.get("flips", sum(1 for t in pts if t["m2"] > 0))
    med_ctl = r.get("med_ctl_share")
    if med_ctl is None and pts:
        med_ctl = float(np.median([t["d_ctl"] / t["d_tot"] for t in pts if t["d_tot"]]))
    dyn = r.get("mean_dyn_dG")
    if dyn is None and pts:
        dyn = float(np.mean([t["ablation_top3"]["dynamic_dGamma"] for t in pts]))
    pair = r.get("pair_cos_g") or {}
    if not pair and "cos_neuron_g" in r and topics:
        cg = np.array(r["cos_neuron_g"])
        def pc(a, b):
            return float(cg[topics.index(a), topics.index(b)]) if a in topics and b in topics else ""
        pair = {"ice_fire": pc("ice", "fire"), "snow_coal": pc("snow", "coal"), "sky_grass": pc("sky", "grass")}
    arch = r.get("arch", {})
    rows.append({
        "model": r.get("model", path), "dtype": r.get("dtype", "(fp32 run)"),
        "L": arch.get("L", ""), "H": arch.get("H", ""), "KV": arch.get("KV", ""),
        "flips": f"{flips}/{len(pts)}", "med_ctl_pct": round(med_ctl * 100, 1) if med_ctl is not None else "",
        "cos_A": round(r.get("mean_cos_A", 0), 3), "cos_L": round(r.get("mean_cos_L", 0), 3),
        "cos_g": round(r.get("mean_cos_g", 0), 3),
        "g_ice_fire": round(pair["ice_fire"], 3) if pair.get("ice_fire") != "" else "",
        "g_snow_coal": round(pair["snow_coal"], 3) if pair.get("snow_coal") != "" else "",
        "g_sky_grass": round(pair["sky_grass"], 3) if pair.get("sky_grass") != "" else "",
        "mean_dyn_dG": round(dyn, 3) if dyn is not None else "",
        "neg_head": (f"L{r['strongest_negative_head'][0]}H{r['strongest_negative_head'][1]}"
                     f"({r['strongest_negative_head'][2]:+.2f})" if r.get("strongest_negative_head") else ""),
    })

with open("results/scaling_leaderboard.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
    w.writeheader(); w.writerows(rows)
for row in rows:
    print(row)
print("wrote scaling_leaderboard.csv,", len(rows), "models")
