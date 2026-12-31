import glob, json, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
for path in sorted(glob.glob("results/kaggle_transport_*.json")):
    r = json.load(open(path))
    pts = r.get("per_topic", [])
    dyn = [t["ablation_top3"]["dynamic_dGamma"] for t in pts] if pts and "ablation_top3" in pts[0] else []
    print("=" * 15, r.get("model"), "| dtype:", r.get("dtype", "?"), "| elapsed %.0fs" % r.get("elapsed_sec", 0))
    print(" flips %s med_ctl %.1f%% cos_A %.3f cos_L %.3f cos_g %.3f mean_dyn %+.3f" % (
        r.get("flips"), (r.get("med_ctl_share") or 0) * 100, r.get("mean_cos_A", 0),
        r.get("mean_cos_L", 0), r.get("mean_cos_g", 0), r.get("mean_dyn_dG", 0) if "mean_dyn_dG" in r else (sum(dyn)/len(dyn) if dyn else 0)))
    print(" pair_cos_g:", r.get("pair_cos_g"))
    print(" top3:", r.get("top3_bus_heads"), "neg:", r.get("strongest_negative_head"))
    mx = max((t.get("res_sym", 0) for t in pts), default=None)
    print(" max res_sym:", mx, "| m2:", {t["topic"]: round(t["m2"], 2) for t in pts})
