import json, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
r = json.load(open("smol_probe_v3_results.json"))
print("== ablation mean_abs_paired_effect ==")
for g, regs in r["ablation_table"].items():
    print(g, {k: (round(v["effect_vs_intact"],3), round(v["mean_abs_paired_effect"],3)) for k, v in regs.items()})
print("\nindiv contra (intact -0.664):", r["ablation_individual_contra"])
print("\n== per-topic effects (group - intact), contradiction ==")
rows = r["ablation_rows"]
topics = []
for row in rows:
    if row["group"]=="intact" and row["regime"]=="contradiction": topics.append(row["topic"])
for g in ["A_sensors_L17H1_L18H8","B_late_L23H0H1H2","C_copy_L11H1","D_random","AB_sensors_plus_late"]:
    effs=[]
    for t in topics:
        iv=[x["gap_B_minus_A"] for x in rows if x["group"]=="intact" and x["regime"]=="contradiction" and x["topic"]==t][0]
        gv=[x["gap_B_minus_A"] for x in rows if x["group"]==g and x["regime"]=="contradiction" and x["topic"]==t][0]
        effs.append(round(gv-iv,2))
    print(g, dict(zip(topics, effs)))
print("\ndownstream summary:", json.dumps(r["downstream_summary"], indent=1))
print("\nPartA L18:", [x for x in r["partA_scaling"] if x["layer"]==18])
