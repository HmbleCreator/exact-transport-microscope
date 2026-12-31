import json, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
r = json.load(open("results/exact_transport_v3_results.json"))
for rec in r["records"]:
    print(rec["topic"], "kappa=%.3f" % rec["kappa_total"],
          "top_heads", [(l, h, round(v, 3)) for l, h, v in rec["top_heads"][:4]],
          "top_neurons", [(l, k, round(v, 3)) for l, k, v in rec["top_neurons"][:4]])
    la, lg = rec["layer_A"], rec["layer_g"]
    tot = [a + b for a, b in zip(la, lg)]
    top = sorted(range(30), key=lambda l: -abs(tot[l]))[:4]
    print("   top layers (A+g):", [(l, round(tot[l], 3), "A=%.2f g=%.2f" % (la[l], lg[l])) for l in top],
          "| L23 A=%.3f g=%.3f" % (la[23], lg[23]))
print("elapsed", r["elapsed_sec"])
