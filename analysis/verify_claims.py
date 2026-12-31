import json, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
r = json.load(open("smol_probe_results_v2.json"))
po = [p for p in r["interference"] if p["name"] == "capital_exp"][0]
for kind in ["consistent", "contradictory"]:
    p = po["prompts"][kind]
    print(kind, p["tokens"])
    for (l, h) in [(11,1),(17,1),(23,0),(23,1),(23,2)]:
        hd = p["per_layer"][l][h]
        print(f" L{l}H{h} Ccent={hd['C_corpus_centered']:.3f} defect={hd['defect_nosink']:.0f} "
              f"sink={hd['sink_mass']:.3f} LOOtok={p['tokens'][hd['loo_top_token']]} idx={hd['loo_top_token']} "
              f"drop={hd['loo_top_drop']:.0f} frac={hd['loo_drop_frac']:.2f}")
# L4-6 gamma full delta numbers
for l in [1,4,5,6]:
    c = r["layer_curve"][l]
    print(l, "drel_full raw", round(c["delta_rel_skro_full"],3), "gamma", round(c["delta_rel_skro_full_gamma"],3), "lam", c.get("lam_full_gamma"))
