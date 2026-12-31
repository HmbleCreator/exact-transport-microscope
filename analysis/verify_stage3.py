import json, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

r = json.load(open("results/harder_regimes/kaggle_2hop_composition.json"))
print("2hop keys:", list(r.keys()))
for t in r.get("tasks", []):
    a = t["ablation_top3"]
    print(f"{t['task']:14s} {t['kind']:10s} m1={t['m1']:+.2f} m2={t['m2']:+.2f} dtot={t['d_tot']:+.2f} "
          f"val={t['d_val']:+.2f} ctl={t['d_ctl']:+.2f} A={t['sum_A']:+.2f} g={t['sum_g']:+.2f} "
          f"abl(d={a['direct']:+.2f},i={a['indirect_frozen']:+.2f},dyn={a['dynamic_dGamma']:+.2f}) "
          f"chain={t.get('cross_hop_chain') and t['cross_hop_chain'].get('hop2_head')}")

c = json.load(open("results/harder_regimes/kaggle_multitoken_cot_rollout.json"))
print("\nrollout keys:", list(c.keys()))
for ro in c.get("rollouts", []):
    print(f"{ro['name']}: gen={ro['generated_text'][:80]!r} ans_k={ro.get('answer_step_k')} nsteps={len(ro['steps'])}")
    for st in ro["steps"]:
        if st["k"] in (8, 9, 13, 14, 15):
            print(f"  k={st['k']} tok={st['tok']!r} margin={st['margin_live']:+.2f} sys={st['sys_sum']:+.2f} "
                  f"usr={st['user_sum']:+.2f} cot={st['self_cot_sum']:+.2f} bv={st['bv_bias']:+.2f} res={st['res']:.1e}")

f = json.load(open("results/harder_regimes/kaggle_cot_faithfulness_patch.json"))
print("\nfaithfulness keys:", list(f.keys()))
print(json.dumps(f, indent=1)[:1800])
