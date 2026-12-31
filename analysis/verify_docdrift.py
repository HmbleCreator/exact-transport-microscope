import json, sys, glob
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import numpy as np

# kappa maxima across sweep JSONs
for path in sorted(glob.glob("results/kaggle_transport_*.json")):
    r = json.load(open(path))
    pts = r.get("per_topic", [])
    if pts and "kappa" in pts[0]:
        mx = max((t["topic"], round(t["kappa"], 2)) for t in pts)
        # max by kappa value
        mx = max(((t["topic"], round(t["kappa"], 2)) for t in pts), key=lambda x: x[1])
        print(path, "kappa max:", mx)

print()
r = json.load(open("results/kaggle_transport_smollm3-3b.json"))
print("SmolLM3 per_topic keys:", sorted(r["per_topic"][0].keys()))
for t in r["per_topic"]:
    print(t["topic"], {k: t[k] for k in t if "norm" in k or k in ("sum_c1", "sum_c2", "cf")})

print()
c = json.load(open("results/kaggle_transport_qwen2_5-3b-instruct_chat.json"))
print("chat top-level keys:", sorted(c.keys()))
print("tracked keys:", list(c.get("tracked_raw_heads", {}).keys())[:5])
th = c.get("tracked_raw_heads", {})
for h, v in th.items():
    print(h, type(v), (list(v.keys()) if isinstance(v, dict) else v))
    if isinstance(v, dict) and "per_topic" in v:
        print("  per_topic L32H7 sample:", {k: round(x, 3) for k, x in list(v["per_topic"].items())[:3]} if isinstance(v["per_topic"], dict) else v["per_topic"][:2])
# any prompt text anywhere?
s = json.dumps(c)
for needle in ["SYS_PROMPT", "system", "You are", "fictional", "chat"]:
    print(f"contains {needle!r}:", needle.lower() in s.lower())
