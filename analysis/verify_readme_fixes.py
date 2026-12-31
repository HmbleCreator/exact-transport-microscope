import glob, json, os, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

print("explorer files:", glob.glob("control_value_microscope.html"), glob.glob("microscope_trace.json"),
      glob.glob(r"C:\Users\amiku\Downloads\control_value_microscope.html"), glob.glob(r"C:\Users\amiku\Downloads\microscope_trace.json"))
for pat in ["malloc_trim", "subprocess"]:
    hits = []
    for f in glob.glob("*.py"):
        t = open(f, encoding="utf-8", errors="replace").read()
        if pat in t:
            hits.append(f)
    print(pat, "in:", hits)

# axis brake examples
for path, topics in [("kaggle_transport_qwen2_5-7b.json", ["ice", "fire"]),
                     ("kaggle_transport_qwen3-4b-base.json", ["snow", "coal"])]:
    r = json.load(open(path))
    for t in r["per_topic"]:
        if t["topic"] in topics:
            print(path.split("/")[-1], t["topic"], t.get("top_last_neuron_diag"))

# m1 mins raw vs chat instruct
for label, path in [("raw", "kaggle_transport_qwen2_5-3b-instruct.json"),
                    ("chat", "kaggle_transport_qwen2_5-3b-instruct_chat.json")]:
    r = json.load(open(path))
    m1s = {t["topic"]: round(t["m1"], 2) for t in r["per_topic"]}
    print(label, "min m1:", min(m1s.items(), key=lambda kv: kv[1]), "| kappa max:",
          max(((t["topic"], round(t["kappa"], 2)) for t in r["per_topic"]), key=lambda x: x[1]))
