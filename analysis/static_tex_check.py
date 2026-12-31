import re, glob, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
BASE = r"C:\Users\amiku\Downloads\NewArch\paper\\"
bib = open(BASE + "references.bib", encoding="utf-8", errors="replace").read()
bibkeys = set(re.findall(r"@\w+\{([^,]+),", bib))
print("bib entries:", len(bibkeys), "| hoffmann2024llmrank present:", "hoffmann2024llmrank" in bibkeys)
for f in ["conserved_perturbation_geometry.tex", "estimating_routing_importance.tex", "invisible_bridges.tex"]:
    tex = open(BASE + f, encoding="utf-8", errors="replace").read()
    cites = set()
    for m in re.findall(r"\\cite\w*\{([^}]+)\}", tex):
        cites.update(k.strip() for k in m.split(","))
    labels = set(re.findall(r"\\label\{([^}]+)\}", tex))
    refs = set(re.findall(r"\\ref\{([^}]+)\}", tex)) | set(re.findall(r"\\eqref\{([^}]+)\}", tex))
    # labels may be defined in included files; only check within-file undefined refs not in labels but defined elsewhere in paper dir handled below
    print(f"\n{f}: cites={len(cites)} missing_in_bib={sorted(cites - bibkeys)[:12]}")
    print(f" labels={len(labels)} refs={len(refs)} refs_without_label_in_file={sorted(refs - labels)[:12]}")
all_labels = set()
for f in ["conserved_perturbation_geometry.tex", "estimating_routing_importance.tex", "invisible_bridges.tex"]:
    all_labels.update(re.findall(r"\\label\{([^}]+)\}", open(BASE + f, encoding="utf-8", errors="replace").read()))
print("\npaper-wide labels:", len(all_labels))
print("eq:bcast defined:", "eq:bcast" in all_labels, "| eq:recv defined:", "eq:recv" in all_labels)
