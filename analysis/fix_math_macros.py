import re
import sys

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

for path in ["README.md", "DOCUMENTATION.md", "EXACT_TRANSPORT_TECHNICAL.md"]:
    t = open(path, encoding="utf-8").read()
    n = t.count("\\operatorname")
    t2 = re.sub(r"\\operatorname\{([^}]+)\}", r"\\mathrm{\1}", t)
    open(path, "w", encoding="utf-8", newline="\n").write(t2)
    macros = sorted(set(re.findall(r"\\[a-zA-Z]+", t2)))
    print(path, "operatorname replaced:", n, "remaining:", t2.count("\\operatorname"))
    print("  macros used:", " ".join(macros))
