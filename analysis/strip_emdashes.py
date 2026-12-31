import sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

for path in ["README.md", "DOCUMENTATION.md", "EXACT_TRANSPORT_TECHNICAL.md"]:
    t = open(path, encoding="utf-8").read()
    n0 = t.count("\u2014")
    t = t.replace(" \u2014 ", " - ").replace("\u2014", "-")
    open(path, "w", encoding="utf-8", newline="\n").write(t)
    print(path, "em dashes removed:", n0, "remaining:", t.count("\u2014"))
