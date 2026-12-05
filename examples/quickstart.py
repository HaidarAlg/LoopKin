"""End-to-end example: write synthetic chemical-looping runs to CSV, read them
back as if they were instrument exports, and analyse them.

    python examples/quickstart.py
"""

from pathlib import Path

import loopkin as lk
from loopkin.synthetic import clc_run, redox_cycles

out = Path("loopkin_example")
(out / "data").mkdir(parents=True, exist_ok=True)

# 1. "instrument exports": three-stage CuO/coal runs held at 750-950 °C
files = []
for T in (750, 800, 850, 900, 950):
    run = clc_run(T, noise=0.0005, seed=T)
    f = out / "data" / f"clc_{T}C.csv"
    run.to_csv(f)
    files.append(f)
mf = run.metadata["mf_mg"]   # in the lab: mass after the final air burn-off

# 2. load -> clean -> segment -> alpha -> fit -> diagnose -> report
runs = lk.read_many(files, metadata={"mf_mg": mf})
res = lk.analyze_clc_series(runs, arrhenius_model="R3")
print(res.arrhenius.summary())
print(res.isothermal_table().to_string(index=False))
for d in res.all_diagnostics():
    if d.level in ("warning", "fail"):
        print(d)
res.save(out / "report")

# 3. multi-cycle redox run of a CuO/Cu2O carrier
cyc = lk.analyze_cycles(redox_cycles(10, fade_per_cycle=0.015, seed=1),
                        theoretical_capacity=lk.OXYGEN_CAPACITY["CuO/Cu2O"])
for t in cyc.trends:
    print(t)
(out / "report" / "cycles.md").write_text(cyc.to_markdown(), encoding="utf-8")
print(f"reports in {out / 'report'}")
