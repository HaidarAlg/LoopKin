"""Command-line interface.

    loopkin clc    runs/*.csv --out report/ [--model R3] [--mf 18.8]
    loopkin iso    runs/*.csv --out report/
    loopkin noniso runs/*.csv --out report/ [--betas 5 10 20]
    loopkin cycles run.csv    --out report/ [--capacity 0.1006]
    loopkin demo   --out demo/          (synthetic Güleç-like data set)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .analysis import (analyze_clc_series, analyze_cycles, analyze_isothermal,
                       analyze_nonisothermal)
from .conversion import fractional_reduction
from .io import read_tga


def _write(md: str, out):
    if out:
        p = Path(out)
        p.mkdir(parents=True, exist_ok=True)
        (p / "report.md").write_text(md, encoding="utf-8")
        print(f"report written to {p / 'report.md'}")
    else:
        sys.stdout.write(md)


def _read(files, args):
    kw = {k: getattr(args, k) for k in ("time_col", "temp_col", "mass_col", "time_unit",
                                        "temp_unit", "mass_unit") if getattr(args, k, None)}
    return [read_tga(f, **kw) for f in files]


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="loopkin", description="Kinetic analysis of TGA data from "
                                "chemical looping and CO2 capture experiments.")
    p.add_argument("--version", action="version", version=f"loopkin {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, many=True):
        sp.add_argument("files", nargs="+" if many else 1)
        sp.add_argument("--out", help="output directory (report.md, CSV tables, figures)")
        for c in ("time-col", "temp-col", "mass-col"):
            sp.add_argument(f"--{c}")
        sp.add_argument("--time-unit", choices=["s", "min", "h"])
        sp.add_argument("--temp-unit", choices=["C", "K"])
        sp.add_argument("--mass-unit", choices=["mg", "g", "ug", "%"])

    sc = sub.add_parser("clc", help="multi-stage chemical-looping combustion runs")
    common(sc)
    sc.add_argument("--model", help="model for the isothermal Arrhenius fit (e.g. R3)")
    sc.add_argument("--mf", type=float, help="final mass Mf of the fully converted sample")
    sc.add_argument("--no-plots", action="store_true")

    si = sub.add_parser("iso", help="isothermal runs at several temperatures")
    common(si)
    si.add_argument("--model")

    sn = sub.add_parser("noniso", help="linear heating runs at several heating rates")
    common(sn)
    sn.add_argument("--betas", type=float, nargs="+", help="heating rates in K/min")

    sy = sub.add_parser("cycles", help="multi-cycle redox run")
    common(sy, many=False)
    sy.add_argument("--capacity", type=float, help="theoretical oxygen transport capacity")

    sd = sub.add_parser("demo", help="run the CLC pipeline on synthetic Güleç-like data")
    sd.add_argument("--out", default="loopkin_demo")

    a = p.parse_args(argv)
    if a.cmd == "clc":
        runs = _read(a.files, a)
        conv = None
        if a.mf is not None:
            from .segment import kinetic_start
            conv = lambda r: fractional_reduction(r, m0=r.mass[kinetic_start(r)], mf=a.mf)  # noqa
        res = analyze_clc_series(runs, arrhenius_model=a.model, conversion=conv)
        if a.out:
            res.save(a.out, plots=not a.no_plots)
            print(f"results written to {a.out}")
        else:
            sys.stdout.write(res.to_markdown())
    elif a.cmd == "iso":
        _write(analyze_isothermal(_read(a.files, a), model=a.model).to_markdown(), a.out)
    elif a.cmd == "noniso":
        _write(analyze_nonisothermal(_read(a.files, a), betas=a.betas).to_markdown(), a.out)
    elif a.cmd == "cycles":
        _write(analyze_cycles(_read(a.files, a)[0],
                              theoretical_capacity=a.capacity).to_markdown(), a.out)
    elif a.cmd == "demo":
        from .synthetic import clc_run
        out = Path(a.out)
        (out / "data").mkdir(parents=True, exist_ok=True)
        files = []
        for T in (750, 800, 850, 900, 950):
            f = out / "data" / f"clc_{T}C.csv"
            run = clc_run(T, noise=0.0005, seed=T)
            run.to_csv(f)
            files.append(f)
        mf = run.metadata["mf_mg"]
        runs = [read_tga(f, metadata={"mf_mg": mf}) for f in files]
        res = analyze_clc_series(runs, arrhenius_model="R3")
        res.save(out)
        print(f"synthetic data in {out / 'data'}, results in {out}")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
