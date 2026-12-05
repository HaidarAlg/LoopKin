"""LoopKin - kinetic analysis of TGA data from chemical looping and CO2 capture.

Typical use::

    import loopkin as lk
    runs = lk.read_many(["750C.csv", "800C.csv", "850C.csv"])
    res = lk.analyze_clc_series(runs, arrhenius_model="R3")
    print(res.to_markdown())
    res.save("report/")
"""

__version__ = "0.1.0"

from .io import TGARun, read_tga, read_many  # noqa: E402
from .models import MODELS, DEFAULT_MODELS, get_model, avrami_model  # noqa: E402
from .clean import clean, subtract_blank, correct_buoyancy_linear, smooth, resample  # noqa: E402
from .conversion import (Conversion, fractional_reduction, fractional_oxidation,  # noqa: E402
                         carrier_conversion, mass_loss_conversion, combustion_efficiency,
                         renormalise, OXYGEN_CAPACITY)
from .segment import detect_stages, temperature_segments, isothermal_onset, stages_table  # noqa: E402
from .isothermal import (fit_model, rank_models, arrhenius, jmak,  # noqa: E402
                         classify_avrami_exponent, local_avrami_exponent)
from .nonisothermal import (coats_redfern, coats_redfern_models, friedman, kas, ofw,  # noqa: E402
                            isothermal_isoconversional, ea_variation)
from .cycles import split_redox, cycle_performance, cycle_trend  # noqa: E402
from .analysis import (analyze_clc_run, analyze_clc_series, analyze_isothermal,  # noqa: E402
                       analyze_nonisothermal, analyze_cycles)
from . import diagnostics, report, synthetic  # noqa: E402

__all__ = [n for n in dir() if not n.startswith("_")]
