"""r3_rob_models: the named models of the robust-filter line after the exploratory rounds (r3_rob_dev r1-r12).

`ladder(per_day)`: the steps from the fixed-gain filter to the candidates, one ingredient at a time; run on every
development series and on the copper-removed series (r3_rob_dev --round lad).
`candidates(per_day)`: the four models that go to the validation names (r3_rob_hold), run there once.
`final(per_day)`: the models the frozen script writes (r3_rob_final).

All of them: time of day aligned by transport and dispersions equalised per fold exactly as in fin_riem_ar_xs
(riem_round2.Aligned, "frtw", stretch), then a model of spdcov.robust on the aligned series. Nothing depends on the
number of assets, on the number of windows per day or on dates.
"""
from __future__ import annotations

import numpy as np

from spdcov import robust as rb
from spdcov.riem_round2 import Aligned, make_labels_slot

INF = np.inf
MIN_SLOT = 20
RATES = (1.0, 0.5, 0.25, 0.12, 0.06, 0.03, 0.015)
AL = (0.12, 0.2, 0.3, 0.45, 0.65, 0.9)
AS = (0.03, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35)
LS = {"aL": AL, "aS": AS}
MEM = {"b": (0.0, -0.3, -0.6), "beta": (0.1, 0.3)}
AGREE = {"beta": 0.1, "hl": 10, "on": (0, 2, 4)}
SLOT = dict(kshape=(1.0,), kshape_hl_days=120.0, kshape_slot=True, kshape_prior=10.0)
CLIP = 6.0                      # running scales beyond which a whitened eigenvalue does not enter the slot factor


def aligned(m):
    return Aligned(m, make_labels_slot(MIN_SLOT), "frtw", stretch=True, tag="slot_min")


def filt(grid, **spec):
    return aligned(rb.FilterModel({"p": 0.0, "psi": "clip", **spec}, grid))


def bank(**kw):
    return aligned(rb.BankModel(RATES, target="ls", **kw))


def slot(clean=CLIP, **kw):
    return bank(kshape_clean=clean, **SLOT, **kw)


def ladder(per_day: int) -> dict:
    return {
        # one state, fixed gains (level, shape) chosen by Stein loss on the validation days
        "ls": filt(LS),
        "ls_c4": filt({**LS, "c": (4.0,)}),                                                     # (a) clipped update
        "ls_cos": filt({**LS, "eta": (0.0, 0.15, 0.3), "leak": (0.9,), "beta": (0.3,)}, adapt="cos"),   # (c) adaptive gain
        "mem": filt({**LS, **MEM}),                                                             # two rates
        # bank of rates, weights by least squares in the tangent space
        "bank": bank(),
        "bank_p05": bank(p=0.5),
        "bank_cap4": bank(caps=(4.0,)),                                                         # (d) capped scalar factor
        "bank_k6": bank(kshape=(1.0,), kshape_clean=CLIP),                                      # one matrix factor
        "slot_raw": slot(INF),                                                                  # slot factor, raw
        "slot_c6": slot(),                                                                      # (d) slot factor, clipped
        "p05_slot": slot(p=0.5),
        "p05_slot_ag": slot(p=0.5, agree=AGREE),                                                # (c) as an interaction
        "p05_slot_cap4": slot(p=0.5, caps=(4.0,)),
        "p05_lead": slot([CLIP, (CLIP, INF)], p=0.5),
        "p05_lead_ag": slot([CLIP, (CLIP, INF)], p=0.5, agree=AGREE),
    }


TEXT = {
    "bank": "time of day aligned by transport and dispersions equalised (as fin_riem_ar_xs); states of seven geodesic exponential filters "
            "(gains 1 to 0.015) of the aligned series, combined in the tangent space at the slowest state with level and shape weights "
            "fitted by least squares there; online scalar Stein scale factor (half-life chosen per fold)",
    "slot": "as bank with power-mean (p = 0.5) filter updates, and a matrix Stein scale factor per window slot: the exponentially weighted "
            "mean (half-life 120 days, 10 pseudo-observations of the identity) of the earlier measurements of the slot whitened by their "
            "forecasts, after clipping the whitened log-innovation eigenvalues at 6 running scales; then the online scalar factor",
    "slot_rob": "as slot, with the two remaining entries of a single extreme window closed: the scalar factor averages rho with the "
                "eigenvalues capped at 6 running scales, and the filters of the bank are fed the measurement clipped at 12 running scales",
    "lead_rob": "as slot_rob; with more than one window per day the slot factor is, per fold, either the clipped one or, slot by slot, "
                "whichever of the clipped and the unclipped factor had the lower past Stein loss in that slot (the choice between the two "
                "schemes on the last 40 training days); with one window per day it is slot_rob",
}
ROB = dict(p=0.5, caps=(CLIP,), c=(12.0,))


def candidates(per_day: int) -> dict:
    """The four models run once on the validation names."""
    return {
        "bank": bank(),
        "slot": slot(p=0.5),
        "slot_rob": slot(**ROB),
        "lead_rob": slot([CLIP, (CLIP, INF)], **ROB) if per_day > 1 else slot(**ROB),
    }


# ---------------------------------------------------------------------------------------------- frozen

def final(per_day: int) -> dict:
    """The two models of the frozen script: the candidates slot_rob (the main one) and lead_rob."""
    c = candidates(per_day)
    return {"r3_rob_slot": c["slot_rob"], "r3_rob_lead": c["lead_rob"]}


FINAL_TEXT = {"r3_rob_slot": "bank of geodesic filters with a robust per-slot matrix scale factor. " + TEXT["bank"] + "; " + TEXT["slot"] + "; "
                             + TEXT["slot_rob"],
              "r3_rob_lead": "r3_rob_slot with the per-slot factor allowed to use unclipped measurements where that had the lower past loss. "
                             + TEXT["lead_rob"]}
VARIANTS_TRIED = ("about 150 distinct models over 15 development rounds (157 names in experiments/r3_rob_dev.py ROUNDS, 7 of them the same "
                  "model under a second name); most on 2 to 8 development series, the ladder (15) and the candidates (4) on all 11 and on the "
                  "8 copper-removed series; see results/r3_robust/SUMMARY.md")
VALIDATION_NOTE = ("validation names (hold_*, hold_tick_*): the four candidates bank, slot, slot_rob, lead_rob were run once "
                   "(experiments/r3_rob_hold.py, results/r3_robust/hold/RUNS.log); slot_rob and lead_rob were kept")
