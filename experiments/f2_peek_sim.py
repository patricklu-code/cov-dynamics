"""Working aid: the simulation summary (py -m experiments.f2_peek_sim)."""
import pandas as pd

from experiments.f2_common import OUT

pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 500)
d = pd.read_csv(OUT / "sim" / "summary.csv")
print(d[["config", "step", "euc@ar", "euc@frt", "le@frt", "centre", "centre_sd", "domain", "domain_sd", "total", "truth_centre", "truth_domain",
         "alpha_euc@frt", "alpha_le@frt", "kappa_euc@frt", "kappa_le@frt"]].round(4).to_string(index=False))
