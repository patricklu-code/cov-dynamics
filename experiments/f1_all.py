"""f1: everything, in order (about 25 minutes with 8 processes on the current panel).

    py -m experiments.f1_all [--jobs 8]

1. experiments.f1_run           every variant on daily, half, w70, six35; scores, tests, forecast files
2. experiments.f1_equivariance  every variant again on four transformed copies of each series
3. experiments.f1_report        results/f1_riemannian/TABLES.md, summary.csv and the figures
"""
import sys

from experiments import f1_equivariance, f1_report, f1_run

if __name__ == "__main__":
    args = sys.argv[1:]
    f1_run.main(list(args))
    f1_equivariance.main(list(args))
    f1_report.main()
