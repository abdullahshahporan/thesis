"""Runs all ten filter/expansion variants within each paired attack record."""
import sys
from run_benchmark import main

if __name__ == "__main__":
    sys.argv[1:1] = ["--results-dir", "results/raw/exp06_ablation"]
    main()
