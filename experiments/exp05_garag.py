"""Run after run_garag_subset.py produces five validated GA candidates."""
import sys
from run_benchmark import main

if __name__ == "__main__":
    sys.argv[1:1] = ["--attacks", "garag_ga,benign_noise_5",
                      "--results-dir", "results/raw/exp05_garag"]
    main()
