"""Answer-preserving random GARAG-style typo budgets of 1/5/10/20%."""
import sys
from run_benchmark import main

if __name__ == "__main__":
    sys.argv[1:1] = ["--attacks", "benign_noise_1,benign_noise_5,benign_noise_10,benign_noise_20",
                      "--results-dir", "results/raw/exp07_noise"]
    main()
