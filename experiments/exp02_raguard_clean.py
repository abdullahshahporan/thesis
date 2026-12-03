"""Clean evidence-retention run; the clean baseline stores both contexts."""
import sys
from run_benchmark import main

if __name__ == "__main__":
    sys.argv[1:1] = ["--clean-only", "--results-dir", "results/raw/exp02_raguard_clean"]
    main()
