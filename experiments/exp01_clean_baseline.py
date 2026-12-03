"""Clean 5-case baseline; pass additional run_benchmark options after the script."""
import sys
from run_benchmark import main

if __name__ == "__main__":
    sys.argv[1:1] = ["--clean-only", "--results-dir", "results/raw/exp01_clean"]
    main()
