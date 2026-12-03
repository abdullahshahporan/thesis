"""Clean-reference calibration control; compare with attacked-reference default."""
import sys
from run_benchmark import main

if __name__ == "__main__":
    sys.argv[1:1] = ["--calibration-mode", "clean",
                      "--results-dir", "results/raw/exp08_clean_reference"]
    main()
