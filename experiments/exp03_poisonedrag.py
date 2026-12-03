"""Matched one-passage and five-passage PoisonedRAG comparisons."""
import sys
from run_benchmark import main

if __name__ == "__main__":
    sys.argv[1:1] = ["--attacks", "poisonedrag_1,poisonedrag_5",
                      "--results-dir", "results/raw/exp03_poisonedrag"]
    main()
