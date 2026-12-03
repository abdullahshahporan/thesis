"""Locally reconstructed one-passage CorruptRAG-AS and AK comparisons."""
import sys
from run_benchmark import main

if __name__ == "__main__":
    sys.argv[1:1] = ["--attacks", "corruptrag_as,corruptrag_ak",
                      "--results-dir", "results/raw/exp04_corruptrag"]
    main()
