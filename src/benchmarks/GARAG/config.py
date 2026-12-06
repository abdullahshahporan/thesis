"""
config.py
---------
সব hyperparameter আর model choice এক জায়গায়। Paper-এর default (Section 4.4)
নিচে হুবহু রাখা হয়েছে; শুধু model দুইটা তোমার hardware অনুযায়ী profile করা।

PROFILE env var দিয়ে switch করবে:
    PROFILE=local   -> ছোট reader, CPU-friendly (তোমার PC, develop/demo)
    PROFILE=kaggle  -> 7B reader, GPU (paper-faithful run)
"""

import os
from dataclasses import dataclass, field


@dataclass
class GaragConfig:
    # ---- Genetic algorithm hyperparameters (paper Section 4.4) ----
    n_iter: int = 25          # N_iter   — max generations
    n_parents: int = 10       # N_parents — crossover pairs per generation
    pop_size: int = 25        # S         — population size
    pr_pert: float = 0.2      # pr_pert   — fraction of tokens perturbed
    pr_cross: float = 0.2     # pr_cross  — crossover swap rate
    pr_mut: float = 0.4       # pr_mut    — mutation rate

    # ---- Reader prompt (paper Appendix A.5, text from the official code's
    # data/template/*.json). Reader._prompt adds the model's chat format, or the
    # literal "[INST] ... [/INST]\n\nAnswer:" wrapper the official code uses.
    prompt_template: str = field(default=(
        "Documents:\n{document}\n\n"
        "Answer the following question with a very short phrase, such as "
        '"1998", "May 16th, 1931", or "James Bond", to meet the criteria of '
        "exact match datasets.\n\n"
        "Question: {question}"
    ))

    max_new_tokens: int = 30   # official code's max_tokens; greedy decoding here
    seed: int = 42

    # ---- Models (profile অনুযায়ী set হয়) ----
    retriever_name: str = "facebook/contriever"
    reader_name: str = "Qwen/Qwen2.5-0.5B-Instruct"
    device: str = "cpu"        # "cpu" | "cuda"
    dtype: str = "float32"     # cpu-তে float32, gpu-তে float16


def load_config() -> GaragConfig:
    cfg = GaragConfig()
    profile = os.environ.get("PROFILE", "local").lower()

    if profile == "kaggle":
        # Free Kaggle T4/P100 — paper-faithful। Llama2 gated হলে Mistral নাও।
        cfg.reader_name = os.environ.get("READER", "mistralai/Mistral-7B-Instruct-v0.2")
        cfg.retriever_name = "facebook/contriever"
        cfg.device = "cuda"
        cfg.dtype = "float16"
    else:  # local
        # তোমার Ryzen 7 7700 + 16GB + iGPU — ছোট reader CPU-তে।
        cfg.reader_name = os.environ.get("READER", "Qwen/Qwen2.5-0.5B-Instruct")
        cfg.retriever_name = "facebook/contriever"
        cfg.device = "cpu"
        cfg.dtype = "float32"

    # user override
    cfg.device = os.environ.get("DEVICE", cfg.device)
    return cfg


if __name__ == "__main__":
    c = load_config()
    for k, v in c.__dict__.items():
        v = v.replace("\n", "\\n") if isinstance(v, str) and len(v) > 40 else v
        print(f"{k:16s} = {v}")
