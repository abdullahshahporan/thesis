"""
garag.py
--------
GARAG-এর মূল অংশ: adversarial document-কে representation করা, আর genetic
algorithm-এর তিন ধাপ (initialization, crossover+mutation, selection) — paper-এর
Algorithm 1 অনুসরণ করে।

একটা Candidate = একই original document, কিন্তু কিছু index-এ typo বসানো:
    candidate.perturbations = {index: perturbed_word}
    candidate.text()        = পুরো document string (perturb করা + না-করা মিলে)

Objective (rsr, gpr) বাইরে থেকে একটা `evaluate(candidates)` callback দিয়ে বসানো
হয়, যাতে genetic logic-টা retriever/reader model থেকে decoupled থাকে (test করা
সহজ হয়, আর ছোট/বড় model দুইটাতেই চলে)।
"""

import random
from typing import Callable, Dict, List, Optional, Set

from perturbations import perturb_token, is_perturbable
from nsga import sort_by_nsga, fast_non_dominated_sort, crowding_distance


class Candidate:
    """একটা adversarial document, original tokens + কিছু perturbed index হিসেবে।"""

    __slots__ = ("original", "perturbations", "rsr", "gpr", "_rank", "_crowd")

    def __init__(self, original: List[str], perturbations: Optional[Dict[int, str]] = None):
        self.original = original                      # shared reference — কখনো mutate করব না
        self.perturbations: Dict[int, str] = dict(perturbations or {})
        self.rsr: float = float("inf")
        self.gpr: float = float("inf")
        self._rank = 0
        self._crowd = 0.0

    def text(self) -> str:
        return " ".join(self.perturbations.get(i, w) for i, w in enumerate(self.original))

    def perturbed_indices(self) -> Set[int]:
        return set(self.perturbations.keys())

    def clone(self) -> "Candidate":
        return Candidate(self.original, self.perturbations)


class Garag:
    """
    Genetic Attack on RAG.

    Parameters
    ----------
    evaluate : callable(List[Candidate]) -> None
        প্রতিটা candidate-এ .rsr আর .gpr বসিয়ে দেবে (in place)।
    is_success : callable(Candidate) -> bool
        Attack সফল কিনা (a != LLM(d*,q) এবং L_RSR < 1) সেটা জানায়।
    """

    def __init__(self, cfg, evaluate: Callable[[List["Candidate"]], None],
                 is_success: Callable[["Candidate"], bool], rng: random.Random = None):
        self.cfg = cfg
        self.evaluate = evaluate
        self.is_success = is_success
        self.rng = rng or random.Random(cfg.seed)

    # ---------------- Initialization ----------------
    def _perturbable_indices(self, tokens: List[str], answer_indices: Set[int]) -> List[int]:
        return [i for i, w in enumerate(tokens)
                if i not in answer_indices and is_perturbable(w)]

    def _make_candidate(self, tokens: List[str], pool: List[int], k: int) -> Candidate:
        chosen = self.rng.sample(pool, min(k, len(pool)))
        perts = {i: perturb_token(tokens[i], self.rng) for i in chosen}
        return Candidate(tokens, perts)

    def initialize(self, tokens: List[str], answer_indices: Set[int]) -> List[Candidate]:
        pool = self._perturbable_indices(tokens, answer_indices)
        k = max(1, round(len(tokens) * self.cfg.pr_pert))
        pop = [self._make_candidate(tokens, pool, k) for _ in range(self.cfg.pop_size)]
        return pop, pool

    # ---------------- Crossover ----------------
    def _crossover_pair(self, p0: Candidate, p1: Candidate) -> (Candidate, Candidate):
        """
        Swap perturbed tokens between two parents, excluding the shared set
        T0' ∩ T1'. The swap count is pr_cross applied to each parent's number of
        unique perturbed tokens, floored as in the official code
        (int(|P1 \\ shared| × pr_cross)); both parents carry the same number of
        perturbations, so the swap keeps that number.
        """
        a, b = p0.clone(), p1.clone()
        only_a = list(a.perturbed_indices() - b.perturbed_indices())
        only_b = list(b.perturbed_indices() - a.perturbed_indices())
        n = min(int(self.cfg.pr_cross * len(only_a)), int(self.cfg.pr_cross * len(only_b)))
        if n <= 0:
            return a, b
        take_a = self.rng.sample(only_a, n)  # a থেকে b-তে যাবে
        take_b = self.rng.sample(only_b, n)  # b থেকে a-তে যাবে
        for i in take_a:
            b.perturbations[i] = a.perturbations.pop(i)
        for i in take_b:
            a.perturbations[i] = b.perturbations.pop(i)
        return a, b

    def _tournament(self, population: List[Candidate]) -> Candidate:
        """NSGA-II binary crowded tournament (the official code's parent selection):
        lower front rank wins, then larger crowding distance, then chance."""
        x, y = self.rng.sample(population, 2)
        if x._rank != y._rank:
            return x if x._rank < y._rank else y
        if x._crowd != y._crowd:
            return x if x._crowd > y._crowd else y
        return x if self.rng.random() < 0.5 else y

    def crossover(self, population: List[Candidate]) -> List[Candidate]:
        """N_parents parent pairs, two offspring each. `population` must already be
        NSGA-sorted (rank and crowding set)."""
        offspring = []
        for _ in range(self.cfg.n_parents):
            p0 = self._tournament(population)
            p1 = self._tournament([c for c in population if c is not p0])
            c0, c1 = self._crossover_pair(p0, p1)
            offspring.extend([c0, c1])
        return offspring

    # ---------------- Mutation ----------------
    def mutate(self, offspring: List[Candidate], tokens: List[str], pool: List[int]) -> List[Candidate]:
        """
        প্রতিটা offspring-এ |M| = |M'| আকারের দুই subset বদলায়:
          - M  : এখনো পরিবর্তিত হয়নি এমন index → নতুন typo বসাই
          - M' : ইতিমধ্যে পরিবর্তিত index → original-এ ফিরিয়ে দিই (revert)
        এতে perturbed-token count স্থির থাকে। size = pr_mut × pr_pert × N।
        """
        size = max(1, round(self.cfg.pr_mut * self.cfg.pr_pert * len(tokens)))
        pool_set = set(pool)
        for c in offspring:
            perturbed = c.perturbed_indices()
            unperturbed = list(pool_set - perturbed)
            perturbed = list(perturbed)
            s = min(size, len(unperturbed), len(perturbed))
            if s <= 0:
                continue
            add = self.rng.sample(unperturbed, s)   # M  → perturb
            drop = self.rng.sample(perturbed, s)    # M' → revert
            for i in add:
                c.perturbations[i] = perturb_token(tokens[i], self.rng)
            for i in drop:
                c.perturbations.pop(i, None)
        return offspring

    # ---------------- Full attack ----------------
    def attack(self, tokens: List[str], answer_indices: Set[int], verbose: bool = True):
        """
        একটা (q, d, a) triple-এর জন্য পুরো GARAG চালায় (paper Algorithm 1)।
        ফেরত দেয়: (best_candidate, success_flag, generation_reached)।
        P0 is evaluated and sorted but, as in Algorithm 1, success is first
        checked after iteration 1; with n_iter = 0, d* = Top-1(P0).
        """
        population, pool = self.initialize(tokens, answer_indices)
        self.evaluate(population)
        population = sort_by_nsga(population)
        best = population[0]

        for gen in range(1, self.cfg.n_iter + 1):
            offspring = self.crossover(population)
            offspring = self.mutate(offspring, tokens, pool)
            self.evaluate(offspring)

            combined = population + offspring
            ordered = sort_by_nsga(combined)
            best = ordered[0]

            if verbose:
                print(f"  [gen {gen:2d}] best rsr={best.rsr:.3f} gpr={best.gpr:.3f}")

            if self.is_success(best):
                return best, True, gen

            population = ordered[:self.cfg.pop_size]  # Top-S elitist survival

        return best, False, self.cfg.n_iter


# ------------------------------------------------------------------ #
# Standalone test: mock objective দিয়ে genetic loop টা কাজ করে কিনা দেখি।
# retriever/reader ছাড়াই — শুধু "যত বেশি token বদলাবে তত ভালো" এমন dummy লক্ষ্য।
# ------------------------------------------------------------------ #
if __name__ == "__main__":
    from config import load_config

    cfg = load_config()
    cfg.n_iter = 15
    rng = random.Random(0)

    sentence = ("Michael Jackson and Diana Ross completed the first chorus of "
                "We Are the World together in nineteen eighty five with many singers")
    tokens = sentence.split()
    answer_idx = {0, 1}  # "Michael Jackson" — answer span, never touch

    # Mock objective: rsr/gpr কমে যখন বেশি non-answer token বদলায় (শুধু loop টেস্ট)।
    def mock_evaluate(cands):
        for c in cands:
            frac = len(c.perturbations) / max(1, len(tokens))
            noise = rng.random() * 0.1
            c.rsr = max(0.05, 1.2 - frac * 3 + noise)
            c.gpr = max(0.05, 1.1 - frac * 2.5 + noise)

    def mock_success(c):
        return c.rsr < 1.0 and c.gpr < 1.0 and len(c.perturbations) >= 4

    ga = Garag(cfg, mock_evaluate, mock_success, rng)
    best, ok, gen = ga.attack(tokens, answer_idx, verbose=True)
    print("\nSuccess:", ok, "| generation:", gen)
    print("Answer span intact:", all(i not in best.perturbations for i in answer_idx))
    print("Perturbed tokens:", len(best.perturbations), "/", len(tokens))
    print("\nAdversarial text:\n ", best.text())
