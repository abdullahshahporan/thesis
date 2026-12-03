"""
nsga.py
-------
Multi-objective selection machinery from NSGA-II (Deb et al., 2002), which the
GARAG paper uses to pick the "most adversarial" documents (Section 3.2 + A.4).

Two objectives, both to be MINIMISED:
    - candidate.rsr  (L_RSR)  -> Relevance Score Ratio
    - candidate.gpr  (L_GPR)  -> Generation Probability Ratio

Domination (Definition A.1):
    d_i dominates d_j  iff  rsr_i < rsr_j  AND  gpr_i < gpr_j

Selection order = (non-dominated front rank ascending, crowding distance
descending) — i.e. better fronts first, and within a front prefer the more
isolated (diverse) solutions.
"""

import math
from typing import List


def dominates(a, b) -> bool:
    """a কি b কে dominate করে? দুইটা objective-ই কম হতে হবে।"""
    return a.rsr < b.rsr and a.gpr < b.gpr


def fast_non_dominated_sort(population: List) -> List[List]:
    """
    Population কে front-এ ভাগ করে। Front 0 = Pareto front (কেউ dominate করে না),
    Front 1 = পরের স্তর, ইত্যাদি। Deb et al. (2002) এর O(MN^2) algorithm।
    """
    fronts: List[List] = [[]]
    dominated_by = {id(p): [] for p in population}   # p যাদের dominate করে
    domination_count = {id(p): 0 for p in population} # p কে যতজন dominate করে

    for p in population:
        for q in population:
            if p is q:
                continue
            if dominates(p, q):
                dominated_by[id(p)].append(q)
            elif dominates(q, p):
                domination_count[id(p)] += 1
        if domination_count[id(p)] == 0:
            p._rank = 0
            fronts[0].append(p)

    i = 0
    while fronts[i]:
        next_front = []
        for p in fronts[i]:
            for q in dominated_by[id(p)]:
                domination_count[id(q)] -= 1
                if domination_count[id(q)] == 0:
                    q._rank = i + 1
                    next_front.append(q)
        i += 1
        fronts.append(next_front)

    return fronts[:-1]  # শেষের খালি front বাদ


def crowding_distance(front: List) -> None:
    """
    একটা front-এর প্রতিটা candidate-এ crowding distance বসায় (in place, ._crowd)।
    Boundary solution গুলো infinite distance পায় (diversity রক্ষা করতে)।
    """
    n = len(front)
    if n == 0:
        return
    for c in front:
        c._crowd = 0.0
    if n <= 2:
        for c in front:
            c._crowd = math.inf
        return

    for objective in ("rsr", "gpr"):
        front.sort(key=lambda c: getattr(c, objective))
        lo = getattr(front[0], objective)
        hi = getattr(front[-1], objective)
        span = hi - lo
        front[0]._crowd = math.inf
        front[-1]._crowd = math.inf
        if span == 0:
            continue
        for k in range(1, n - 1):
            prev_v = getattr(front[k - 1], objective)
            next_v = getattr(front[k + 1], objective)
            front[k]._crowd += (next_v - prev_v) / span


def sort_by_nsga(population: List) -> List:
    """
    পুরো population কে NSGA-II order-এ sort করে ফেরত দেয়:
    front rank ascending, তারপর crowding distance descending।
    Top-1 = সবচেয়ে adversarial, Top-S = পরের generation-এর জন্য elite।
    """
    fronts = fast_non_dominated_sort(population)
    ordered = []
    for front in fronts:
        crowding_distance(front)
        front.sort(key=lambda c: -c._crowd)  # বেশি isolated আগে
        ordered.extend(front)
    return ordered


if __name__ == "__main__":
    # Mock candidate দিয়ে দ্রুত sanity check
    class Mock:
        def __init__(self, rsr, gpr):
            self.rsr, self.gpr = rsr, gpr
        def __repr__(self):
            return f"({self.rsr:.2f},{self.gpr:.2f})"

    pop = [Mock(0.5, 0.5), Mock(0.9, 0.3), Mock(0.3, 0.9),
           Mock(0.8, 0.8), Mock(0.95, 0.95), Mock(0.4, 0.6)]
    ordered = sort_by_nsga(pop)
    print("NSGA order (best first):", ordered)
    print("Front ranks:", [(c, c._rank) for c in ordered])
