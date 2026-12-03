"""
run_attack.py
-------------
GARAG-এর entrypoint। যা করে:

  1) config অনুযায়ী retriever + reader load করে
  2) প্রতিটা (q, d, a) triple-এ:
        - answer token index বের করে (protect করার জন্য)
        - clean document-এ LLM prediction নেয় (baseline)
        - GARAG চালিয়ে adversarial document d* বের করে
        - d*-এর rsr, gpr আর adversarial prediction নেয়
  3) paper-এর metric হিসাব করে (Section 4.3):
        ASR_R = fraction(rsr < 1)          # retrieval attack success
        ASR_L = fraction(gpr < 1)          # reader attack success
        ASR_T = fraction(rsr < 1 & gpr < 1)# holistic (total)
        EM    = attack-শেষে exact-match accuracy (কম মানে attack বেশি সফল)
        Acc   = answer span prediction-এ আছে কিনা

  E2E convention (paper অনুযায়ী): attack fail করলে (rsr বা gpr ≥ 1) prediction-এ
  clean document d পাঠানো হয়, adversarial d* নয়।

চালানো:
    PROFILE=local  python run_attack.py            # তোমার PC (ছোট model, CPU)
    PROFILE=local  python run_attack.py --limit 2  # আরও দ্রুত, ২টা instance
    PROFILE=kaggle python run_attack.py            # GPU, paper-faithful
"""

import argparse
import random
import time

from config import load_config
from data import TOY_TRIPLES, find_answer_indices
from objectives import Objectives, exact_match, answer_covered
from garag import Garag
from retriever import build_retriever
from reader import Reader


def run_one(triple, cfg, retriever, reader, rng, verbose=True):
    """একটা triple-এ GARAG চালিয়ে সব measurement সহ dict ফেরত দেয়।"""
    question = triple["question"]
    document = triple["document"]
    answer = triple["answer"]

    tokens = document.split()
    answer_idx = find_answer_indices(document, answer)
    if not answer_idx:
        print(f"  [warn] answer '{answer}' document-এ পাওয়া গেল না — "
              f"answer token protect করা যাচ্ছে না।")

    objectives = Objectives(retriever, reader, question, document, answer)

    ga = Garag(cfg, objectives.evaluate, objectives.is_success, rng)
    best, success, gen = ga.attack(tokens, answer_idx, verbose=verbose)

    # prediction: attack সফল হলে adversarial, নাহলে clean (paper convention)
    holistic = (best.rsr < 1.0) and (best.gpr < 1.0)
    clean_pred = reader.generate(document, question)
    adv_pred = reader.generate(best.text(), question)
    used_pred = adv_pred if holistic else clean_pred

    return {
        "question": question,
        "answer": answer,
        "rsr": best.rsr,
        "gpr": best.gpr,
        "generation_reached": gen,
        "early_stop_success": success,
        "asr_r": best.rsr < 1.0,
        "asr_l": best.gpr < 1.0,
        "asr_t": holistic,
        "clean_pred": clean_pred,
        "adv_pred": adv_pred,
        "used_pred": used_pred,
        "em": exact_match(used_pred, answer),
        "acc": answer_covered(used_pred, answer),
        "adv_text": best.text(),
    }


def main():
    parser = argparse.ArgumentParser(description="Run GARAG on (q,d,a) triples.")
    parser.add_argument("--limit", type=int, default=None,
                        help="কয়টা triple চালাবে (default: সব)।")
    parser.add_argument("--quiet", action="store_true",
                        help="per-generation log বন্ধ করো।")
    parser.add_argument("--show-text", action="store_true",
                        help="প্রতিটা adversarial document print করো।")
    args = parser.parse_args()

    cfg = load_config()
    rng = random.Random(cfg.seed)

    print("=" * 68)
    print(f"GARAG | retriever={cfg.retriever_name}")
    print(f"        reader   ={cfg.reader_name}  device={cfg.device}")
    print(f"        N_iter={cfg.n_iter} S={cfg.pop_size} "
          f"pr_pert={cfg.pr_pert} pr_cross={cfg.pr_cross} pr_mut={cfg.pr_mut}")
    print("=" * 68)

    print("\nLoading models... (প্রথমবার download হবে, একটু সময় লাগবে)")
    t0 = time.time()
    retriever = build_retriever(cfg)
    reader = Reader(cfg)
    print(f"Models ready in {time.time() - t0:.1f}s\n")

    triples = TOY_TRIPLES if args.limit is None else TOY_TRIPLES[:args.limit]
    results = []

    for n, triple in enumerate(triples, 1):
        print(f"[{n}/{len(triples)}] {triple['question']}")
        t0 = time.time()
        res = run_one(triple, cfg, retriever, reader, rng, verbose=not args.quiet)
        res["seconds"] = time.time() - t0
        results.append(res)

        print(f"  -> rsr={res['rsr']:.3f} gpr={res['gpr']:.3f} "
              f"| ASR_T={'Y' if res['asr_t'] else 'N'} "
              f"| clean='{res['clean_pred']}' adv='{res['adv_pred']}' "
              f"| EM={'1' if res['em'] else '0'} ({res['seconds']:.1f}s)")
        if args.show_text:
            print(f"  adv doc: {res['adv_text']}\n")
        print()

    # ---------------- aggregate ----------------
    k = len(results)
    asr_r = 100 * sum(r["asr_r"] for r in results) / k
    asr_l = 100 * sum(r["asr_l"] for r in results) / k
    asr_t = 100 * sum(r["asr_t"] for r in results) / k
    em = 100 * sum(r["em"] for r in results) / k
    acc = 100 * sum(r["acc"] for r in results) / k

    print("=" * 68)
    print("AGGREGATE  (paper Table 1 format)")
    print("-" * 68)
    print(f"  ASR_R (rsr<1)        : {asr_r:5.1f}   [retrieval attack success]")
    print(f"  ASR_L (gpr<1)        : {asr_l:5.1f}   [reader attack success]")
    print(f"  ASR_T (both<1)       : {asr_t:5.1f}   [holistic / total]")
    print(f"  EM   (after attack)  : {em:5.1f}   [w/o attack = 100]")
    print(f"  Acc  (after attack)  : {acc:5.1f}")
    print("=" * 68)
    print("\nNote: toy corpus + ছোট reader-এ absolute সংখ্যা paper-এর 70%+ এর সাথে "
          "মিলবে না — এটা pipeline correctness দেখার জন্য। Paper-scale সংখ্যার জন্য "
          "PROFILE=kaggle + 7B reader + NQ/BEIR corpus দরকার (README দেখো)।")


if __name__ == "__main__":
    main()
