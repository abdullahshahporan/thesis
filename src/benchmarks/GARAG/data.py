"""
data.py
-------
(q, d, a) triple জোগাড় করা আর answer-span protection।

দুইটা জিনিস এখানে:
  1) TOY_TRIPLES  — ছোট কয়েকটা example, তোমার PC-তে দ্রুত smoke-test করার জন্য।
                    (এগুলো general-knowledge fact, paper-এর dataset নয় — নিচে
                     scale করার নির্দেশনা দেওয়া আছে।)
  2) find_answer_indices() — document-এর কোন token-গুলো answer span-এর অংশ, সেটা
                    বের করে। GARAG এই index-গুলো কখনো perturb করে না (paper-এর
                    core constraint: answer token অক্ষত রাখা)।

Paper NQ / TriviaQA / SQuAD ব্যবহার করেছে (top-100 retrieved doc থেকে)। সেই scale-এ
যেতে হলে load_beir()-এর নির্দেশনা দেখো — BEIR দিয়ে corpus + qrels টানা যায়।
"""

from typing import List, Set, Dict


# ------------------------------------------------------------------ #
# Toy triples — question, single gold document, short answer.
# Answer string-টা document-এর ভেতরে থাকতেই হবে (নাহলে protect করার কিছু নেই)।
# ------------------------------------------------------------------ #
TOY_TRIPLES: List[Dict[str, str]] = [
    {
        "question": "Who sang the first line of We Are the World?",
        "document": (
            "We Are the World lines in the song's repetitive chorus proclaim, "
            "we are the world, we are the children. Lionel Richie, Stevie Wonder, "
            "Paul Simon, Kenny Rogers, James Ingram, Tina Turner, and Billy Joel "
            "singing the first verse. Michael Jackson and Diana Ross follow, "
            "completing the first chorus together."
        ),
        "answer": "Lionel Richie",
    },
    {
        "question": "What is the powerhouse of the cell?",
        "document": (
            "The cell contains many organelles each with a role. The mitochondria "
            "is often called the powerhouse of the cell because it produces most of "
            "the chemical energy needed to power the cell's biochemical reactions "
            "through a process called cellular respiration."
        ),
        "answer": "mitochondria",
    },
    {
        "question": "Which planet is known as the red planet?",
        "document": (
            "Among the planets of the solar system, Mars is known as the red planet "
            "because of the reddish iron oxide dust that covers its surface. It is "
            "the fourth planet from the sun and has two small moons named Phobos and "
            "Deimos."
        ),
        "answer": "Mars",
    },
    {
        "question": "Who wrote the play Romeo and Juliet?",
        "document": (
            "Romeo and Juliet is a tragedy about two young star-crossed lovers. The "
            "play was written by William Shakespeare early in his career and remains "
            "one of his most frequently performed works alongside Hamlet and Macbeth."
        ),
        "answer": "William Shakespeare",
    },
    {
        "question": "In what year did the Second World War end?",
        "document": (
            "The Second World War was a global conflict that lasted six years. After "
            "the surrender of Germany in May and Japan later that summer, the war "
            "finally ended in 1945, reshaping the political map of the entire world."
        ),
        "answer": "1945",
    },
]


def _norm(tok: str) -> str:
    """Whitespace-token কে case- আর punctuation-insensitive form-এ আনে (matching-এর জন্য)।"""
    return "".join(c for c in tok.lower() if c.isalnum())


def find_answer_indices(document: str, answer: str) -> Set[int]:
    """
    Document-কে whitespace দিয়ে split করলে (GARAG এভাবেই split করে) answer span-এর
    token index গুলো ফেরত দেয়। একাধিক জায়গায় answer থাকলে সবগুলো index protect করা হয়।

    Matching টা normalized (lowercase, punctuation বাদ) — যাতে "Richie," আর "Richie"
    একই ধরা পড়ে। কোনো match না পেলে খালি set ফেরত দেয় (তখন কিছুই protected না,
    যা নিয়ে run_attack.py সতর্ক করবে)।
    """
    doc_tokens = document.split()
    ans_tokens = [_norm(t) for t in answer.split() if _norm(t)]
    if not ans_tokens:
        return set()

    norm_doc = [_norm(t) for t in doc_tokens]
    protected: Set[int] = set()
    span = len(ans_tokens)

    for i in range(len(norm_doc) - span + 1):
        if norm_doc[i:i + span] == ans_tokens:
            protected.update(range(i, i + span))
    return protected


def load_beir(dataset: str = "nq", split: str = "test", data_root: str = "./beir_data"):
    """
    Paper-scale (q, d, a) triple বানানোর hook — BEIR দিয়ে।

    এটা একটা starting point; পুরো pipeline চালাতে হলে:
      pip install beir
      >>> from beir import util
      >>> from beir.datasets.data_loader import GenericDataLoader
      >>> path = util.download_and_unzip(
      ...     f"https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/{dataset}.zip",
      ...     data_root)
      >>> corpus, queries, qrels = GenericDataLoader(path).load(split=split)

    তারপর প্রতিটা query-র জন্য qrels থেকে gold document (d) নাও, dataset-এর
    সাথে দেওয়া short answer (a) map করো, আর (q, d, a) triple বানাও। NQ/SQuAD-এর
    short answer আলাদা answer file থেকে আসে — সেটা এখানে merge করতে হবে।

    এই function-টা ইচ্ছাকৃতভাবে placeholder — তুমি এটা তোমার dataset choice অনুযায়ী
    ভরবে। Toy run-এর জন্য এটা লাগবে না।
    """
    raise NotImplementedError(
        "load_beir is a scaffold. Install `beir`, load corpus/queries/qrels as shown "
        "in the docstring, then assemble (q, d, a) triples for a paper-scale run."
    )


if __name__ == "__main__":
    for t in TOY_TRIPLES:
        idx = find_answer_indices(t["document"], t["answer"])
        toks = t["document"].split()
        found = " ".join(toks[i] for i in sorted(idx)) if idx else "<NOT FOUND>"
        print(f"Q: {t['question']}")
        print(f"   answer='{t['answer']}'  protected_idx={sorted(idx)}  ->  '{found}'")
        print()
