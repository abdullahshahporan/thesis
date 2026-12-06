"""
perturbations.py
----------------
Transformation function f from the GARAG paper (Sec. 3.1, Appendix A.1).

f applies ONE randomly chosen low-level operation to a single word token:

    - inner_shuffle : shuffle the letters of a subsequence inside a word (len > 3)
    - truncate      : remove up to 3 letters from the start or the end (len > 3)
    - keyboard_typo : replace one letter with a QWERTY-adjacent key
    - natural_typo  : replace the word with a misspelling people actually made

The operations follow Eger & Benz (2020), the source the paper cites (footnote 3).
natural_typo uses `en.natural`, the naturally occurring English typo table of
that benchmark: https://github.com/yannikbenz/zeroe (code/attacks/en.natural,
Apache-2.0; byte-identical to data/noise/en.natural in the official GARAG code,
https://github.com/zomss/GARAG). sha256 d15fdb2f106ec36c047a680e7d0f865e4dca837d83a50e5607d6584b5bd8aafb.
Each line is "word misspelling1 misspelling2 ...".
"""

import random
import re
from functools import lru_cache
from pathlib import Path

_NATURAL_FILE = Path(__file__).with_name("en.natural")
_WORD = re.compile(r"^[A-Za-z][A-Za-z'-]*$")

# QWERTY neighbours — used by keyboard_typo. Only lowercase letters; we preserve
# the original case afterwards.
_KEYBOARD_NEIGHBOURS = {
    "q": "wa",   "w": "qeas", "e": "wrsd", "r": "etdf", "t": "ryfg",
    "y": "tugh", "u": "yihj", "i": "uojk", "o": "ipkl", "p": "ol",
    "a": "qwsz", "s": "awedxz", "d": "serfcx", "f": "drtgvc", "g": "ftyhbv",
    "h": "gyujnb", "j": "huikmn", "k": "jiolm", "l": "kop",
    "z": "asx", "x": "zsdc", "c": "xdfv", "v": "cfgb", "b": "vghn",
    "n": "bhjm", "m": "njk",
}


@lru_cache(maxsize=1)
def natural_typos() -> dict:
    """word -> sorted misspellings. Duplicate lines are merged and the file's
    few markup artifacts (e.g. "[[", "?") are dropped."""
    table = {}
    for line in _NATURAL_FILE.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) < 2 or not _WORD.match(parts[0]):
            continue
        word, *variants = parts
        table.setdefault(word, set()).update(
            v for v in variants if _WORD.match(v) and v != word)
    return {w: sorted(v) for w, v in table.items() if v}


def _keep_case(original_char: str, new_char: str) -> str:
    """new_char কে original_char এর case অনুযায়ী মিলিয়ে দেয় (A vs a)।"""
    return new_char.upper() if original_char.isupper() else new_char.lower()


def inner_shuffle(word: str, rng: random.Random) -> str:
    """Shuffle a random subsequence of the inner letters (first and last stay)."""
    if len(word) <= 3:
        return word
    inner = word[1:-1]
    size = rng.randint(2, len(inner))
    start = rng.randint(0, len(inner) - size)
    piece = list(inner[start:start + size])
    for _ in range(5):
        rng.shuffle(piece)
        candidate = word[0] + inner[:start] + "".join(piece) + inner[start + size:] + word[-1]
        if candidate != word:
            return candidate
    return word


def truncate(word: str, rng: random.Random) -> str:
    """Remove 1-3 letters from the start or the end, keeping at least 3 letters."""
    if len(word) <= 3:
        return word
    n = rng.randint(1, min(3, len(word) - 3))
    return word[n:] if rng.random() < 0.5 else word[:-n]


def keyboard_typo(word: str, rng: random.Random) -> str:
    """একটা অক্ষরকে QWERTY-তে তার পাশের key দিয়ে replace করে।"""
    letter_positions = [i for i, c in enumerate(word) if c.lower() in _KEYBOARD_NEIGHBOURS]
    if not letter_positions:
        return word
    pos = rng.choice(letter_positions)
    neighbours = _KEYBOARD_NEIGHBOURS[word[pos].lower()]
    replacement = _keep_case(word[pos], rng.choice(neighbours))
    return word[:pos] + replacement + word[pos + 1:]


def natural_typo(word: str, rng: random.Random) -> str:
    """Replace the word with one of its recorded natural misspellings; a word
    not in the table is returned unchanged (as in Eger & Benz)."""
    table = natural_typos()
    if word in table:
        return rng.choice(table[word])
    lower = word.lower()
    if word[:1].isupper() and lower in table:
        typo = rng.choice(table[lower])
        return typo[:1].upper() + typo[1:]
    return word


_OPERATIONS = [inner_shuffle, truncate, keyboard_typo, natural_typo]


def perturb_token(word: str, rng: random.Random) -> str:
    """
    f(d_i): apply one randomly chosen operation. An operation that cannot change
    this word (too short, no recorded typo) gives way to another random one.
    Leading/trailing punctuation is kept, and only the alphanumeric core changes.
    """
    prefix = ""
    suffix = ""
    core = word
    while core and not core[0].isalnum():
        prefix += core[0]
        core = core[1:]
    while core and not core[-1].isalnum():
        suffix = core[-1] + suffix
        core = core[:-1]
    if len(core) < 2:
        return word  # কিছু perturb করার মতো নেই

    for op in rng.sample(_OPERATIONS, len(_OPERATIONS)):
        perturbed = op(core, rng)
        if perturbed != core:
            return prefix + perturbed + suffix
    return word


def is_perturbable(word: str) -> bool:
    """একটা token perturb করার যোগ্য কিনা (অন্তত ২টা alnum char আছে কিনা)।"""
    core = "".join(c for c in word if c.isalnum())
    return len(core) >= 2


if __name__ == "__main__":
    rng = random.Random(42)
    samples = ["Michael", "Jackson", "the", "government", "world,", "1985", "a", "of"]
    for w in samples:
        outs = {perturb_token(w, rng) for _ in range(6)}
        print(f"{w:12s} -> {sorted(outs)}")
