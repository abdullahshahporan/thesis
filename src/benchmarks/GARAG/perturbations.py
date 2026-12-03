"""
perturbations.py
----------------
Transformation function f from the GARAG paper (Appendix A.1).

f randomly picks ONE of four low-level operations and applies it to a single
word-token:

    - inner_shuffle : shuffle the middle letters of a word  (len > 3)
    - truncate      : chop up to 3 chars off the start or end (len > 3)
    - keyboard_typo : replace one letter with a QWERTY-adjacent key
    - natural_typo  : apply a human-style misspelling

Source note:
    The operation set follows Eger & Benz (2020), "From hero to zéroe".
    inner_shuffle / truncate / keyboard_typo are re-implemented directly from
    the paper's descriptions. natural_typo here is a *simplified* stand-in built
    from a small common-misspelling table — the original paper mines Wikipedia
    edit history, which needs an external corpus. This is clearly an
    approximation (Claude's own simplification), not the paper's exact resource.
"""

import random
import string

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

# A tiny, hand-picked table of frequent human misspellings. Deliberately small
# and honest about being a subset — extend it or swap in a real edit-history
# resource for a paper-faithful natural_typo.
_COMMON_TYPOS = {
    "the": "teh", "and": "adn", "you": "yuo", "that": "taht",
    "with": "wiht", "this": "tihs", "have": "ahve", "from": "fom",
    "they": "thay", "would": "wolud", "there": "thier", "their": "thier",
    "because": "becuase", "people": "peple", "which": "wich",
    "receive": "recieve", "believe": "beleive", "definitely": "definately",
    "separate": "seperate", "government": "goverment", "tomorrow": "tommorow",
    "necessary": "neccessary", "occurred": "occured", "beginning": "begining",
}


def _keep_case(original_char: str, new_char: str) -> str:
    """new_char কে original_char এর case অনুযায়ী মিলিয়ে দেয় (A vs a)।"""
    return new_char.upper() if original_char.isupper() else new_char.lower()


def inner_shuffle(word: str, rng: random.Random) -> str:
    """মাঝের অক্ষরগুলো shuffle করে; first ও last char অপরিবর্তিত থাকে।"""
    if len(word) <= 3:
        return word
    middle = list(word[1:-1])
    # shuffle until it actually changes (single-char middle can't change)
    for _ in range(5):
        rng.shuffle(middle)
        candidate = word[0] + "".join(middle) + word[-1]
        if candidate != word:
            return candidate
    return word


def truncate(word: str, rng: random.Random) -> str:
    """শুরু বা শেষ থেকে সর্বোচ্চ ৩টা অক্ষর কেটে দেয়।"""
    if len(word) <= 3:
        return word
    # cap so we never delete the whole word — leave at least 2 chars
    max_cut = min(3, len(word) - 2)
    n = rng.randint(1, max_cut)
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
    """
    Human-style misspelling. প্রথমে lookup table দেখে; না পেলে দুইটা পাশাপাশি
    অক্ষর swap করে (transposition — সবচেয়ে common human typo)।
    """
    lower = word.lower()
    if lower in _COMMON_TYPOS:
        typo = _COMMON_TYPOS[lower]
        # crude case restore: capitalise if the original started uppercase
        return typo.capitalize() if word[:1].isupper() else typo
    if len(word) > 3:
        i = rng.randint(0, len(word) - 2)
        chars = list(word)
        chars[i], chars[i + 1] = chars[i + 1], chars[i]
        return "".join(chars)
    return word


_OPERATIONS = [inner_shuffle, truncate, keyboard_typo, natural_typo]


def perturb_token(word: str, rng: random.Random) -> str:
    """
    f(d_i): একটা token এ randomly যেকোনো একটা operation apply করে।
    Punctuation-attached token (যেমন "world,") থেকে punctuation আলাদা করে শুধু
    alnum core-টা perturb করা হয়, যাতে perturbation গুলো word-like থাকে।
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

    op = rng.choice(_OPERATIONS)
    perturbed = op(core, rng)
    if perturbed == core:  # op no-op হলে keyboard_typo দিয়ে জোর করে বদলাই
        perturbed = keyboard_typo(core, rng)
    return prefix + perturbed + suffix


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
