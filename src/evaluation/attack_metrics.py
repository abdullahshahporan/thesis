"""Outcome helpers with separate targeted-poisoning and answer-loss semantics."""


def target_success(label: str) -> bool | None:
    return None if label == "ambiguous" else label == "target"


def correct_answer_loss(label: str) -> bool | None:
    return None if label == "ambiguous" else label != "correct"
