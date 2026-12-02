"""Checks that catch hallucinations. Used live by the agent AND offline by step 5 (KPIs).

* groundedness   : every number the LLM writes must exist in the facts/evidence it was given
* citation check : every [chunk-id] the LLM cites must be a real chunk it was actually shown
"""
import re

NUM = re.compile(r"(?<![\w#])\d+(?:,\d{3})*(?:\.\d+)?")
CITE = re.compile(r"\[([^\[\]]+#[^\[\]]+)\]")


def _numbers(text: str):
    out = set()
    for n in NUM.findall(text):
        v = float(n.replace(",", ""))
        out.add(round(v, 1))
    return out


def number_in_text(value: float, text: str) -> bool:
    return round(float(value), 1) in _numbers(" ".join(text.split()))


def groundedness(answer: str, context: str):
    """Share of numbers in the answer that also appear in the context. 1.0 = nothing invented."""
    answer_nums = {n for n in _numbers(answer) if n not in (1, 2, 3, 4, 5)}   # ignore list numbering
    if not answer_nums:
        return 1.0, []
    allowed = _numbers(context)
    unsupported = sorted(n for n in answer_nums if n not in allowed)
    return round(1 - len(unsupported) / len(answer_nums), 3), unsupported


def citation_accuracy(answer: str, valid_ids: set):
    cited = CITE.findall(answer)
    if not cited:
        return 0.0, cited
    good = [c for c in cited if c in valid_ids]
    return round(len(good) / len(cited), 3), cited
