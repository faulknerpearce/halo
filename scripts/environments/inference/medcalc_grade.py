"""Grades a MedCalc reply: the last {"answer": ...} JSON in the reply is right when it lies inside the item's lower and
upper limits (numbers), is the same month, day and year (dates), or the same weeks and days (gestational age). An item
with an `alternate` answer grades a reply equal to it as right_alternate."""

import json
import re

NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def locate_last_json(text: str, key: str) -> tuple[object, int, int] | None:
    """``(value, start, end)`` of the last JSON object in ``text`` that holds ``key``: the value under it and the
    object's character span, ``text[start:end]`` being the object."""
    decoder = json.JSONDecoder()
    for start in reversed([m.start() for m in re.finditer(r"\{", text)]):
        try:
            value, length = decoder.raw_decode(text[start:])
        except ValueError:
            continue
        if isinstance(value, dict) and key in value:
            return value[key], start, start + length
    return None


def last_json(text: str, key: str):
    """The value under ``key`` in the last JSON object in ``text`` that holds it."""
    found = locate_last_json(text, key)
    return None if found is None else found[0]


def grade_medcalc(item: dict, reply: dict) -> str:
    gold, answer = item["gold"], last_json(reply["text"], "answer")
    if answer is None:
        return "no_answer"
    found = NUMBER.findall(str(answer).replace(",", ""))
    if gold["type"] == "date" and gold["answer"].startswith("("):
        want = NUMBER.findall(gold["answer"])
        return "right" if found[:2] == want else "wrong"
    if gold["type"] == "date":
        want = [int(x) for x in NUMBER.findall(gold["answer"])]
        return "right" if [int(float(x)) for x in found[:3]] == want else "wrong"
    if not found:
        return "wrong"
    value = float(found[0])
    if float(gold["lower"]) <= value <= float(gold["upper"]):
        return "right"
    return "right_alternate" if "alternate" in gold and value == float(gold["alternate"]) else "wrong"
