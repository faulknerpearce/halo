"""The MedCalc-Bench prompts and the held-out item format every MedCalc script shares: the system and user prompt over a
patient note, the key that tells a training note from a test note, and the eval item a test row becomes."""

SYSTEM = (
    "You are a helpful assistant for calculating a score for a given patient note. "
    "Please think step-by-step to solve the question and then generate the required score."
)
USER = (
    "Here is the patient note:\n{note}\n\nHere is the task:\n{question}\n\n"
    'End your reply with the final answer as JSON on its own line: {{"answer": <value>}}'
)


def note_key(row: dict[str, str]) -> str:
    """A note's first 200 characters, whitespace collapsed: the same case report reused with small edits shares it."""
    return " ".join(row["Patient Note"].split())[:200]


def test_item(row: dict[str, str]) -> dict:
    return {
        "id": f"medcalc-{row['Row Number']}",
        "group": row["Category"],
        "calculator": row["Calculator Name"],
        "system": SYSTEM,
        "user": USER.format(note=row["Patient Note"], question=row["Question"]),
        "gold": {
            "type": row["Output Type"],
            "answer": row["Ground Truth Answer"],
            "lower": row["Lower Limit"],
            "upper": row["Upper Limit"],
        },
    }
