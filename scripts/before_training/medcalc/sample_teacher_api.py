#!/usr/bin/env python
"""Samples a hosted teacher's replies to MedCalc training notes over an OpenAI-compatible chat API, in the sample
records ``sample_own_vllm.py`` writes: each note's system and user messages are answered ``--samples`` times, and every
reply is stored with its thinking, text, answer, token count and whether it ended its turn. The key is read from the
environment variable ``--key_env`` and is never logged. A rerun answers only the (note, sample) pairs the file lacks.
``--only_ids`` limits the notes to the ids a file lists. With ``--gold_hint`` each user message also carries the note's
gold answer and its dataset explanation, read from ``--train``, with the instruction to solve the task in the model's own
words; the stored records then carry ``"gold_hint": true``, and the rows built from them keep the plain prompt.

    NEBIUS_API_KEY=... python -m scripts.before_training.medcalc.sample_teacher_api --rows rows.jsonl --out samples.jsonl \
        --model deepseek-ai/DeepSeek-V4.1-Flash-1017 --per_calculator 20 --extra_body '{"chat_template_kwargs": {"enable_thinking": false}}'
"""

import argparse
import hashlib
import json
import logging
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from itertools import chain, zip_longest
from pathlib import Path
from typing import Any

from scripts.before_training.medcalc.draw_items import load_csv
from scripts.before_training.medcalc.medcalc_prompts import test_item
from scripts.before_training.medcalc.sample_own_vllm import build_sample, find_done
from scripts.environments.inference.qwen_replies import TEMPERATURE, TOP_P, Reply, build_seed

logger = logging.getLogger(__name__)

# The draw of notes per calculator, the same as qwen_teacher_sample.py's, so every teacher is probed on the same notes.
NOTE_SEED = 20261212
NOTE_PREFIX = "medcalc-train-"
# Appended to the user message in ``--gold_hint`` mode; the explanation ends in the dataset's own answer line.
GOLD_HINT = (
    "\n\nReference for the task above, for your use only:\n"
    "Answer: {answer}\n"
    "Explanation:\n{explanation}\n\n"
    'Solve the task above in your own words. Open with the line "Let\'s go through the {calculator} criteria step by step." Then '
    "list each criterion in turn with the value from the patient note and the points it earns, add the points to a "
    "total, and end with the answer as JSON on its own line in the format already stated. Write it straight through: "
    "do not revise, second-guess or recompute. Do not mention the reference, an answer you were given or any "
    "explanation that was provided."
)
# The hints of the APACHE II Score, which asks for its own form of reply: the compact one takes its 14 criteria one at a
# time; the table one first writes the criteria out with their point bands. The others take ``GOLD_HINT``.
APACHE_COMPACT_GOLD_HINT = (
    "\n\nReference for the task above, for your use only:\n"
    "Answer: {answer}\n"
    "Explanation:\n{explanation}\n\n"
    "Solve the task above in your own words. Open with the line \"Let's go through the APACHE II Score criteria step by "
    "step.\" Then take the 14 criteria one at a time, in the order of the reference's list. For each one, quote the "
    "patient's value from the note, show any conversion or calculation it needs (the mean arterial pressure from the "
    "blood pressure, the PaO₂ or A-a gradient route for oxygenation, the Glasgow Coma Scale from its parts, the "
    "temperature in °C), name the band the value falls in, give the points that band earns and write the running total. "
    "If the note gives no value for a criterion, say so and take 0 points for it. After the last criterion add the "
    "points up, state the sum and end with the answer as JSON on its own line in the format already stated. Write it "
    "straight through: do not revise, second-guess or recompute. Do not mention the reference, an answer you were given "
    "or any explanation that was provided."
)
APACHE_GOLD_HINT = (
    "\n\nReference for the task above, for your use only:\n"
    "Answer: {answer}\n"
    "Explanation:\n{explanation}\n\n"
    "Solve the task above in your own words. Open with the line \"Let's go through the APACHE II Score "
    'criteria step by step." Then write out the 14 criteria, numbered, each with all of its point bands. '
    "Then go through the patient's note: take the 14 criteria one at a time, in the same order. For each "
    "one, quote the patient's value from the note, show any conversion or calculation it needs (the mean "
    "arterial pressure from the blood pressure, the PaO₂ or A-a gradient route for oxygenation, the "
    "Glasgow Coma Scale from its parts, the temperature in °C), name the band the value falls in, give "
    "the points that band earns and write the running total. If the note gives no value for a criterion, "
    "say so and take 0 points for it. After the last criterion add the points up, state the sum and end "
    "with the answer as JSON on its own line in the format already stated. Write it straight through: do "
    "not revise, second-guess or recompute. Do not mention the reference, an answer you were given or "
    "any explanation that was provided."
)
APACHE_HINTS = {"table": APACHE_GOLD_HINT, "compact": APACHE_COMPACT_GOLD_HINT}
# The hint of the Glasgow-Blatchford Bleeding Score: its criteria written out with their point bands, then the note taken
# through them.
GBS_GOLD_HINT = (
    "\n\nReference for the task above, for your use only:\n"
    "Answer: {answer}\n"
    "Explanation:\n{explanation}\n\n"
    "Solve the task above in your own words. Open with the line \"Let's go through the Glasgow-Blatchford "
    'Bleeding Score criteria step by step." Then write out the criteria, numbered, each with all of its '
    "point bands: blood urea nitrogen, hemoglobin for men, hemoglobin for women, systolic blood "
    "pressure, pulse, melena, recent syncope, hepatic disease and cardiac failure. Then go through the "
    "patient's note: take the criteria one at a time, in the same order, using the hemoglobin criterion "
    "of the patient's sex and saying that the other does not apply. For each one, quote the patient's "
    "value or the words of the note that settle it (black or tarry stools for melena, a faint or a loss "
    "of consciousness for syncope, cirrhosis or liver disease for hepatic disease, heart failure or a "
    "reduced ejection fraction for cardiac failure), name the band the value falls in or the answer, yes "
    "or no, give the points that earns and write the running total. If the note gives no value for a "
    "criterion, say so and take 0 points for it. After the last criterion add the points up, state the "
    "sum and end with the answer as JSON on its own line in the format already stated. Write it straight "
    "through: do not revise, second-guess or recompute. Do not mention the reference, an answer you were "
    "given or any explanation that was provided."
)
# The hint of a calculator that asks for its own form of reply, by the calculator's name.
CALCULATOR_HINTS = {"APACHE II Score": APACHE_GOLD_HINT, "Glasgow-Blatchford Bleeding Score (GBS)": GBS_GOLD_HINT}
BASE_URL = "https://api.tokenfactory.nebius.com/v1"
RETRY_STATUSES = frozenset({408, 409, 429, 500, 502, 503, 504})
ATTEMPTS = 6

# One request body in, one decoded response out.
Transport = Callable[[dict[str, Any]], dict[str, Any]]


def select_per_calculator(rows: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """``count`` rows of each calculator in an order that depends on the row id alone; every row when ``count`` is 0."""
    if not count:
        return rows
    by_calculator: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_calculator[row["calculator"]].append(row)
    chosen: list[dict[str, Any]] = []
    for name in sorted(by_calculator):
        ordered = sorted(
            by_calculator[name], key=lambda row: hashlib.sha256(f"{NOTE_SEED}:{row['id']}".encode()).digest()
        )
        chosen.extend(ordered[:count])
    return chosen


class Spend:
    """The dollars the replies so far cost, from the API's token counts; once past ``limit`` no new request starts."""

    def __init__(self, usd_per_million_in: float, usd_per_million_out: float, limit: float | None) -> None:
        self.rates = (usd_per_million_in, usd_per_million_out)
        self.limit = limit
        self.total = 0.0
        self._lock = threading.Lock()

    def add(self, usage: dict[str, Any]) -> None:
        cost = (
            usage.get("prompt_tokens", 0) * self.rates[0] + usage.get("completion_tokens", 0) * self.rates[1]
        ) / 1e6
        with self._lock:
            self.total += cost

    def is_spent(self) -> bool:
        return self.limit is not None and self.total >= self.limit


def interleave(items: list[tuple[dict[str, Any], int]]) -> list[tuple[dict[str, Any], int]]:
    """``items`` taking one row of each calculator in turn, so a run stopped early covers every calculator alike."""
    by_calculator: dict[str, list[tuple[dict[str, Any], int]]] = defaultdict(list)
    for item in items:
        by_calculator[item[0]["calculator"]].append(item)
    return [item for item in chain.from_iterable(zip_longest(*by_calculator.values())) if item is not None]


def select_ids(rows: list[dict[str, Any]], ids: set[str]) -> list[dict[str, Any]]:
    """The rows whose id is in ``ids``, in the order of ``rows``."""
    return [row for row in rows if row["id"] in ids]


def read_ids(path: Path) -> set[str]:
    """The note ids a file lists: a JSON list, or one id per line."""
    text = path.read_text(encoding="utf-8")
    return set(json.loads(text)) if text.lstrip().startswith("[") else set(text.split())


def read_gold_answers(train_csv: Path) -> dict[str, str]:
    """The gold answer of each training note, by row id, from MedCalc-Bench Verified's train_data.csv."""
    return {f"{NOTE_PREFIX}{row['Row Number']}": test_item(row)["gold"]["answer"] for row in load_csv(train_csv)}


def hint_messages(
    row: dict[str, Any], answer: str, calculator_hints: dict[str, str] = CALCULATOR_HINTS
) -> list[dict[str, Any]]:
    """The row's system and user messages, the user message followed by the gold answer and the row's explanation in
    the hint ``calculator_hints`` holds for the row's calculator, else ``GOLD_HINT``."""
    system, user = row["messages"][:2]
    template = calculator_hints.get(row["calculator"], GOLD_HINT)
    hint = template.format(answer=answer, explanation=row["messages"][2]["content"], calculator=row["calculator"])
    return [system, {**user, "content": user["content"] + hint}]


def build_request(
    model: str, messages: list[dict[str, Any]], max_tokens: int, seed: int, extra: dict[str, Any]
) -> dict:
    return {
        "model": model,
        "messages": messages,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": max_tokens,
        "seed": seed,
        **extra,
    }


def parse_reply(response: dict[str, Any]) -> Reply:
    """The reply a chat response holds: the message's reasoning (any field a server uses for it) and content, the
    completion's token count, and whether the model stopped on its own rather than at the token cap."""
    choice = response["choices"][0]
    message = choice["message"]
    thinking = message.get("reasoning_content") or message.get("reasoning") or ""
    tokens = response.get("usage", {}).get("completion_tokens", 0)
    return Reply(thinking, message.get("content") or "", tokens, choice.get("finish_reason") == "stop")


def build_http_transport(base_url: str, key: str) -> Transport:
    def send(body: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(  # noqa: S310  # the URL is the configured API endpoint
            f"{base_url}/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        )
        for attempt in range(ATTEMPTS):
            try:
                with urllib.request.urlopen(request, timeout=300) as response:  # noqa: S310
                    return json.loads(response.read())
            except urllib.error.HTTPError as error:
                if error.code not in RETRY_STATUSES or attempt == ATTEMPTS - 1:
                    raise RuntimeError(f"the API answered HTTP {error.code}: {error.read()[:300]!r}") from None
            except (urllib.error.URLError, TimeoutError):
                if attempt == ATTEMPTS - 1:
                    raise
            time.sleep(2**attempt)
        raise AssertionError("unreachable")

    return send


def sample_replies(
    rows: list[dict[str, Any]],
    samples: int,
    send: Transport,
    model: str,
    max_tokens: int,
    extra: dict[str, Any],
    out: Path,
    workers: int,
    spend: Spend | None = None,
    gold_answers: dict[str, str] | None = None,
    calculator_hints: dict[str, str] = CALCULATOR_HINTS,
) -> int:
    """Appends each row's missing samples to ``out`` and returns how many it wrote. Once ``spend`` is past its limit no
    new request starts; a rerun picks up the rest. With ``gold_answers`` each request carries its row's hint, from
    ``calculator_hints`` or the general one, and its record is marked ``"gold_hint": true``."""
    done = find_done(out)
    todo = interleave(
        [(row, sample) for sample in range(1, samples + 1) for row in rows if (row["id"], sample) not in done]
    )

    def answer(item: tuple[dict[str, Any], int]) -> dict[str, Any] | None:
        if spend is not None and spend.is_spent():
            return None
        row, sample = item
        messages = (
            row["messages"][:2]
            if gold_answers is None
            else hint_messages(row, gold_answers[row["id"]], calculator_hints)
        )
        body = build_request(model, messages, max_tokens, build_seed(row["id"], sample), extra)
        response = send(body)
        if spend is not None:
            spend.add(response.get("usage", {}))
        record = build_sample(row, sample, parse_reply(response))
        return record if gold_answers is None else {**record, "gold_hint": True}

    written = 0
    with out.open("a", encoding="utf-8") as handle, ThreadPoolExecutor(workers) as pool:
        for record in pool.map(answer, todo):
            if record is None:
                continue
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            handle.flush()
            written += 1
            if written % 50 == 0:
                logger.info("%d of %d replies written.", written, len(todo))
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=Path, required=True, help="rows.jsonl of MedCalc training rows")
    parser.add_argument("--out", type=Path, required=True, help="samples.jsonl, appended to")
    parser.add_argument("--model", required=True, help="The API's model id")
    parser.add_argument("--base_url", default=BASE_URL)
    parser.add_argument("--key_env", default="NEBIUS_API_KEY", help="Environment variable holding the API key")
    parser.add_argument("--samples", type=int, default=1, help="Replies per note")
    parser.add_argument("--per_calculator", type=int, default=0, help="Notes per calculator; every note when 0")
    parser.add_argument("--max_new_tokens", type=int, default=4096)
    parser.add_argument("--extra_body", default="{}", help="JSON object merged into every request body")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--usd_per_million_in", type=float, default=0.0, help="Input price, to count the spend")
    parser.add_argument("--usd_per_million_out", type=float, default=0.0, help="Output price, to count the spend")
    parser.add_argument("--stop_after_usd", type=float, help="Start no new request once this much is spent")
    parser.add_argument("--only_ids", type=Path, help="Sample only the note ids this file lists (JSON list or lines)")
    parser.add_argument("--gold_hint", action="store_true", help="Give the model the gold answer and explanation")
    parser.add_argument("--train", type=Path, help="MedCalc-Bench Verified train_data.csv, for --gold_hint")
    parser.add_argument(
        "--apache_hint",
        choices=sorted(APACHE_HINTS),
        default="table",
        help="Which hint a row of the APACHE II Score takes under --gold_hint",
    )
    args = parser.parse_args(argv)
    if args.gold_hint and args.train is None:
        parser.error("--gold_hint needs --train, the file the gold answers come from")
    key = os.environ.get(args.key_env)
    if not key:
        sys.stderr.write(f"set {args.key_env} to the API key\n")
        return 2
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    lines = args.rows.read_text(encoding="utf-8").splitlines()
    rows = [row for row in map(json.loads, filter(str.strip, lines)) if row["id"].startswith(NOTE_PREFIX)]
    if args.only_ids is not None:
        rows = select_ids(rows, read_ids(args.only_ids))
    gold_answers = read_gold_answers(args.train) if args.gold_hint else None
    if gold_answers is not None and (missing := [row["id"] for row in rows if row["id"] not in gold_answers]):
        parser.error(f"{len(missing)} notes have no gold answer in {args.train}, e.g. {missing[0]}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    spend = Spend(args.usd_per_million_in, args.usd_per_million_out, args.stop_after_usd)
    written = sample_replies(
        select_per_calculator(rows, args.per_calculator),
        args.samples,
        build_http_transport(args.base_url, key),
        args.model,
        args.max_new_tokens,
        json.loads(args.extra_body),
        args.out,
        args.workers,
        spend,
        gold_answers,
        {**CALCULATOR_HINTS, "APACHE II Score": APACHE_HINTS[args.apache_hint]},
    )
    logger.info("Wrote %d replies to %s, spent $%.2f.", written, args.out, spend.total)
    return 0


if __name__ == "__main__":
    sys.exit(main())
