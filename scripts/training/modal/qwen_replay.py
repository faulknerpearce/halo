"""Replay rows for a Qwen3.5-9B MedCalc fine-tune, built on Modal. ``prompts`` draws the general, maths and tool-call
prompts on a CPU container in the Halo image with ``build_replay_prompts.py`` and commits them to the halo-runs volume.
GPQA is gated on the Hub, so the benchmark check reads ``HF_TOKEN`` from the Modal secret ``huggingface-secret``. Files
are committed under qwen-replay/<run>/ and fetched with ``modal volume get halo-runs qwen-replay/<run>/prompts <path>``.

    modal run scripts/training/modal/qwen_replay.py --run <name> --step prompts
"""

import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
CHECKOUT = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/checkout")
VOLUME_ROOT = "/mnt/halo"
RUN_ROOT = "qwen-replay"
HF_SECRET = "huggingface-secret"
PROMPTS_TIMEOUT_MINUTES = 20
ROWS_TIMEOUT_MINUTES = 15
# The container is stopped at 12 minutes: $1.45 at $7.25 per B200-hour. The sampler starts no batch after 6 minutes, so
# the model load (about 3 minutes) and the last batch fit inside the limit.
SAMPLE_TIMEOUT_MINUTES = 12
DEADLINE_MINUTES = 6

app = modal.App("halo-qwen-replay")
checkout_ignore = [".git", ".env", "**/.env", ".ruff_cache", "**/__pycache__", "**/.venv", "**/*.pyc"]
environment = {"PYTHONPATH": "/checkout", "HF_HOME": f"{VOLUME_ROOT}/hf", "HALO_IN_CONTAINER": "1"}
halo_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(environment)
    .add_local_dir(CHECKOUT, "/checkout", ignore=checkout_ignore)
)
vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .dockerfile_commands(['RUN ln -sf "$(command -v python3)" /usr/local/bin/python && python --version'])
    .env(environment)
    .add_local_dir(CHECKOUT, "/checkout", ignore=checkout_ignore)
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)
secrets = [modal.Secret.from_name(HF_SECRET)]


def _run(command: list[str], log: Path) -> None:
    """Runs ``command`` in the checkout, its output teed to ``log``, committing the volume every 30 s."""
    with log.open("a", encoding="utf-8") as handle:
        process = subprocess.Popen(
            command, cwd="/checkout", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        last = time.monotonic()
        for line in process.stdout:
            sys.stdout.write(line)
            handle.write(line)
            if time.monotonic() - last > 30:
                handle.flush()
                volume.commit()
                last = time.monotonic()
        process.wait()
    volume.commit()
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)


@app.function(
    image=halo_image, cpu=4, memory=16384, volumes={VOLUME_ROOT: volume}, secrets=secrets,
    timeout=PROMPTS_TIMEOUT_MINUTES * 60,
)  # fmt: skip
def prompts(run: str) -> dict:
    """Draws the replay prompts; returns their manifest."""
    run_dir = Path(VOLUME_ROOT, RUN_ROOT, run)
    run_dir.mkdir(parents=True, exist_ok=True)
    command = [
        "python",
        "-m",
        "scripts.before_training.replay.build_replay_prompts",
        "--out_dir",
        f"{run_dir}/prompts",
    ]
    _run(command, run_dir / "prompts.log")
    return json.loads((run_dir / "prompts" / "manifest.json").read_text(encoding="utf-8"))


def _summarize(path: Path) -> dict:
    """Replies, finished replies and token totals of samples.jsonl, overall and per source."""
    records = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    summary: dict = {}
    for name in sorted({record["source"] for record in records}) + ["all"]:
        group = [record for record in records if name in ("all", record["source"])]
        summary[name] = {
            "replies": len(group),
            "finished": sum(record["finished"] for record in group),
            "tokens_total": sum(record["tokens"] for record in group),
            "tokens_median": statistics.median(record["tokens"] for record in group),
        }
    return summary


@app.function(image=vllm_image, gpu="B200", volumes={VOLUME_ROOT: volume}, timeout=SAMPLE_TIMEOUT_MINUTES * 60)
def sample(run: str) -> dict:
    """Answers every drawn prompt once; returns the counts of the file it wrote."""
    volume.reload()
    run_dir = Path(VOLUME_ROOT, RUN_ROOT, run)
    command = [
        "python", "-m", "scripts.before_training.replay.sample_replay_vllm",
        "--prompts", str(run_dir / "prompts" / "prompts.jsonl"), "--out", str(run_dir / "samples.jsonl"),
        "--deadline_minutes", str(DEADLINE_MINUTES),
    ]  # fmt: skip
    _run(command, run_dir / "sample.log")
    return _summarize(run_dir / "samples.jsonl")


@app.function(image=halo_image, cpu=4, memory=16384, volumes={VOLUME_ROOT: volume}, timeout=ROWS_TIMEOUT_MINUTES * 60)
def rows(run: str) -> dict:
    """Builds the replay rows from the prompts and replies; returns their manifest."""
    volume.reload()
    run_dir = Path(VOLUME_ROOT, RUN_ROOT, run)
    command = [
        "python", "-m", "scripts.before_training.replay.build_replay_rows",
        "--prompts", str(run_dir / "prompts" / "prompts.jsonl"), "--samples", str(run_dir / "samples.jsonl"),
        "--out_dir", str(run_dir / "rows"),
    ]  # fmt: skip
    _run(command, run_dir / "rows.log")
    return json.loads((run_dir / "rows" / "manifest.json").read_text(encoding="utf-8"))


@app.local_entrypoint()
def main(run: str, step: str) -> None:
    if step == "prompts":
        print("RESULT " + json.dumps(prompts.remote(run), indent=1))
    elif step == "sample":
        print("RESULT " + json.dumps(sample.remote(run), indent=1))
    elif step == "rows":
        print("RESULT " + json.dumps(rows.remote(run), indent=1))
    else:
        raise SystemExit(f"--step is prompts, sample or rows, not {step!r}")
