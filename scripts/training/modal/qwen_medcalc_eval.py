"""Scores named Qwen3.5-9B models, base or a LoRA adapter saved on the halo-runs volume, on the MedCalc held-out items on
Modal, thinking off, with the checkout's code. One B200 container in Halo's vLLM image loads each model in turn and runs
``scripts.environments.inference.medcalc_eval``; each model's folder (``report.json``, ``items.jsonl``, ``replies``) is
committed to the volume under qwen-medcalc-eval/<name>/<model> as it ends and comes back to ``--out-dir``. The container
is stopped at ``--minutes`` whatever it has done, so the minutes are the cap on the bill. ``--dry-run`` runs the same
command on a CPU container with a fixed reply and checks that every adapter path exists and names a base model and rank.

    modal run scripts/training/modal/qwen_medcalc_eval.py --name fresh --out-dir runs/fresh --fresh --item-seed 20261212 \\
        --models "replay=volume:qwen-medcalc/qwen-20261211T055251Z/explain-replay/train/checkpoint-304 base=Qwen/Qwen3.5-9B" --minutes 20
    modal run scripts/training/modal/qwen_medcalc_eval.py --name fresh-seeds --fresh --item-seed 20261212 --seeds 4,5,6 \\
        --models "replay=volume:<adapter folder> base=Qwen/Qwen3.5-9B" --minutes 25
    modal run scripts/training/modal/qwen_medcalc_eval.py --dry-run --fresh --models "replay=volume:<adapter folder>"

A model is ``<label>=<Hub id>`` or ``<label>=volume:<path under halo-runs>``.
"""

import io
import subprocess
import sys
import tarfile
import time
from datetime import UTC, datetime
from pathlib import Path

import modal

VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
CHECKOUT = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/checkout")
VOLUME_ROOT = "/mnt/halo"
RUN_ROOT = "qwen-medcalc-eval"
EVAL_MODULE = "scripts.environments.inference.medcalc_eval"
VOLUME_PREFIX = "volume:"
MAX_TOKENS = 4096
CAPS = (2048, 3072, 4096)
SEEDS = (1, 2, 3)
# At $7.25 per B200-hour, 20 minutes bound the bill at $2.42.
DEFAULT_MINUTES = 20
DRY_RUN_MINUTES = 15

app = modal.App("halo-qwen-medcalc-eval")
# Modal reads the image's Python through `python`; the vLLM image installs only `python3`.
image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .dockerfile_commands(['RUN ln -sf "$(command -v python3)" /usr/local/bin/python'])
    .env(
        {
            "PYTHONPATH": "/checkout",
            "HF_HOME": f"{VOLUME_ROOT}/hf",
            "HF_DATASETS_CACHE": f"{VOLUME_ROOT}/hf/datasets",
            "TMPDIR": f"{VOLUME_ROOT}/tmp",
            "HALO_DATA_ROOT": VOLUME_ROOT,
            "HALO_IN_CONTAINER": "1",
        }
    )
    .add_local_dir(
        CHECKOUT,
        "/checkout",
        ignore=[".git", ".env", "**/.env", ".ruff_cache", "**/__pycache__", "**/.venv", "**/*.pyc"],
    )
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def parse_models(spec: str) -> dict[str, str]:
    """``label -> model`` from ``label=model`` words; a ``volume:`` path becomes the folder on the mounted volume."""
    models = {}
    for word in spec.split():
        label, _, model = word.partition("=")
        if not label or not model or label in models:
            raise ValueError(f"{word!r} is not a new label=model pair")
        models[label] = (
            str(Path(VOLUME_ROOT, model.removeprefix(VOLUME_PREFIX))) if model.startswith(VOLUME_PREFIX) else model
        )
    return models


def _run(command: list[str], log: Path, minutes: float) -> None:
    """Runs ``command`` in the checkout, its output teed to ``log``, committing the volume every 30 s, and kills it
    after ``minutes``."""
    log.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + minutes * 60
    with log.open("a", encoding="utf-8") as handle:
        process = subprocess.Popen(
            command, cwd="/checkout", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        last = time.monotonic()
        for line in process.stdout:
            sys.stdout.write(line)
            handle.write(line)
            now = time.monotonic()
            if now - last > 30:
                handle.flush()
                volume.commit()
                last = now
            if now > deadline:
                process.kill()
                handle.write(f"STOPPED: the {minutes:g}-minute cap passed\n")
                break
        process.wait()
    volume.commit()
    if process.returncode:
        raise subprocess.CalledProcessError(process.returncode, command)


def _score(models: dict[str, str], out_dir: Path, args: list[str], minutes: float) -> bytes:
    """Runs the eval for each model in turn, each within what is left of ``minutes``, and returns the folders."""
    deadline = time.monotonic() + minutes * 60
    for label, model in models.items():
        command = ["python", "-m", EVAL_MODULE, "--model", model, "--out_dir", str(out_dir / label), *args]
        _run(command, out_dir / f"{label}.log", (deadline - time.monotonic()) / 60)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        archive.add(out_dir, arcname=".")
    return buffer.getvalue()


@app.function(image=image, gpu="B200", volumes={VOLUME_ROOT: volume})
def evaluate(models: dict[str, str], name: str, args: list[str], minutes: float) -> bytes:
    volume.reload()
    return _score(models, Path(VOLUME_ROOT, RUN_ROOT, name), args, minutes)


@app.function(image=image, volumes={VOLUME_ROOT: volume}, timeout=DRY_RUN_MINUTES * 60)
def dry_run_check(models: dict[str, str], args: list[str]) -> bytes:
    """The eval with a fixed reply on a CPU container, after a look at each local adapter's config."""
    from scripts.environments.inference.medcalc_eval import resolve_model  # noqa: PLC0415

    volume.reload()
    for label, model in models.items():
        if model.startswith(VOLUME_ROOT):
            base, adapter, rank = resolve_model(model)
            sys.stdout.write(f"DRY {label}: base {base}, adapter {adapter}, rank {rank}\n")
    return _score(models, Path("/tmp/qwen-medcalc-eval-dry"), [*args, "--dry_run"], DRY_RUN_MINUTES)


@app.local_entrypoint()
def main(
    models: str,
    name: str = "eval",
    out_dir: str = "runs/qwen-medcalc-eval",
    item_seed: int = 0,
    fresh: bool = False,
    seeds: str = "",
    minutes: float = DEFAULT_MINUTES,
    dry_run: bool = False,
) -> None:
    """``seeds`` is a comma list of sampling seeds, 1,2,3 when empty."""
    sampling_seeds = tuple(int(seed) for seed in seeds.split(",")) if seeds else SEEDS
    run = f"{name}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    args = [
        "--thinking",
        "off",
        "--max_tokens",
        str(MAX_TOKENS),
        "--caps",
        *map(str, CAPS),
        "--seeds",
        *map(str, sampling_seeds),
    ]
    if item_seed:
        args += ["--item_seed", str(item_seed)]
    if fresh:
        args += ["--fresh"]
    chosen = parse_models(models)
    sys.stdout.write(f"QWEN EVAL {run}; it lands on halo-runs under {RUN_ROOT}/{run}\n")
    result = (
        dry_run_check.remote(chosen, args)
        if dry_run
        else evaluate.with_options(timeout=int(minutes * 60)).remote(chosen, run, args, minutes)
    )
    with tarfile.open(fileobj=io.BytesIO(result), mode="r:gz") as archive:
        archive.extractall(Path(out_dir, run), filter="data")
    sys.stdout.write(f"QWEN EVAL done: {Path(out_dir, run)}\n")
