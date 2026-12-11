"""The Gate F general-skills check on Modal for Qwen3.5-9B models, thinking off, with the checkout's code: IFEval, GSM8K,
GPQA Diamond and BFCL on one B200 in Halo's vLLM image, one model after another, base or a LoRA adapter on the halo-runs
volume. Each model's folder (per-seed files, ``report.json`` and the run log) is committed to the volume under
general-skills-qwen/<name>/<model> as it goes and comes back to ``--out-dir``. The container is stopped at ``--minutes``
whatever it has done, so the minutes are the cap on the bill. ``--dry-run`` runs the same command on a CPU container with
a fixed reply and a few items, which also proves the GPQA token and terms.

    modal run scripts/training/modal/general_skills_eval.py --name gate-f --out-dir runs/gate-f --minutes 24 \\
        --models "replay=volume:qwen-medcalc/qwen-20261211T055251Z/explain-replay/train/checkpoint-304 base=Qwen/Qwen3.5-9B"
    modal run scripts/training/modal/general_skills_eval.py --dry-run --limit 5 --models "replay=volume:<adapter folder>"
    python scripts/environments/inference/general_skills_report.py --base runs/gate-f/<run>/base/report.json \\
        --tuned runs/gate-f/<run>/replay/report.json

A model is ``<label>=<Hub id>`` or ``<label>=volume:<path under halo-runs>``. GPQA Diamond is gated on the Hub: the run
reads ``HF_TOKEN`` from the Modal secret ``huggingface-secret`` and stops before loading a model if the account has not
accepted the dataset's terms.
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
RUN_ROOT = "general-skills-qwen"
SCRIPT = "scripts/environments/inference/general_skills_eval.py"
VOLUME_PREFIX = "volume:"
LM_EVAL_REQUIREMENT = "lm-eval[ifeval]==0.4.13"
# The installed versions lm-eval must leave alone, so the harness cannot replace the engine's own libraries.
PINNED_PACKAGES = "torch|torchvision|torchaudio|vllm|transformers|tokenizers|numpy|huggingface-hub|safetensors|triton"
HF_SECRET = "huggingface-secret"
VERSIONS_CHECK = (
    "import vllm, torch, transformers, lm_eval; "
    "print('DRY vllm', vllm.__version__, 'torch', torch.__version__, "
    "'transformers', transformers.__version__, 'lm_eval', lm_eval.__version__)"
)
# At $7.25 per B200-hour, 24 minutes bound the bill at $2.90.
DEFAULT_MINUTES = 24
DRY_RUN_MINUTES = 20

app = modal.App("halo-general-skills-qwen")
# Modal reads the image's Python through `python`; the vLLM image installs only `python3`.
image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .dockerfile_commands(['RUN ln -sf "$(command -v python3)" /usr/local/bin/python'])
    .run_commands(
        f"python3 -m pip freeze | grep -E '^({PINNED_PACKAGES})==' > /tmp/pinned.txt",
        f"python3 -m pip install -c /tmp/pinned.txt '{LM_EVAL_REQUIREMENT}'",
    )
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
secrets = [modal.Secret.from_name(HF_SECRET)]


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


def _check(models: dict[str, str], out_dir: Path, args: list[str], minutes: float) -> bytes:
    """Runs the check for each model in turn, each within what is left of ``minutes``, and returns the folders."""
    for subdir in ("hf/datasets", "tmp"):
        Path(VOLUME_ROOT, subdir).mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + minutes * 60
    for label, model in models.items():
        command = ["python", SCRIPT, "--model", model, "--out_dir", str(out_dir / label), *args]
        _run(command, out_dir / f"{label}.log", (deadline - time.monotonic()) / 60)
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        archive.add(out_dir, arcname=".")
    return buffer.getvalue()


@app.function(image=image, gpu="B200", volumes={VOLUME_ROOT: volume}, secrets=secrets)
def general_skills(models: dict[str, str], name: str, args: list[str], minutes: float) -> bytes:
    volume.reload()
    return _check(models, Path(VOLUME_ROOT, RUN_ROOT, name), args, minutes)


@app.function(image=image, volumes={VOLUME_ROOT: volume}, secrets=secrets, timeout=DRY_RUN_MINUTES * 60)
def dry_run_check(models: dict[str, str], args: list[str]) -> bytes:
    """The check with a fixed reply on a CPU container, after a look at each local adapter's config and at the engine's
    libraries the harness install must have left in place."""
    from scripts.environments.inference.medcalc_eval import resolve_model  # noqa: PLC0415

    volume.reload()
    for label, model in models.items():
        if model.startswith(VOLUME_ROOT):
            base, adapter, rank = resolve_model(model)
            sys.stdout.write(f"DRY {label}: base {base}, adapter {adapter}, rank {rank}\n")
    subprocess.run(["python", "-c", VERSIONS_CHECK], check=True)
    return _check(models, Path("/tmp/general-skills-qwen-dry"), [*args, "--dry_run"], DRY_RUN_MINUTES)


@app.local_entrypoint()
def main(
    models: str,
    name: str = "gate-f",
    out_dir: str = "runs/general-skills",
    benchmarks: str = "ifeval gsm8k gpqa_diamond bfcl",
    seeds: str = "1 2 3",
    limit: int = 0,
    minutes: float = DEFAULT_MINUTES,
    dry_run: bool = False,
) -> None:
    run = f"{name}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
    args = ["--benchmarks", *benchmarks.split(), "--seeds", *seeds.split()]
    if limit:
        args += ["--limit", str(limit)]
    chosen = parse_models(models)
    sys.stdout.write(f"GENERAL SKILLS run {run}; it lands on halo-runs under {RUN_ROOT}/{run}\n")
    if dry_run:
        result = dry_run_check.remote(chosen, args)
    else:
        result = general_skills.with_options(timeout=int(minutes * 60)).remote(chosen, run, args, minutes)
    with tarfile.open(fileobj=io.BytesIO(result), mode="r:gz") as archive:
        archive.extractall(Path(out_dir, run), filter="data")
    sys.stdout.write(f"GENERAL SKILLS done: {Path(out_dir, run)}\n")
