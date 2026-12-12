"""Qwen3.5-9B MedCalc fine-tune and eval on Modal with the checkout's code, thinking off. One B200 container, in the Halo
image, scores the base model's reply loss on the given sets when asked, then trains a non-thinking LoRA recipe on one
set, SFT on rows or offline GRPO on groups, saving an adapter each epoch. A second B200 container, in Halo's vLLM image,
then scores each saved adapter and, when asked, base Qwen3.5-9B on the 150 held-out items with the MedCalc eval,
thinking off, at the given caps and seeds. Everything is committed to the halo-runs volume under
qwen-medcalc/<run>/<set>; the eval reports come back to ``--out-dir``/<run>/<set>, the loss report to
``--out-dir``/<run>/loss.json.

    modal run scripts/training/modal/qwen_medcalc.py --rows <set's rows.jsonl> --set-name clean --base
    modal run scripts/training/modal/qwen_medcalc.py --method grpo --rows <groups.jsonl> --set-name groups
    modal run scripts/training/modal/qwen_medcalc.py --rows <rows.jsonl> --set-name explain --loss-rows r1=<rows.jsonl>
    modal run scripts/training/modal/qwen_medcalc.py --rows <rows.jsonl>,<replay rows.jsonl> --set-name explain-replay
    modal run scripts/training/modal/qwen_medcalc.py --run <run> --set-name explain-replay --epochs 2
"""

import io
import json
import subprocess
import sys
import tarfile
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
CHECKOUT = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/checkout")
# The checkout's own code, imported on the local side and in each container alike.
if str(CHECKOUT) not in sys.path:
    sys.path.insert(0, str(CHECKOUT))
from scripts.before_training.replay.join_rows import TOOLS_COLUMN, holds_tools, join_rows, write_parquet  # noqa: E402

VOLUME_ROOT = "/mnt/halo"
MODEL = "Qwen/Qwen3.5-9B"


@dataclass(frozen=True)
class Method:
    script: str
    recipe: str
    # The epochs the recipe saves, and the training container's timeout: one load plus those epochs.
    epochs: int
    train_minutes: int


METHODS = {
    "sft": Method("scripts/training/sft.py", "examples/sft/qwen3_5/qwen3.5-9b-medcalc-nothink-lora.yaml", 2, 15),
    "grpo": Method(
        "scripts/training/grpo/offline.py",
        "examples/grpo/offline/qwen3_5/offline-grpo-qwen3.5-9b-medcalc-nothink-lora.yaml",
        1,
        26,
    ),
}
EVAL_MODULE = "scripts.environments.inference.medcalc_eval"
MAX_TOKENS = 4096
CAPS = (2048, 3072, 4096)
SEEDS = (1, 2, 3)
# The training container's extra time when it scores the base model's reply loss first: one load and a forward per row.
LOSS_CHECK_MINUTES = 5
# The eval container's timeout: one load and 3 seeds of 150 replies per model scored (7 minutes measured for an adapter
# at the 4,096 cap), plus its own start.
EVAL_MINUTES_PER_MODEL = 9
EVAL_MINUTES_START = 3
IGNORE = [".git", ".env", "**/.env", ".ruff_cache", "**/__pycache__", "**/.venv", "**/*.pyc"]
ENV = {
    "PYTHONPATH": "/checkout",
    "HF_HOME": f"{VOLUME_ROOT}/hf",
    "HF_DATASETS_CACHE": f"{VOLUME_ROOT}/hf/datasets",
    "TMPDIR": f"{VOLUME_ROOT}/tmp",
    "HALO_DATA_ROOT": VOLUME_ROOT,
    "HALO_IN_CONTAINER": "1",
}

app = modal.App("halo-qwen-medcalc")
train_image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .run_commands("pip install --upgrade 'typing_extensions>=4.14' 'aiohttp>=3.12'")
    .env({**ENV, "CUDA_DEVICE_MAX_CONNECTIONS": "1", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})
    .add_local_dir(CHECKOUT, "/checkout", ignore=IGNORE)
)
# Modal reads the image's Python through `python`; the vLLM image installs only `python3`.
eval_image = (
    modal.Image.from_registry(VLLM_IMAGE)
    .entrypoint([])
    .dockerfile_commands(['RUN ln -sf "$(command -v python3)" /usr/local/bin/python'])
    .env(ENV)
    .add_local_dir(CHECKOUT, "/checkout", ignore=IGNORE)
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def _run(command: list[str], log: Path) -> None:
    """Runs ``command`` in the checkout, its output teed to ``log``, committing the volume every 30 s."""
    log.parent.mkdir(parents=True, exist_ok=True)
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


def _set_dir(run: str, set_name: str) -> Path:
    for subdir in ("hf/datasets", "tmp"):
        Path(VOLUME_ROOT, subdir).mkdir(parents=True, exist_ok=True)
    return Path(VOLUME_ROOT, "qwen-medcalc", run, set_name)


def _saved_adapters(train_dir: Path) -> list[Path]:
    """The adapter folders a training run has finished saving, one per epoch, in step order."""
    return sorted(
        (
            path.parent
            for path in train_dir.glob("checkpoint-*/adapter_config.json")
            if (path.parent / "adapter_model.safetensors").exists()
        ),
        key=lambda folder: int(folder.name.split("-")[1]),
    )


@app.function(image=train_image, gpu="B200", volumes={VOLUME_ROOT: volume})
def train(
    rows: bytes, run: str, set_name: str, method: str, loss_sets: dict[str, bytes], seed: int | None, lora_targets: str
) -> bytes | None:
    """Trains ``method``'s recipe on ``rows``, under ``seed`` and ``lora_targets`` (a regex over module names) in place
    of the recipe's when given; each epoch's adapter
    lands on the volume as it is saved. With
    ``loss_sets`` (name to rows), the base model's loss on their replies and on ``rows``' is scored first and its report
    returned; a failed check is logged and training goes on, since the check informs the run and gates nothing."""
    import yaml  # noqa: PLC0415  # present only in the Halo image

    out_dir = _set_dir(run, set_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "rows.jsonl"
    rows_path.write_bytes(rows)
    loss_report = None
    if loss_sets:
        specs = []
        for name, content in loss_sets.items():
            path = out_dir / "loss-sets" / f"{name}.jsonl"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            specs += ["--rows", f"{name}={path}"]
        command = [
            "python", "-m", "scripts.before_training.medcalc.score_reply_loss",
            "--model", MODEL,
            "--rows", f"{set_name}={rows_path}",
            *specs,
            "--out", str(out_dir / "loss.json"),
        ]  # fmt: skip
        try:
            _run(command, out_dir / "loss.log")
            loss_report = (out_dir / "loss.json").read_bytes()
        except subprocess.CalledProcessError as error:
            sys.stdout.write(f"QWEN loss check failed ({error}); training goes on\n")
    config = yaml.safe_load(Path("/checkout", METHODS[method].recipe).read_text())
    config["dataset"] = [str(rows_path)]
    if method == "sft":
        # SFT reads the rows as Parquet with one schema over every row, so a set that mixes plain rows and tool rows
        # loads; the offline GRPO groups keep their JSON lines.
        write_parquet(rows, out_dir / "rows.parquet")
        config["dataset"] = [str(out_dir / "rows.parquet")]
        if holds_tools(rows):
            config["tools_field"] = TOOLS_COLUMN
    config["output_dir"] = str(out_dir / "train")
    if seed is not None:
        config["seed"] = seed
    if lora_targets:
        config["lora_target_modules"] = lora_targets
    (out_dir / "recipe.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    _run(["python", METHODS[method].script, str(out_dir / "recipe.yaml")], out_dir / "train.log")
    return loss_report


@app.function(image=eval_image, gpu="B200", volumes={VOLUME_ROOT: volume})
def evaluate(run: str, set_name: str, epochs: list[int] | None, base: bool) -> bytes:
    """Scores the saved adapters of ``epochs`` (every saved epoch when None), then the base model when ``base``, in
    turn, committing each report as it ends, and returns the reports. The adapters go first, so an adapter the engine
    refuses stops the container before the base pass is paid for."""
    volume.reload()
    adapters = _saved_adapters(_set_dir(run, set_name) / "train")
    chosen = range(1, len(adapters) + 1) if epochs is None else [epoch for epoch in epochs if epoch <= len(adapters)]
    models = {f"epoch{epoch}": str(adapters[epoch - 1]) for epoch in chosen}
    if base:
        models["base"] = MODEL
    if not models:
        raise FileNotFoundError(f"no saved adapter of epochs {epochs} under qwen-medcalc/{run}/{set_name}/train")
    sys.stdout.write(f"QWEN scoring {list(models)}\n")
    out_dir = _set_dir(run, set_name) / "eval"
    reports = []
    for name, model in models.items():
        command = [
            "python", "-m", EVAL_MODULE,
            "--model", model,
            "--out_dir", str(out_dir / name),
            "--thinking", "off",
            "--max_tokens", str(MAX_TOKENS),
            "--caps", *map(str, CAPS),
            "--seeds", *map(str, SEEDS),
        ]  # fmt: skip
        _run(command, out_dir / f"{name}.log")
        reports.append(out_dir / name / "report.json")
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as archive:
        for report in reports:
            archive.add(report, arcname=f"{run}/{set_name}/{report.parent.name}.json")
    return buffer.getvalue()


def _train(
    rows: str,
    run: str,
    set_name: str,
    method: str,
    loss_rows: str,
    seed: str,
    train_minutes: int,
    out_dir: str,
    lora_targets: str,
) -> None:
    """Trains the new run ``run`` on ``rows``; a run stopped by its timeout keeps the epochs it saved for the eval."""
    loss_sets = {
        name: Path(path).expanduser().read_bytes()
        for name, path in (spec.split("=", 1) for spec in loss_rows.split(",") if spec)
    }
    try:
        minutes = (train_minutes or METHODS[method].train_minutes) + (LOSS_CHECK_MINUTES if loss_sets else 0)
        loss_report = train.with_options(timeout=minutes * 60).remote(
            join_rows([Path(path).expanduser().read_bytes() for path in rows.split(",")]),
            run,
            set_name,
            method,
            loss_sets,
            int(seed) if seed else None,
            lora_targets,
        )
        if loss_report is not None:
            Path(out_dir, run).mkdir(parents=True, exist_ok=True)
            Path(out_dir, run, "loss.json").write_bytes(loss_report)
            for name, scores in json.loads(loss_report)["sets"].items():
                sys.stdout.write(f"QWEN loss {name}: {scores['overall']['mean_loss']:.4f}\n")
    except Exception as error:  # noqa: BLE001  # a stopped run still scores the epochs it saved
        sys.stdout.write(f"QWEN training stopped: {error!r}; scoring the epochs it saved\n")


@app.local_entrypoint()
def main(
    set_name: str,
    rows: str = "",
    run: str = "",
    out_dir: str = "runs",
    base: bool = False,
    epochs: str = "all",
    method: str = "sft",
    loss_rows: str = "",
    seed: str = "",
    train_minutes: int = 0,
    lora_targets: str = "",
) -> None:
    """``rows`` is a comma list of rows files, joined in order into the one set a new run trains; ``run`` instead names
    a finished run on the volume whose saved adapters are scored with no training. ``epochs`` is ``all`` or a comma
    list of epoch numbers (1-based) whose adapters the eval scores. ``loss_rows`` is a comma list of name=path row sets
    whose replies the base model's loss is scored on, with the trained set's, before training. ``seed`` replaces the
    recipe's training seed, and ``train_minutes``, when set, the method's training timeout, for a set larger than the
    method's default fits. ``lora_targets`` replaces the recipe's LoRA target regex. A training run stopped by its timeout still has its finished epochs scored."""
    if method not in METHODS:
        raise ValueError(f"--method {method!r} is not one of {sorted(METHODS)}")
    if bool(rows) == bool(run):
        raise ValueError("give --rows to train a new run or --run to score a finished one, not both")
    if run:
        sys.stdout.write(f"QWEN scoring run {run} under qwen-medcalc/{run}/{set_name}, no training\n")
    else:
        run = f"qwen-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
        sys.stdout.write(f"QWEN run {run}; it lands on halo-runs under qwen-medcalc/{run}/{set_name}\n")
        _train(rows, run, set_name, method, loss_rows, seed, train_minutes, out_dir, lora_targets)
    chosen = None if epochs == "all" else [int(epoch) for epoch in epochs.split(",")]
    models = (METHODS[method].epochs if chosen is None else len(chosen)) + base
    scorer = evaluate.with_options(timeout=(EVAL_MINUTES_START + EVAL_MINUTES_PER_MODEL * models) * 60)
    with tarfile.open(fileobj=io.BytesIO(scorer.remote(run, set_name, chosen, base)), mode="r:gz") as archive:
        archive.extractall(out_dir, filter="data")
    for report_path in sorted(Path(out_dir, run, set_name).glob("*.json")):
        report = json.loads(report_path.read_text(encoding="utf-8"))
        by_cap = ", ".join(f"{cap}: {row['accuracy']:.3f}" for cap, row in report["headline"]["by_cap"].items())
        sys.stdout.write(f"QWEN {set_name} {report_path.stem}: {by_cap}\n")
