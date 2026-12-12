"""The base-mix and teacher rows on Modal, built in a CPU container of the Halo image. ``main`` builds the base
Qwen3.5-9B's own thinking-off replies to the MedCalc training notes, for the calculators a JSON list names, with
``build_base_mix_rows.py``; ``teacher`` replaces the explanation rows with a teacher's replies with
``build_teacher_rows.py``. With ``--hint-samples`` the notes that keep a dataset explanation take rows from replies
written with the gold answer in the prompt, and with ``--restore`` the notes of the calculators a JSON list names go back
to their dataset explanation and with ``--restored-hint-samples`` take hint rows again. The inputs are on the halo-runs volume (the explanation rows of a training run, the public
training file, the samples of a ``qwen_self_distill_sample.py`` run) or are uploaded from local files (the teacher's
samples and the lists). The rows and their manifest are committed under qwen-base-mix/<run>/ and fetched with
``modal volume get halo-runs qwen-base-mix/<run>/rows.jsonl <path>``. No secret and no token.

    modal run scripts/training/modal/qwen_base_mix_rows.py::main --run <name> --calculators <calculators.json>
    modal run scripts/training/modal/qwen_base_mix_rows.py::teacher --run <name> --samples <samples.jsonl> --skip <skip.json> [--hint-samples <hint.jsonl>] [--restore <calculators.json> [--restored-hint-samples <hint.jsonl> --restored-hint-rules <rules.json>]]
"""

import json
import subprocess
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
CHECKOUT = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/checkout")
VOLUME_ROOT = "/mnt/halo"
RUN_ROOT = "qwen-base-mix"
RECIPE = "examples/sft/qwen3_5/qwen3.5-9b-medcalc-nothink-lora.yaml"
TIMEOUT_MINUTES = 10

app = modal.App("halo-qwen-base-mix-rows")
image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env({"PYTHONPATH": "/checkout", "HF_HOME": f"{VOLUME_ROOT}/hf", "HALO_IN_CONTAINER": "1"})
    .add_local_dir(
        CHECKOUT,
        "/checkout",
        ignore=[".git", ".env", "**/.env", ".ruff_cache", "**/__pycache__", "**/.venv", "**/*.pyc"],
    )
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


@app.function(image=image, volumes={VOLUME_ROOT: volume}, timeout=TIMEOUT_MINUTES * 60)
def build(run: str, calculators: str, rows: str, samples: str, train: str) -> dict:
    """Builds the rows from the volume paths ``rows``, ``samples`` and ``train``; returns the build's manifest."""
    volume.reload()
    out_dir = Path(VOLUME_ROOT, RUN_ROOT, run)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "calculators.json").write_text(calculators, encoding="utf-8")
    command = [
        "python", "-m", "scripts.before_training.medcalc.build_base_mix_rows",
        "--rows", f"{VOLUME_ROOT}/{rows}", "--samples", f"{VOLUME_ROOT}/{samples}", "--train", f"{VOLUME_ROOT}/{train}",
        "--calculators", str(out_dir / "calculators.json"), "--recipe", RECIPE, "--out", str(out_dir),
    ]  # fmt: skip
    subprocess.run(command, cwd="/checkout", check=True)
    volume.commit()
    return json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))


@app.function(image=image, volumes={VOLUME_ROOT: volume}, timeout=TIMEOUT_MINUTES * 60)
def build_teacher(
    run: str,
    samples: str,
    skip: str,
    hint_samples: str,
    restore: str,
    restored_hint_samples: str,
    restored_hint_rules: str,
    rows: str,
    train: str,
    per_note: int,
) -> dict:
    """Builds the teacher rows from the uploaded ``samples`` and ``skip`` list, the hint replies and the restore list when
    given, the hint replies to the restored calculators (held to the per-calculator ``restored_hint_rules``) and the volume paths
    ``rows`` and ``train``."""
    volume.reload()
    out_dir = Path(VOLUME_ROOT, RUN_ROOT, run)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "teacher-samples.jsonl").write_text(samples, encoding="utf-8")
    (out_dir / "skip.json").write_text(skip, encoding="utf-8")
    extra_arguments: list[str] = []
    if hint_samples:
        (out_dir / "hint-samples.jsonl").write_text(hint_samples, encoding="utf-8")
        extra_arguments = ["--hint_samples", str(out_dir / "hint-samples.jsonl")]
    if restore:
        (out_dir / "restore.json").write_text(restore, encoding="utf-8")
        extra_arguments += ["--restore", str(out_dir / "restore.json")]
        if restored_hint_samples:
            (out_dir / "restored-hint-samples.jsonl").write_text(restored_hint_samples, encoding="utf-8")
            (out_dir / "restored-hint-rules.json").write_text(restored_hint_rules, encoding="utf-8")
            extra_arguments += [
                "--restored_hint_samples", str(out_dir / "restored-hint-samples.jsonl"),
                "--restored_hint_rules", str(out_dir / "restored-hint-rules.json"),
            ]  # fmt: skip
    command = [
        "python", "-m", "scripts.before_training.medcalc.build_teacher_rows",
        "--rows", f"{VOLUME_ROOT}/{rows}", "--train", f"{VOLUME_ROOT}/{train}",
        "--samples", str(out_dir / "teacher-samples.jsonl"), "--skip", str(out_dir / "skip.json"),
        "--recipe", RECIPE, "--per_note", str(per_note), *extra_arguments, "--out", str(out_dir),
    ]  # fmt: skip
    subprocess.run(command, cwd="/checkout", check=True)
    volume.commit()
    return json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))


@app.local_entrypoint()
def teacher(
    run: str,
    samples: str,
    skip: str,
    hint_samples: str = "",
    restore: str = "",
    restored_hint_samples: str = "",
    restored_hint_rules: str = "",
    rows: str = "qwen-medcalc/qwen-20261211T055251Z/explain-replay/rows.jsonl",
    train: str = "qwen-self-distill/r1/public/train_data.csv",
    per_note: int = 2,
) -> None:
    uploaded = (
        Path(samples).expanduser().read_text(encoding="utf-8"),
        Path(skip).expanduser().read_text(encoding="utf-8"),
        Path(hint_samples).expanduser().read_text(encoding="utf-8") if hint_samples else "",
        Path(restore).expanduser().read_text(encoding="utf-8") if restore else "",
        Path(restored_hint_samples).expanduser().read_text(encoding="utf-8") if restored_hint_samples else "",
        Path(restored_hint_rules).expanduser().read_text(encoding="utf-8") if restored_hint_rules else "",
    )
    print("RESULT " + json.dumps(build_teacher.remote(run, *uploaded, rows, train, per_note), indent=1))


@app.local_entrypoint()
def main(
    run: str,
    calculators: str,
    rows: str = "qwen-medcalc/qwen-20261211T055251Z/explain-replay/rows.jsonl",
    samples: str = "qwen-self-distill/r1/samples.jsonl",
    train: str = "qwen-self-distill/r1/public/train_data.csv",
) -> None:
    print(
        "RESULT "
        + json.dumps(build.remote(run, Path(calculators).read_text(encoding="utf-8"), rows, samples, train), indent=1)
    )
