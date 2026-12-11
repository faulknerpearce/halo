"""Writes scaled copies of a LoRA adapter saved on the halo-runs volume, one per factor, with
``scripts/after_training/scale_lora_adapter.py`` on a CPU container in Halo's image. Each copy goes to
qwen-adapter-scale/<name>/scale-<factor> on the volume with its ``scale.json``, and the records print locally. The
copies are then scored with ``qwen_medcalc_eval.py`` as ``volume:`` models.

    modal run scripts/training/modal/qwen_adapter_scale.py --name submitted \\
        --adapter qwen-medcalc/qwen-20261211T055251Z/explain-replay/train/checkpoint-304 --scales 0.5,0.75
"""

import json
import subprocess
from pathlib import Path

import modal

TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
CHECKOUT = Path(__file__).resolve().parents[3] if modal.is_local() else Path("/checkout")
VOLUME_ROOT = "/mnt/halo"
RUN_ROOT = "qwen-adapter-scale"
TOOL = "scripts/after_training/scale_lora_adapter.py"

app = modal.App("halo-qwen-adapter-scale")
image = (
    modal.Image.from_registry(TRAIN_IMAGE)
    .entrypoint([])
    .env({"PYTHONPATH": "/checkout"})
    .add_local_dir(
        CHECKOUT,
        "/checkout",
        ignore=[".git", ".env", "**/.env", ".ruff_cache", "**/__pycache__", "**/.venv", "**/*.pyc"],
    )
)
volume = modal.Volume.from_name("halo-runs", create_if_missing=True, version=2)


def output_dir(name: str, scale: float) -> Path:
    """The volume folder of ``name``'s copy at ``scale``: scale-0.50 for 0.5."""
    return Path(VOLUME_ROOT, RUN_ROOT, name, f"scale-{scale:.2f}")


@app.function(image=image, volumes={VOLUME_ROOT: volume}, timeout=15 * 60)
def scale(adapter: str, name: str, scales: list[float]) -> list[dict]:
    volume.reload()
    records = []
    for factor in scales:
        out = output_dir(name, factor)
        command = ["python", TOOL, "--input_dir", str(Path(VOLUME_ROOT, adapter)), "--output_dir", str(out)]
        subprocess.run([*command, "--scale", str(factor)], cwd="/checkout", check=True)
        records.append(json.loads((out / "scale.json").read_text(encoding="utf-8")))
        volume.commit()
    return records


@app.local_entrypoint()
def main(adapter: str, name: str, scales: str = "0.5,0.75") -> None:
    """``adapter`` is the adapter folder under the volume; ``scales`` a comma list of factors."""
    for record in scale.remote(adapter, name, [float(value) for value in scales.split(",")]):
        print(json.dumps(record, indent=2))
