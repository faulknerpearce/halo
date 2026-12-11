"""Scale a saved LoRA adapter's weight update by a factor, without its base: every ``lora_B`` matrix is multiplied by
``--scale``, so the adapter adds ``scale`` times its update to the base weights. ``--scale 0.5`` is the halfway blend
of the base model and the adapter. The other files of ``--input_dir`` (config, tokenizer, chat template) are copied;
training state (optimizer, scheduler, trainer state, RNG) is not. ``scale.json`` records the factor and both weight
files' SHA-256."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from halo.log import configure_cli_logging

WEIGHTS = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
RECORD = "scale.json"
TRAINING_STATE = ("optimizer.pt", "scheduler.pt", "trainer_state.json", "training_args.bin", "rng_state")


def validate_scalable(config: dict) -> None:
    """Raises when scaling ``lora_B`` would not scale the adapter's whole update: a DoRA magnitude vector or a fully
    trained module saved beside the LoRA pairs is left as it is."""
    if config.get("peft_type") != "LORA":
        raise ValueError(f"peft_type is {config.get('peft_type')!r}; only a LoRA adapter can be scaled")
    if config.get("use_dora"):
        raise ValueError("a DoRA adapter's magnitude vector does not scale with lora_B; this tool refuses DoRA")
    if config.get("modules_to_save"):
        raise ValueError(f"modules_to_save {config['modules_to_save']} hold full weights that lora_B does not scale")


def scale_lora_b(tensors: dict[str, torch.Tensor], scale: float) -> tuple[dict[str, torch.Tensor], int]:
    """``tensors`` with every ``lora_B`` weight multiplied by ``scale`` in fp32 and cast back to its dtype, and the
    number of tensors scaled. Raises when there is no ``lora_B`` weight or an unscaled tensor is not a ``lora_A``."""
    scaled, count = {}, 0
    for key, tensor in tensors.items():
        if ".lora_B." in key:
            scaled[key] = (tensor.float() * scale).to(tensor.dtype)
            count += 1
        elif ".lora_A." in key:
            scaled[key] = tensor
        else:
            raise ValueError(f"{key} is neither a lora_A nor a lora_B weight, so scaling lora_B is not the blend")
    if not count:
        raise ValueError("the adapter holds no lora_B weight")
    return scaled, count


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def scale_adapter(input_dir: Path, output_dir: Path, scale: float) -> dict:
    """Writes the scaled adapter to ``output_dir``, which must not exist, and returns the record it saves."""
    if scale <= 0:
        raise ValueError(f"--scale must be positive, got {scale}")
    if output_dir.exists():
        raise FileExistsError(f"{output_dir} exists; choose a new --output_dir")
    validate_scalable(json.loads((input_dir / CONFIG).read_text(encoding="utf-8")))
    source = input_dir / WEIGHTS
    scaled, count = scale_lora_b(load_file(source), scale)
    output_dir.mkdir(parents=True)
    for path in sorted(input_dir.iterdir()):
        if path.is_file() and path.name != WEIGHTS and not path.name.startswith(TRAINING_STATE):
            shutil.copy2(path, output_dir / path.name)
    save_file(scaled, output_dir / WEIGHTS, metadata={"format": "pt"})
    record = {
        "scale": scale,
        "method": "every lora_B weight multiplied by scale in fp32, cast back to its dtype; lora_A and the config as saved",
        "lora_b_tensors": count,
        "source": str(input_dir),
        "source_sha256": _sha256(source),
        "sha256": _sha256(output_dir / WEIGHTS),
    }
    (output_dir / RECORD).write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--input_dir", type=Path, required=True, help="The saved adapter's directory")
    parser.add_argument("--output_dir", type=Path, required=True, help="A new directory for the scaled adapter")
    parser.add_argument("--scale", type=float, required=True, help="The factor on the adapter's update, above 0")
    return parser.parse_args(argv)


if __name__ == "__main__":
    configure_cli_logging()
    args = parse_args()
    print(json.dumps(scale_adapter(args.input_dir, args.output_dir, args.scale), indent=2))
