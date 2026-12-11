#!/usr/bin/env python
"""scripts/after_training/scale_lora_adapter.py: the scaled adapter adds ``scale`` times the original update B @ A,
keeps lora_A, the config and the tokenizer files, drops the training state, records both weight hashes, and refuses
adapters whose update lora_B does not scale (DoRA, modules_to_save, other tensors) and an existing output."""

import hashlib
import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from tests.common.repo import load_script_module

scaler = load_script_module("scripts/after_training/scale_lora_adapter.py")

KEY = "base_model.model.model.language_model.layers.0.self_attn.q_proj"
CONFIG = {"peft_type": "LORA", "r": 4, "lora_alpha": 8, "use_dora": False, "modules_to_save": None}


def _adapter(path, config=CONFIG, extra=None):
    torch.manual_seed(0)
    tensors = {
        f"{KEY}.lora_A.weight": torch.randn(4, 32, dtype=torch.bfloat16),
        f"{KEY}.lora_B.weight": torch.randn(32, 4, dtype=torch.bfloat16),
        **(extra or {}),
    }
    path.mkdir()
    save_file(tensors, path / "adapter_model.safetensors")
    (path / "adapter_config.json").write_text(json.dumps(config), encoding="utf-8")
    (path / "tokenizer.json").write_text("{}", encoding="utf-8")
    (path / "scheduler.pt").write_bytes(b"state")
    (path / "trainer_state.json").write_text("{}", encoding="utf-8")
    return tensors


@pytest.mark.parametrize("scale", [0.5, 0.75])
def test_the_update_is_scaled_and_lora_a_is_kept(tmp_path, scale):
    source = _adapter(tmp_path / "in")
    record = scaler.scale_adapter(tmp_path / "in", tmp_path / "out", scale)
    out = load_file(tmp_path / "out" / "adapter_model.safetensors")
    a, b = f"{KEY}.lora_A.weight", f"{KEY}.lora_B.weight"
    assert torch.equal(out[a], source[a])
    assert out[b].dtype == torch.bfloat16
    update = source[b].float() @ source[a].float()
    torch.testing.assert_close(out[b].float() @ out[a].float(), scale * update, atol=0.05, rtol=0.01)
    assert not torch.allclose(out[b].float() @ out[a].float(), update, atol=0.05, rtol=0.01)
    assert record["lora_b_tensors"] == 1 and record["scale"] == scale


def test_files_and_record(tmp_path):
    _adapter(tmp_path / "in")
    record = scaler.scale_adapter(tmp_path / "in", tmp_path / "out", 0.5)
    names = {path.name for path in (tmp_path / "out").iterdir()}
    assert names == {"adapter_model.safetensors", "adapter_config.json", "tokenizer.json", "scale.json"}
    assert json.loads((tmp_path / "out" / "scale.json").read_text(encoding="utf-8")) == record
    for field, path in (("source_sha256", tmp_path / "in"), ("sha256", tmp_path / "out")):
        assert record[field] == hashlib.sha256((path / "adapter_model.safetensors").read_bytes()).hexdigest()
    assert record["source_sha256"] != record["sha256"]


@pytest.mark.parametrize(
    ("config", "extra", "match"),
    [
        ({**CONFIG, "use_dora": True}, None, "DoRA"),
        ({**CONFIG, "modules_to_save": ["lm_head"]}, None, "modules_to_save"),
        ({**CONFIG, "peft_type": "IA3"}, None, "only a LoRA"),
        (CONFIG, {"base_model.model.lm_head.weight": torch.zeros(2, 2)}, "neither a lora_A nor a lora_B"),
    ],
)
def test_refuses_an_update_lora_b_does_not_scale(tmp_path, config, extra, match):
    _adapter(tmp_path / "in", config, extra)
    with pytest.raises(ValueError, match=match):
        scaler.scale_adapter(tmp_path / "in", tmp_path / "out", 0.5)
    assert not (tmp_path / "out").exists()


def test_refuses_an_existing_output_and_a_scale_at_or_below_zero(tmp_path):
    _adapter(tmp_path / "in")
    (tmp_path / "out").mkdir()
    with pytest.raises(FileExistsError):
        scaler.scale_adapter(tmp_path / "in", tmp_path / "out", 0.5)
    with pytest.raises(ValueError, match="positive"):
        scaler.scale_adapter(tmp_path / "in", tmp_path / "new", 0.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
