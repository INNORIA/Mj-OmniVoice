"""Unit tests for the Mojo serving wrapper (no model download required)."""

from pathlib import Path

import pytest
import torch

from omnivoice.serving import (
    ServingConfig,
    build_generation_config,
    prompt_cache_path,
    resolve_device,
    resolve_dtype,
)
from omnivoice.serving.engine import (
    ServingConfigError,
    normalize_generation_options,
    resolve_asr_device,
)


def test_config_defaults_and_validation():
    cfg = ServingConfig()
    assert cfg.model == "k2-fsa/OmniVoice"
    assert cfg.enable_asr is True
    with pytest.raises(ServingConfigError):
        ServingConfig(model=" ")
    with pytest.raises(ServingConfigError):
        ServingConfig(dtype="int8")
    with pytest.raises(ServingConfigError):
        ServingConfig(torch_threads=-1)


def test_resolve_device_explicit():
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("cuda:1") == "cuda:1"
    assert resolve_device() in {"cuda", "xpu", "mps", "cpu"}


def test_resolve_dtype():
    assert resolve_dtype("cpu", "auto") == torch.float32
    assert resolve_dtype("cuda:0", "auto") == torch.float16
    assert resolve_dtype("mps", "auto") == torch.float16
    assert resolve_dtype("cpu", "float32") == torch.float32
    assert resolve_dtype("cuda", "bfloat16") == torch.bfloat16
    with pytest.raises(ServingConfigError):
        resolve_dtype("cpu", "float64")


def test_resolve_asr_device_defaults_to_cpu_on_mps():
    assert resolve_asr_device("mps", None) == "cpu"
    assert resolve_asr_device("cuda:0", None) == "cuda:0"
    assert resolve_asr_device("mps", "cpu") == "cpu"


def test_prompt_cache_path_is_safe(tmp_path: Path):
    path = prompt_cache_path(str(tmp_path), "abc123-def")
    assert path == tmp_path / "abc123-def.pt"
    # Path traversal attempts are stripped to a safe file name, never escaping.
    escaped = prompt_cache_path(str(tmp_path), "../../etc/passwd")
    assert escaped.parent == tmp_path
    assert escaped.name.startswith("k_") and escaped.name.endswith(".pt")
    assert prompt_cache_path(str(tmp_path), "../") == prompt_cache_path(str(tmp_path), "../")
    with pytest.raises(ServingConfigError):
        prompt_cache_path(str(tmp_path), "")


def test_generation_options_whitelist():
    cleaned = normalize_generation_options(
        {"num_step": 16, "denoise": False, "guidance_scale": None}
    )
    assert cleaned == {"num_step": 16, "denoise": False}
    with pytest.raises(ServingConfigError):
        normalize_generation_options({"unknown": 1})
    with pytest.raises(ServingConfigError):
        build_generation_config({"num_step": 16, "bogus": 1})
    cfg = build_generation_config({"num_step": 16, "denoise": False})
    assert cfg.num_step == 16
    assert cfg.denoise is False
    assert cfg.guidance_scale == 2.0
