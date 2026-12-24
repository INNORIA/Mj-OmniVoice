"""Unit tests for the Mojo serving wrapper (no model download required)."""

import re
from pathlib import Path

import pytest
import torch

import numpy as np

from omnivoice.serving import (
    ServingConfig,
    ServingEngine,
    build_generation_config,
    fallback_normalize_text,
    normalize_text_with_fallback,
    prompt_cache_path,
    resolve_device,
    resolve_dtype,
    split_sentences,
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


def test_fallback_normalize_vietnamese_numbers_dates_time_units():
    text = (
        "Chào bạn, hiện là 9 giờ 30 sáng ngày 24 tháng 12, nhiệt độ 27 độ C. "
        "Tôi sẽ giúp bạn đặt lịch hẹn lúc 14 giờ 45 chiều nay."
    )
    out = fallback_normalize_text(text, "vi")
    assert "chín giờ ba mươi sáng ngày hai mươi tư tháng mười hai" in out
    assert "hai mươi bảy độ Xê" in out
    assert "mười bốn giờ bốn mươi lăm chiều nay" in out
    # Control tags are preserved verbatim.
    tagged = fallback_normalize_text("Giá 250.000đ [laughter] lúc 9:30", "vi")
    assert "[laughter]" in tagged
    assert "hai trăm năm mươi nghìn đồng" in tagged
    assert "chín giờ ba mươi" in tagged


def test_fallback_normalize_english_and_percent():
    out = fallback_normalize_text("Sales grew 27% to $1,234.50 on 12/24/2026.", "en")
    assert "twenty-seven percent" in out
    assert "one thousand two hundred thirty-four point five zero dollars" in out
    assert "December twenty-four, two thousand twenty-six" in out
    assert fallback_normalize_text("Hola 123", "es") == "Hola 123"
    assert normalize_text_with_fallback("27 độ C", "vi") == "hai mươi bảy độ Xê"


def test_fallback_normalize_vietnamese_news_numbers():
    text = (
        "Từ 15h hôm nay, giá xăng, dầu cùng tăng 140-590 đồng một lít, kg. "
        "Bình quân 7 ngày qua, giá xăng RON95 tăng 3,9%, lên gần 100 USD một thùng. "
        "Theo điều hành chiều 24/12, xăng E10 RON 95-III tăng 590 đồng, lên 18.630 đồng; "
        "E5 RON 92 thêm 560 đồng, ở mức 17.900 đồng. "
        "Xung đột Nga - Ukraine kéo dài."
    )
    out = fallback_normalize_text(text, "vi")
    assert "mười lăm giờ" in out
    assert "một trăm bốn mươi đến năm trăm chín mươi đồng" in out
    assert "ki lô gam" in out
    assert "R O N chín mươi lăm tăng ba phẩy chín phần trăm" in out
    assert "một trăm đô la Mỹ một thùng" in out
    assert "chiều ngày hai mươi tư tháng mười hai" in out
    assert "E mười R O N chín mươi lăm ba" in out
    assert "mười tám nghìn sáu trăm ba mươi đồng" in out
    assert "E năm R O N chín mươi hai" in out
    assert "mười bảy nghìn chín trăm đồng" in out
    assert "Nga, Ukraine" in out
    assert not re.search(r"\d", out)

    chunks = split_sentences(out, max_chars=120)
    assert len(chunks) >= 3
    assert "".join(out.split()) == "".join("".join(chunks).split())


def test_prepare_normalizes_by_default():
    text, mode, instruct, language, _ = ServingEngine._prepare(
        "Lúc 9:30 có 2 người.", "vi", None, "cached", None, {},
    )
    assert text == "Lúc chín giờ ba mươi có hai người."
    assert mode == "clone"
    assert instruct is None
    assert language == "vi"
    raw, _, _, _, _ = ServingEngine._prepare(
        "Lúc 9:30 có 2 người.", "vi", None, "cached", None, {"normalize_text": False},
    )
    assert raw == "Lúc 9:30 có 2 người."


def test_split_sentences_preserves_tags_and_abbreviations():
    text = (
        "Chào bạn [laughter]. Đây là Dr. Nguyễn, lúc 9:30. "
        "Một câu rất dài, có nhiều vế, và nên được tách ở dấu phẩy khi vượt giới hạn, "
        "để tiếng đầu ra được phát sớm hơn cho người dùng."
    )
    parts = split_sentences(text, max_chars=70, min_chars=10)
    assert parts
    assert "".join("" if p.startswith("[") else p for p in parts)
    assert "[laughter]" in parts[0]
    assert "Dr. Nguyễn" in " ".join(parts)
    assert "9:30" in " ".join(parts)
    assert all(p.strip() for p in parts)
    assert len(parts) >= 4


class _FakeModel:
    sampling_rate = 24000

    def __init__(self):
        self.calls = []
        self.prompts_created = 0

    def create_voice_clone_prompt(self, ref_audio, ref_text, preprocess_prompt=True):
        self.prompts_created += 1
        return {"ref": ref_audio, "text": ref_text}

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return [np.zeros(240, dtype=np.float32)]


def test_stream_reuses_single_prompt_and_yields_chunks(tmp_path: Path, monkeypatch):
    model = _FakeModel()
    engine = ServingEngine(
        model,
        ServingConfig(prompt_cache_dir=str(tmp_path), enable_asr=False),
        device="cpu",
        dtype=torch.float32,
        asr_device="cpu",
        asr_available=False,
        asr_error=None,
        load_seconds=0.0,
    )
    monkeypatch.setattr(engine, "_save_prompt", lambda prompt, path: path.write_text("prompt"))
    monkeypatch.setattr(engine, "_load_prompt", lambda path: {"loaded": str(path)})
    ref = tmp_path / "ref.wav"
    ref.write_bytes(b"fake")
    chunks = list(
        engine.synthesize_stream(
            "Chào bạn. Hẹn gặp lại ngày mai. Cảm ơn nhiều.",
            language="vi",
            prompt_cache_key="voice-test",
            ref_audio_path=str(ref),
            ref_text="Xin chào",
        )
    )
    assert len(chunks) >= 3
    assert model.prompts_created == 1
    assert all(c.waveform.size == 240 for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert all(c.mode == "clone" for c in chunks)
    assert chunks[0].prompt_cache_hit is False
    assert chunks[-1].prompt_cache_hit is False  # prompt reused in memory
    assert (tmp_path / "voice-test.pt").exists()

    # Second call hits the on-disk prompt cache and creates no new prompt.
    chunks2 = list(
        engine.synthesize_stream(
            "Chào bạn lần hai.",
            language="vi",
            prompt_cache_key="voice-test",
            ref_audio_path=str(ref),
            ref_text="Xin chào",
        )
    )
    assert chunks2[0].prompt_cache_hit is True
    assert model.prompts_created == 1
    assert engine.prewarm_prompt(
        prompt_cache_key="voice-test", ref_audio_path=str(ref), ref_text="Xin chào"
    ) is False
    assert engine.prewarm_prompt(
        prompt_cache_key="voice-other", ref_audio_path=str(ref), ref_text="Xin chào"
    ) is True
    assert model.prompts_created == 2
