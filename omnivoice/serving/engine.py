"""Inference wrapper + prompt cache used by the Mojo TTS service.

This module is the Mojo-specific part of the fork. Keep it thin: add serving
concerns here (loading policy, serialised inference, prompt caching, timing)
instead of changing upstream model code. That keeps merges from
``upstream/master`` cheap.
"""

from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)

_DTYPE_MAP = {
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float32": torch.float32,
}

# Options accepted by ``OmniVoiceGenerationConfig`` (upstream).
_GENERATION_CONFIG_FIELDS = {
    "num_step",
    "guidance_scale",
    "t_shift",
    "layer_penalty_factor",
    "position_temperature",
    "class_temperature",
    "denoise",
    "preprocess_prompt",
    "postprocess_output",
    "audio_chunk_duration",
    "audio_chunk_threshold",
    "pad_duration",
    "fade_duration",
}


class ServingConfigError(ValueError):
    """Raised for invalid serving configuration."""


@dataclass(frozen=True)
class ServingConfig:
    """Configuration for :class:`ServingEngine`.

    Args:
        model: Hugging Face repo id or local checkpoint directory.
        device: ``cuda``, ``cuda:0``, ``mps``, ``xpu``, ``cpu`` or ``None`` to
            auto-detect (CUDA > XPU > MPS > CPU, same order as upstream).
        dtype: ``auto``, ``float16``, ``bfloat16`` or ``float32``. ``auto``
            picks float16 on accelerators and float32 on CPU.
        enable_asr: Load Whisper so reference audio without a transcript can be
            auto-transcribed (needed for many catalog voices).
        asr_model: Whisper checkpoint used when ``enable_asr`` is true.
        asr_device: Device for Whisper. Defaults to the model device, except on
            MPS where CPU is used because the transformers pipeline is more
            reliable there.
        prompt_cache_dir: Directory for reusable ``VoiceClonePrompt`` files.
            ``None`` disables persistent prompt caching.
        torch_threads: Optional ``torch.set_num_threads`` override.
    """

    model: str = "k2-fsa/OmniVoice"
    device: Optional[str] = None
    dtype: str = "auto"
    enable_asr: bool = True
    asr_model: str = "openai/whisper-large-v3-turbo"
    asr_device: Optional[str] = None
    prompt_cache_dir: Optional[str] = None
    torch_threads: int = 0

    def __post_init__(self) -> None:
        if not self.model or not self.model.strip():
            raise ServingConfigError("model must not be empty")
        if self.dtype not in {"auto", *_DTYPE_MAP}:
            raise ServingConfigError(
                f"dtype must be one of auto, {', '.join(sorted(_DTYPE_MAP))}"
            )
        if self.torch_threads < 0:
            raise ServingConfigError("torch_threads must be >= 0")


@dataclass
class SynthesisResult:
    """Result of one synthesis call."""

    waveform: np.ndarray
    sample_rate: int
    mode: str
    prompt_cache_hit: bool = False
    prompt_cache_used: bool = False
    timings_ms: dict[str, float] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.timings_ms is None:
            self.timings_ms = {}

    @property
    def duration_seconds(self) -> float:
        return float(len(self.waveform)) / float(self.sample_rate)


def resolve_device(device: Optional[str] = None) -> str:
    """Resolve an explicit device or auto-detect the best available one."""
    if device:
        return device.strip()
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    backends = getattr(torch.backends, "mps", None)
    if backends is not None and backends.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(device: str, dtype: str = "auto") -> torch.dtype:
    """Resolve a dtype name (or ``auto``) for *device*."""
    if dtype != "auto":
        if dtype not in _DTYPE_MAP:
            raise ServingConfigError(f"unsupported dtype: {dtype}")
        return _DTYPE_MAP[dtype]
    device_type = device.split(":", 1)[0].lower()
    if device_type in {"cuda", "mps", "xpu"}:
        return torch.float16
    return torch.float32


def resolve_asr_device(device: str, asr_device: Optional[str]) -> str:
    """Pick the ASR device (CPU is the safe default on Apple MPS)."""
    if asr_device:
        return asr_device.strip()
    if device.split(":", 1)[0].lower() == "mps":
        return "cpu"
    return device


def prompt_cache_path(cache_dir: str, cache_key: str) -> Path:
    """Return a safe, deterministic prompt cache path for *cache_key*."""
    import hashlib
    import re

    if not cache_key or not cache_key.strip():
        raise ServingConfigError("cache_key must not be empty")
    # Cache keys can come from user-facing identifiers; never use them raw as
    # a path component. Simple names are kept readable, anything else is
    # replaced by a deterministic hash so it can never escape cache_dir.
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,119}", cache_key):
        safe = cache_key
    else:
        safe = "k_" + hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:40]
    return Path(cache_dir) / f"{safe}.pt"


def normalize_generation_options(options: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Validate/filter options before handing them to upstream's dataclass."""
    if not options:
        return {}
    cleaned: dict[str, Any] = {}
    for key, value in options.items():
        if value is None:
            continue
        if key not in _GENERATION_CONFIG_FIELDS:
            raise ServingConfigError(f"unknown generation option: {key}")
        cleaned[key] = value
    return cleaned


def build_generation_config(options: Optional[dict[str, Any]] = None) -> Any:
    """Build an upstream ``OmniVoiceGenerationConfig`` from a plain dict."""
    from omnivoice.models.omnivoice import OmniVoiceGenerationConfig

    valid = {f.name for f in fields(OmniVoiceGenerationConfig)}
    cleaned = {k: v for k, v in normalize_generation_options(options).items() if k in valid}
    return OmniVoiceGenerationConfig(**cleaned)


class ServingEngine:
    """Serialised inference wrapper around :class:`omnivoice.OmniVoice`.

    The engine is deliberately synchronous. Callers (the web service) run it
    in a worker thread and own queueing/metrics. A re-entrant lock still guards
    ``generate`` so accidental concurrent use cannot corrupt model state.
    """

    def __init__(
        self,
        model: Any,
        config: ServingConfig,
        *,
        device: str,
        dtype: torch.dtype,
        asr_device: str,
        asr_available: bool,
        asr_error: Optional[str],
        load_seconds: float,
    ) -> None:
        self.model = model
        self.config = config
        self.device = device
        self.dtype = dtype
        self.asr_device = asr_device
        self.asr_available = asr_available
        self.asr_error = asr_error
        self.load_seconds = load_seconds
        self.sample_rate = int(getattr(model, "sampling_rate", 24000) or 24000)
        self.model_name = config.model
        self._lock = threading.RLock()

    # ------------------------------------------------------------------
    # Loading
    # ------------------------------------------------------------------
    @classmethod
    def load(cls, config: Optional[ServingConfig] = None) -> "ServingEngine":
        """Load the OmniVoice model (and optionally Whisper) onto a device."""
        config = config or ServingConfig()
        started = time.perf_counter()

        if config.torch_threads:
            torch.set_num_threads(config.torch_threads)

        device = resolve_device(config.device)
        dtype = resolve_dtype(device, config.dtype)
        asr_device = resolve_asr_device(device, config.asr_device)

        from omnivoice.models.omnivoice import OmniVoice

        logger.info(
            "Loading OmniVoice model %s on %s (%s)", config.model, device, dtype
        )
        model = OmniVoice.from_pretrained(
            config.model,
            device_map=device,
            dtype=dtype,
            load_asr=False,
        )
        model.eval()

        asr_available = False
        asr_error: Optional[str] = None
        if config.enable_asr:
            try:
                logger.info(
                    "Loading ASR model %s on %s", config.asr_model, asr_device
                )
                model.load_asr_model(
                    model_name=config.asr_model, device=asr_device
                )
                asr_available = True
            except Exception as exc:  # pragma: no cover - depends on env/models
                asr_error = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "ASR could not be loaded; voices without a reference "
                    "transcript will be unavailable: %s",
                    asr_error,
                )

        if config.prompt_cache_dir:
            Path(config.prompt_cache_dir).mkdir(parents=True, exist_ok=True)

        load_seconds = time.perf_counter() - started
        logger.info("Serving engine ready in %.1fs (ASR=%s)", load_seconds, asr_available)
        return cls(
            model,
            config,
            device=device,
            dtype=dtype,
            asr_device=asr_device,
            asr_available=asr_available,
            asr_error=asr_error,
            load_seconds=load_seconds,
        )

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    def describe(self) -> dict[str, Any]:
        """JSON-friendly description for health/admin endpoints."""
        cfg = asdict(self.config)
        return {
            "model": self.model_name,
            "device": self.device,
            "dtype": str(self.dtype).replace("torch.", ""),
            "sample_rate": self.sample_rate,
            "asr_enabled": bool(self.config.enable_asr),
            "asr_available": bool(self.asr_available),
            "asr_model": self.config.asr_model if self.config.enable_asr else None,
            "asr_device": self.asr_device if self.config.enable_asr else None,
            "asr_error": self.asr_error,
            "prompt_cache_enabled": bool(self.config.prompt_cache_dir),
            "load_seconds": round(self.load_seconds, 3),
            "config": cfg,
        }

    # ------------------------------------------------------------------
    # Prompt cache
    # ------------------------------------------------------------------
    def _prompt_file(self, cache_key: str) -> Optional[Path]:
        if not self.config.prompt_cache_dir:
            return None
        return prompt_cache_path(self.config.prompt_cache_dir, cache_key)

    def _load_prompt(self, path: Path) -> Any:
        from omnivoice.models.omnivoice import VoiceClonePrompt

        return VoiceClonePrompt.load(str(path), map_location="cpu")

    def _create_prompt(
        self, ref_audio_path: str, ref_text: Optional[str]
    ) -> Any:
        if not ref_audio_path:
            raise ValueError("ref_audio_path is required when no cached prompt exists")
        if ref_text is not None:
            ref_text = ref_text.strip() or None
        if ref_text is None and not self.asr_available:
            raise RuntimeError(
                "Reference transcript is missing and ASR is not available. "
                "Provide ref_text or enable ASR (ServingConfig.enable_asr)."
            )
        return self.model.create_voice_clone_prompt(
            ref_audio=ref_audio_path,
            ref_text=ref_text,
            preprocess_prompt=True,
        )

    def _save_prompt(self, prompt: Any, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            prompt.save(str(tmp))
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                tmp.unlink(missing_ok=True)

    # ------------------------------------------------------------------
    # Synthesis
    # ------------------------------------------------------------------
    def synthesize(
        self,
        text: str,
        *,
        language: Optional[str] = None,
        instruct: Optional[str] = None,
        prompt_cache_key: Optional[str] = None,
        ref_audio_path: Optional[str] = None,
        ref_text: Optional[str] = None,
        speed: Optional[float] = None,
        duration: Optional[float] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> SynthesisResult:
        """Generate one waveform.

        Exactly one of the following modes is used:

        * clone: ``prompt_cache_key`` and/or ``ref_audio_path`` (+ ``ref_text``)
        * design: ``instruct``
        * auto: none of the above
        """
        text = (text or "").strip()
        if not text:
            raise ValueError("text must not be empty")
        instruct = (instruct or "").strip() or None
        language = (language or "").strip() or None

        has_prompt_source = bool(prompt_cache_key or ref_audio_path)
        if instruct and has_prompt_source:
            raise ValueError("instruct cannot be combined with a reference voice")

        if instruct:
            mode = "design"
        elif has_prompt_source:
            mode = "clone"
        else:
            mode = "auto"

        raw_options = dict(options or {})
        normalize_text = bool(raw_options.pop("normalize_text", False))
        generation_config = build_generation_config(raw_options)

        timings: dict[str, float] = {}
        prompt = None
        prompt_cache_hit = False
        prompt_cache_used = False

        with self._lock:
            if prompt_cache_key:
                prompt_cache_used = True
                cache_path = self._prompt_file(prompt_cache_key)
                if cache_path is not None and cache_path.is_file():
                    t0 = time.perf_counter()
                    try:
                        prompt = self._load_prompt(cache_path)
                        prompt_cache_hit = True
                    except Exception as exc:  # corrupted cache -> rebuild
                        logger.warning(
                            "Ignoring unreadable prompt cache %s: %s", cache_path, exc
                        )
                        prompt = None
                    timings["prompt_ms"] = round((time.perf_counter() - t0) * 1000, 3)
                if prompt is None:
                    if not ref_audio_path:
                        raise FileNotFoundError(
                            "No cached prompt and no ref_audio_path was supplied"
                        )
                    t0 = time.perf_counter()
                    prompt = self._create_prompt(ref_audio_path, ref_text)
                    if cache_path is not None:
                        self._save_prompt(prompt, cache_path)
                    timings["prompt_ms"] = round((time.perf_counter() - t0) * 1000, 3)
            elif ref_audio_path:
                # One-off clone without persistent cache (still requires text or ASR).
                t0 = time.perf_counter()
                prompt = self._create_prompt(ref_audio_path, ref_text)
                timings["prompt_ms"] = round((time.perf_counter() - t0) * 1000, 3)

            kwargs: dict[str, Any] = {
                "text": text,
                "language": language,
                "voice_clone_prompt": prompt,
                "instruct": instruct,
                "generation_config": generation_config,
                "normalize_text": normalize_text,
            }
            if speed is not None:
                kwargs["speed"] = float(speed)
            if duration is not None:
                kwargs["duration"] = float(duration)

            t0 = time.perf_counter()
            audios = self.model.generate(**kwargs)
            timings["generate_ms"] = round((time.perf_counter() - t0) * 1000, 3)

        if not audios:
            raise RuntimeError("OmniVoice returned no audio")
        waveform = np.asarray(audios[0], dtype=np.float32)
        if waveform.ndim != 1:
            waveform = waveform.reshape(-1)
        if waveform.size == 0:
            raise RuntimeError("OmniVoice returned empty audio")

        return SynthesisResult(
            waveform=waveform,
            sample_rate=self.sample_rate,
            mode=mode,
            prompt_cache_hit=prompt_cache_hit,
            prompt_cache_used=prompt_cache_used,
            timings_ms=timings,
        )
