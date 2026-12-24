"""Serving helpers maintained in the INNORIA/Mj-OmniVoice fork.

The public surface is intentionally small and stable so the Mojo TTS service can
pin this fork while ``upstream`` (k2-fsa/OmniVoice) keeps moving::

    from omnivoice.serving import ServingConfig, ServingEngine

    engine = ServingEngine.load(ServingConfig(enable_asr=False))
    result = engine.synthesize("Xin chào", language="vi", prompt_cache_key="...")
"""

from omnivoice.serving.engine import (
    ServingConfig,
    ServingEngine,
    SynthesisResult,
    build_generation_config,
    prompt_cache_path,
    resolve_device,
    resolve_dtype,
)

__all__ = [
    "ServingConfig",
    "ServingEngine",
    "SynthesisResult",
    "build_generation_config",
    "prompt_cache_path",
    "resolve_device",
    "resolve_dtype",
]
