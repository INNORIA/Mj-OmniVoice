"""Serving helpers maintained in the INNORIA/Mj-OmniVoice fork.

The public surface is intentionally small and stable so the Mojo TTS service can
pin this fork while ``upstream`` (k2-fsa/OmniVoice) keeps moving::

    from omnivoice.serving import ServingConfig, ServingEngine

    engine = ServingEngine.load(ServingConfig(enable_asr=False))
    result = engine.synthesize("Xin chào", language="vi", prompt_cache_key="...")
    for chunk in engine.synthesize_stream("Chào bạn. Hẹn gặp lại.", language="vi"):
        ...
"""

from omnivoice.serving.engine import (
    ServingConfig,
    ServingEngine,
    StreamChunk,
    SynthesisResult,
    build_generation_config,
    prompt_cache_path,
    resolve_device,
    resolve_dtype,
)
from omnivoice.serving.text import (
    fallback_normalize_text,
    normalize_text_with_fallback,
    split_sentences,
)
from omnivoice.serving.vietnamese import (
    localize_nonverbal_tags,
    normalize_instruct,
)

__all__ = [
    "ServingConfig",
    "ServingEngine",
    "StreamChunk",
    "SynthesisResult",
    "build_generation_config",
    "fallback_normalize_text",
    "localize_nonverbal_tags",
    "normalize_instruct",
    "normalize_text_with_fallback",
    "prompt_cache_path",
    "resolve_device",
    "resolve_dtype",
    "split_sentences",
]
