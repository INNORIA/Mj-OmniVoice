# Serving API (Mojo fork)

`omnivoice.serving` is the small integration layer maintained by INNORIA for the
Mojo TTS service. It is not part of upstream OmniVoice.

```python
from omnivoice.serving import ServingConfig, ServingEngine

engine = ServingEngine.load(
    ServingConfig(
        model="k2-fsa/OmniVoice",
        device="cuda:0",          # or "mps", "cpu", None = auto
        dtype="auto",             # float16 on accelerators, float32 on CPU
        enable_asr=True,          # Whisper for voices without a transcript
        prompt_cache_dir="/data/prompts",
    )
)

print(engine.describe())

# Voice design
design = engine.synthesize("Hello world", instruct="female, low pitch, british accent")

# Auto voice
auto = engine.synthesize("Xin chào Việt Nam", language="vi")

# Catalog voice clone with cached prompt
clone = engine.synthesize(
    "Xin chào, tôi là Mojo.",
    language="vi",
    prompt_cache_key="<voice_id>-<sample_sha256>",
    ref_audio_path="/data/cache/voices/<voice_id>.mp3",
    ref_text="Câu mẫu của giọng đọc.",  # None -> transcribe with ASR
)

print(design.waveform.shape, design.sample_rate, design.timings_ms)
```

## Notes

- `synthesize` is synchronous and guarded by a re-entrant lock. The service runs
  it in a single worker so GPU/MPS memory stays predictable.
- Prompt cache files are written atomically. Corrupted files are ignored and
  rebuilt from the reference audio.
- Simple cache keys (`[A-Za-z0-9][A-Za-z0-9_-]{0,119}`) are used as file names;
  any other key is replaced by a deterministic `k_<sha256>` hash, so a key can
  never escape the cache directory. The service passes a hex digest anyway.
- `speed` and `duration` are optional; when `duration` is given upstream lets it
  override `speed`. `options` accepts the fields of `OmniVoiceGenerationConfig`
  listed in `docs/generation-parameters.md`.
- ASR defaults to CPU on MPS because the transformers Whisper pipeline is more
  reliable there; on CUDA it shares the model device.
