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

## Vietnamese voice design & emotion cues

`omnivoice.serving.vietnamese` keeps the fork thin by translating Vietnamese
input into the canonical vocabulary upstream already understands:

- `normalize_instruct(instruct)` converts Vietnamese (with or without
  diacritics) and common English descriptors into canonical OmniVoice instruct
  tokens (`female`, `young adult`, `low pitch`, `whisper`, accents, ...).
  Unsupported modifiers are dropped and logged at debug level instead of failing
  the request; if nothing recognizable remains, it raises `ValueError` (mapped
  to `400 engine_rejected_request` by the service). Chinese instructs are passed
  through untouched for upstream validation.
- `localize_nonverbal_tags(text)` rewrites Vietnamese `[...]` cues to the
  upstream tags the model was trained on (`[cười]` → `[laughter]`,
  `[thở dài]` → `[sigh]`, `[ngạc nhiên]` → `[surprise-ah]`, ...). Matching is
  case- and diacritic-insensitive; unknown tags (pronunciation hints, literal
  brackets) are preserved.

`ServingEngine._prepare` runs both before calling `model.generate`, so the
model never receives Vietnamese instruct tokens or unlocalized Vietnamese
emotion tags.

### Instruct attribute mapping

| Vietnamese examples | Canonical token |
|---|---|
| nữ, giọng nữ, phụ nữ, cô gái | `female` (+ `young adult` for cô gái) |
| nam, giọng nam, đàn ông, chàng trai | `male` (+ `young adult` for chàng trai) |
| trẻ em, bé, cô bé | `child` |
| thiếu niên, tuổi teen | `teenager` |
| trẻ, thanh niên, người trẻ | `young adult` |
| trung niên | `middle-aged` |
| lớn tuổi, cao tuổi, già, ông lão, bà cụ | `elderly` |
| rất trầm, cực thấp | `very low pitch` |
| trầm, thấp, ấm áp (xấp xỉ) | `low pitch` |
| trung bình, trung tính | `moderate pitch` |
| cao, giọng thanh, trong trẻo | `high pitch` |
| rất cao, cao vút, the thé | `very high pitch` |
| thì thầm, thầm thì, thì thào | `whisper` |
| giọng Mỹ | `american accent` |
| giọng Anh quốc | `british accent` |
| giọng Hàn/Nhật/Trung/Nga/Ấn Độ/... | `* accent` |

Emotion words have no upstream instruct category, so they nudge the pitch
attribute as an approximation: vui vẻ/hào hứng/phấn khích/giận/sợ → `high
pitch`; buồn/bình tĩnh/nhẹ nhàng/dịu dàng → `low pitch`. An explicit pitch word
always wins over an emotion hint. Region/dialect words (miền Bắc, miền Nam,
Hà Nội, ...) and speed words (nhanh, chậm) are unsupported by the model and are
ignored; use the request's `speed`/`duration` fields for pacing.

### Non-verbal tag aliases

| Vietnamese aliases | Canonical tag |
|---|---|
| cười, cười lớn, cười khúc khích, haha | `[laughter]` |
| thở dài, thở hắt, thở phào | `[sigh]` |
| đồng ý, xác nhận, gật đầu, ừ, ừm, vâng | `[confirmation-en]` |
| hỏi, thắc mắc, hả, hử | `[question-ah]` (also `[question-oh]`, `[question-ei]`, `[question-yi]`, `[question-en]`) |
| ngạc nhiên, bất ngờ, kinh ngạc, chà, à | `[surprise-ah]` / `[surprise-oh]` / `[surprise-wa]` / `[surprise-yo]` |
| khó chịu, thất vọng, chán nản, chậc, hừ | `[dissatisfaction-hnn]` |
