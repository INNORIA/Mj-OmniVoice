# INNORIA/Mj-OmniVoice — Mojo fork của OmniVoice

Fork này giữ nguyên engine upstream (`k2-fsa/OmniVoice`) và chỉ thêm một lớp serving
nhỏ để service **Mojo TTS** dùng ổn định, đồng thời vẫn merge được upstream.

- Upstream: <https://github.com/k2-fsa/OmniVoice>
- Fork: <https://github.com/INNORIA/Mj-OmniVoice>
- Service dùng fork: repo `Mojo-Live-TTS`, thư mục `engine/` (git submodule).

## Nhánh

| Nhánh | Mục đích |
|---|---|
| `master` | Bản sao sạch của `upstream/master`, chỉ fast-forward, không commit riêng. |
| `mojo/main` | Nhánh tích hợp (mặc định). Chứa tùy biến của Mojo và luôn merge `master`. |

## Tùy biến của Mojo

Toàn bộ nằm trong `omnivoice/serving/`:

- `ServingEngine.load(ServingConfig(...))`: chọn device/dtype (CUDA → XPU → MPS → CPU),
  tải OmniVoice, tùy chọn tải Whisper ASR để tự transcribe mẫu giọng thiếu transcript.
- `ServingEngine.synthesize(...)`: wrapper generate một worker, khóa tuần tự, đo timing,
  hỗ trợ 3 chế độ clone / design / auto.
- `vietnamese.py`: chuẩn hóa `instruct` tiếng Việt (có/không dấu) + tiếng Anh sang token
  hợp lệ của upstream (giới tính, tuổi, cao độ, thì thầm, accent; cảm xúc ánh xạ xấp xỉ
  sang cao độ), bỏ qua từ không hỗ trợ thay vì lỗi; bản địa hóa tag phi ngôn ngữ tiếng
  Việt trong văn bản (`[cười]` → `[laughter]`, `[thở dài]` → `[sigh]`,
  `[ngạc nhiên]` → `[surprise-ah]`, ...). Chi tiết: `docs/serving.md`.
- Prompt cache: lưu `VoiceClonePrompt` đã mã hóa hóa từ mẫu giọng xuống đĩa, nạp lại
  cho các request sau (không cần tải/encode lại reference audio).
- Whitelist `options` và build `OmniVoiceGenerationConfig` an toàn.
- `ServingEngine.describe()`: thông tin cho health/admin.

Không sửa `omnivoice/models/`, `omnivoice/utils/`, ... để tránh xung đột merge.

## Đồng bộ upstream

Tự động: workflow `.github/workflows/upstream-sync.yml` chạy hằng ngày (và thủ công):
fast-forward `master` từ `upstream/master`, sau đó tạo PR `sync/upstream-*` để merge vào
`mojo/main`.

Thủ công:

```bash
git clone https://github.com/INNORIA/Mj-OmniVoice.git
cd Mj-OmniVoice
git remote add upstream https://github.com/k2-fsa/OmniVoice.git   # nếu chưa có
git fetch upstream
git checkout master && git merge --ff-only upstream/master && git push origin master
git checkout mojo/main && git merge master
# giải quyết xung đột (nếu có, thường chỉ ở omnivoice/serving hoặc docs), chạy test:
pip install -e ".[tn]" && pytest tests/test_serving.py
git push origin mojo/main
```

Sau khi cập nhật fork, service chỉ cần bump submodule `engine/` lên commit mới.
