import os
import sys
import wave
import numpy as np

# Ensure UTF-8 output on Windows terminal
if sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8")

from vieneu import Vieneu

print("=== 1. Khởi tạo model Vieneu ONNX (CPU) ===")
tts = Vieneu(
    backend="onnx",
    precision="int8",
    onnx_dir="model/onnx_int8",
    codec_dir="model/codec",
)

voices = tts.list_preset_voices()
print(f"Tổng số giọng preset: {len(voices)}")
print("Một số giọng mẫu:", [v[1] for v in voices[:5]])

test_text = "Xin chào bạn, đây là bản thử nghiệm của VieNeu-TTS v3 Turbo chạy hoàn toàn offline trên CPU máy tính."
selected_voice = "Mai Anh"
print(f"\n=== 2. Đang đọc thử văn bản: '{test_text}' ===")
print(f"Giọng đọc được chọn: {selected_voice}")

pcm_bytes = bytearray()
chunk_count = 0

for chunk in tts.infer_stream(test_text, voice=selected_voice):
    chunk_count += 1
    int16_chunk = (chunk * 32767).clip(-32768, 32767).astype(np.int16).tobytes()
    pcm_bytes.extend(int16_chunk)
    print(f"  > Đã tạo chunk #{chunk_count} ({len(chunk)} samples)...")

output_wav = "test_output.wav"
with wave.open(output_wav, "wb") as wf:
    wf.setnchannels(1)
    wf.setsampwidth(2)
    wf.setframerate(48000)
    wf.writeframes(pcm_bytes)

duration = len(pcm_bytes) / (2 * 48000)
file_size = os.path.getsize(output_wav)
print(f"\n=== 3. Kết quả ===")
print(f"✓ Đã sinh thành công {chunk_count} chunk âm thanh!")
print(f"✓ File âm thanh WAV: {output_wav}")
print(f"✓ Độ dài âm thanh: {duration:.2f} giây")
print(f"✓ Kích thước file: {file_size / 1024:.1f} KB")
print("✓ VieNeu-TTS đã hoạt động hoàn hảo offline trên CPU!")
