"""VieNeu-TTS v3 Turbo — minimal CPU streaming API (FastAPI).

Đã cắt gọn từ https://github.com/pnnbao97/VieNeu-TTS (Apache-2.0) — xem NOTICE.
Hỗ trợ:
- GET /stream?text=...&voice_id=...&sample_rate=16000&camera_mode=true
- POST /stream  (JSON: text, voice_id, sample_rate, camera_mode)
- GET /voices   (Liệt kê danh sách giọng đọc có sẵn)
"""
import io
import itertools
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional
import wave

from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI, HTTPException, Query, Security, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.security import APIKeyHeader, APIKeyQuery, HTTPAuthorizationCredentials, HTTPBearer
import numpy as np
from pydantic import BaseModel, Field
import uvicorn

from vieneu import Vieneu

SAMPLE_RATE_DEFAULT = 48_000
SAMPLE_RATE_CAMERA = 16_000

API_DESCRIPTION = """
### 🎙️ VieNeu-TTS v3 Turbo — Vietnamese Text-to-Speech Streaming API

Hệ thống API sinh giọng nói tiếng Việt thời gian thực (Real-time Audio Streaming) tối ưu cho CPU. Hỗ trợ chuẩn Camera Imou/Dahua 16kHz.

---

### 🤖 Hướng dẫn dành cho AI Agent & Lập trình viên

#### 1. Định dạng âm thanh đầu ra
* **Content-Type**: `audio/wav`
* **Sample Rate**: `48,000 Hz` (mặc định) hoặc `16,000 Hz` (khi bật `camera_mode=true` hoặc `sample_rate=16000`)
* **Bit Depth**: `16-bit signed PCM`
* **Channels**: `1 (Mono)`
* **Truyền tải**: `HTTP Chunked Transfer Encoding`. Client sẽ nhận được chunk đầu tiên (chứa WAV header 44 byte và âm thanh ban đầu) chỉ sau ~100–300 ms (Time-to-First-Audio), sau đó liên tục nhận các audio chunk PCM16 cho đến hết câu.

#### 2. Khuyến nghị phương thức
* **Nên dùng `POST /stream`**: Dùng cho mọi tích hợp từ AI Agent, Backend hoặc App vì nhận dữ liệu qua **JSON body**, không bị giới hạn độ dài ký tự URL và tránh lỗi mã hóa UTF-8.
* **Dùng `GET /stream`**: Tiện lợi khi mở trực tiếp trong thẻ `<audio src="...">` của HTML hoặc nghe thử nhanh trên trình duyệt.
* **Dùng `GET /voices`**: Lấy danh sách toàn bộ các giọng đọc mẫu (preset voices) và thông tin giới tính, vùng miền.
* **Chế độ Loa Camera (`camera_mode=true`)**: Tự động hạ mẫu chuẩn 3:1 từ 48kHz về 16kHz trực tiếp theo từng chunk stream để phát thẳng ra loa Camera IoT (Imou/Dahua), giảm 66% băng thông.

#### 3. Cơ chế Hỗ trợ Nhiều Client Đồng thời (Multi-client) & Bảo mật Token
* **Hỗ trợ đa luồng độc lập**: Server phục vụ nhiều luồng gọi TTS cùng lúc, xử lý song song và an toàn bộ nhớ (Thread-safe). Không tự hủy hay ngắt luồng đang phát khi có request mới đến.
* **Xác thực Token (Bảo mật)**:
  Nếu server có cấu hình token (`TTS_TOKEN` trong `.env`), client có thể gửi token qua bất kỳ cách nào sau đây:
  - Header: `Authorization: Bearer <token>`
  - Header: `X-API-Key: <token>`
  - Query parameter: `?token=<token>` (thích hợp cho thẻ `<audio>` / trình duyệt)
  - JSON Body (cho POST): `{"token": "<token>", ...}`

---

### 💻 Ví dụ tích hợp (Code Snippets)

#### **Python (httpx / requests stream)**:
```python
import httpx

url = "http://localhost:18001/stream"
headers = {"Authorization": "Bearer <YOUR_TTS_TOKEN>"}
payload = {
    "text": "Xin chào bạn, tôi là trợ lý AI VieNeu TTS.",
    "voice_id": "Minh Quân",
    "camera_mode": False
}

with httpx.stream("POST", url, json=payload, headers=headers, timeout=60.0) as response:
    response.raise_for_status()
    with open("output.wav", "wb") as f:
        for chunk in response.iter_bytes():
            f.write(chunk)
```

#### **cURL (CLI)**:
```bash
# Chuẩn 48kHz chất lượng cao kèm Bearer Token
curl -X POST "http://localhost:18001/stream" \\
     -H "Authorization: Bearer <YOUR_TTS_TOKEN>" \\
     -H "Content-Type: application/json" \\
     -d '{"text": "Xin chào Việt Nam", "voice_id": "Minh Quân"}' \\
     --output speech.wav

# Chuẩn 16kHz cho Loa Camera
curl -X POST "http://localhost:18001/stream" \\
     -H "Authorization: Bearer <YOUR_TTS_TOKEN>" \\
     -H "Content-Type: application/json" \\
     -d '{"text": "Xin chào bạn.", "voice_id": "Minh Quân", "camera_mode": true}' \\
     --output cam16k.wav
```
"""

app = FastAPI(
    title="VieNeu-TTS v3 Turbo API",
    description=API_DESCRIPTION,
    version="3.8.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

security_bearer = HTTPBearer(auto_error=False, description="Bearer Token xác thực API")
security_header = APIKeyHeader(name="X-API-Key", auto_error=False, description="X-API-Key xác thực API")
security_query = APIKeyQuery(name="token", auto_error=False, description="Token qua query parameter")

vieneu = None

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT_DIR / "model"

# Multi-client request tracking
_req_counter = itertools.count(1)
_active_streams = 0
_stats_lock = threading.Lock()


def get_valid_tokens() -> set[str]:
    raw = os.environ.get("TTS_TOKEN") or os.environ.get("AUTH_TOKEN") or ""
    return {t.strip() for t in raw.split(",") if t.strip()}


def verify_token(
    bearer: Optional[HTTPAuthorizationCredentials] = None,
    header_key: Optional[str] = None,
    query_token: Optional[str] = None,
    body_token: Optional[str] = None,
) -> bool:
    valid_tokens = get_valid_tokens()
    if not valid_tokens:
        return True

    candidate = None
    if bearer and bearer.credentials:
        candidate = bearer.credentials.strip()
    elif header_key:
        candidate = header_key.strip()
    elif query_token:
        candidate = query_token.strip()
    elif body_token:
        candidate = body_token.strip()

    if not candidate or candidate not in valid_tokens:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized: Token không hợp lệ hoặc thiếu Token xác thực.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return True


def _local_dir(env_name: str, *sub: str) -> Optional[str]:
    """Env override, else bundled ``model/<sub>`` if present, else None (HF cache)."""
    v = os.environ.get(env_name)
    if v:
        return v
    p = MODEL_DIR.joinpath(*sub)
    return str(p) if p.is_dir() else None


def load_model():
    global vieneu
    print(f"Loading VieNeu-TTS v3 Turbo ({os.environ.get('VIENEU_PRECISION', 'fp32')}, CPU)...")
    vieneu = Vieneu(
        backend="onnx",
        precision=os.environ.get("VIENEU_PRECISION", "fp32"),
        onnx_dir=_local_dir("VIENEU_ONNX_DIR", "onnx_int8"),
        codec_dir=_local_dir("VIENEU_CODEC_DIR", "codec"),
    )
    print(f"Ready. intra_op threads: {getattr(vieneu.engine, 'ort_intra_op_threads', '?')}")


load_model()


def _resample_48k_to_16k(audio_f32: np.ndarray) -> np.ndarray:
    """
    Hạ mẫu chuẩn 3:1 từ 48,000 Hz về 16,000 Hz.
    Ưu tiên scipy.signal.resample_poly nếu có; fallback sang bộ lọc FIR chống răng cưa (pure numpy).
    """
    try:
        import scipy.signal
        return scipy.signal.resample_poly(audio_f32, 1, 3).astype(np.float32)
    except Exception:
        # 21-tap FIR anti-aliasing filter (cutoff ~0.33 pi)
        taps = np.array([
            -0.001, -0.004, 0.007, 0.033, 0.038, -0.019, -0.109,
            -0.103, 0.125, 0.449, 0.600, 0.449, 0.125, -0.103,
            -0.109, -0.019, 0.038, 0.033, 0.007, -0.004, -0.001
        ], dtype=np.float32)
        taps /= np.sum(taps)
        return np.convolve(audio_f32, taps, mode="same")[::3].astype(np.float32)


def _pcm16(audio_f32: np.ndarray) -> bytes:
    return (np.asarray(audio_f32) * 32767).clip(-32768, 32767).astype(np.int16).tobytes()


def _fix_mojibake(s: Optional[str]) -> Optional[str]:
    if not s:
        return s
    try:
        return s.encode("latin1").decode("utf-8")
    except Exception:
        return s


def _create_audio_stream(
    text: str,
    voice_id: Optional[str] = None,
    sample_rate: Optional[int] = None,
    camera_mode: bool = False,
):
    text = _fix_mojibake(text) or text
    voice_id = _fix_mojibake(voice_id) or voice_id

    presets = getattr(vieneu, "_preset_voices", {}) if vieneu else {}
    default_voice = getattr(vieneu, "_default_voice", "Minh Quân") if vieneu else "Minh Quân"
    if not voice_id or voice_id == "string" or voice_id not in presets:
        voice_id = default_voice

    req_id = next(_req_counter)
    target_sr = SAMPLE_RATE_CAMERA if (camera_mode or sample_rate == 16_000) else SAMPLE_RATE_DEFAULT

    def gen():
        global _active_streams
        with _stats_lock:
            _active_streams += 1
            current_active = _active_streams
        print(f"[Stream #{req_id}] Bắt đầu TTS ('{text[:30]}...'). Đang xử lý: {current_active} luồng đồng thời")

        try:
            h = io.BytesIO()
            with wave.open(h, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(target_sr)
                w.setnframes(1_000_000_000)
            yield h.getvalue()

            t0 = time.perf_counter()
            first_at = None
            n_chunks = 0
            emitted = 0
            for chunk in vieneu.infer_stream(text, voice=voice_id or None):
                if chunk is None or len(chunk) == 0:
                    continue

                # Hạ mẫu trực tiếp từ 48kHz về 16kHz cho Camera
                if target_sr == SAMPLE_RATE_CAMERA:
                    chunk = _resample_48k_to_16k(chunk)

                if first_at is None:
                    first_at = time.perf_counter() - t0
                    print(f"[Stream #{req_id}] TTFA: {first_at*1000:.0f} ms (Target SR: {target_sr} Hz)")

                n_chunks += 1
                emitted += len(chunk)
                yield _pcm16(chunk)

            if first_at is not None:
                gen_time = time.perf_counter() - t0
                audio_s = emitted / target_sr
                rtf = gen_time / audio_s if audio_s else 0
                print(f"[Stream #{req_id}] {n_chunks} chunks | audio {audio_s:.2f}s | gen {gen_time:.2f}s "
                      f"| SR {target_sr}Hz | RTF {rtf:.3f}" if rtf else "")
        except GeneratorExit:
            print(f"[Stream #{req_id}] Client đã ngắt kết nối.")
        except Exception as e:
            print(f"[Stream #{req_id}] Lỗi stream: {e}")
            raise
        finally:
            with _stats_lock:
                _active_streams -= 1
                remaining = _active_streams
            print(f"[Stream #{req_id}] Kết thúc stream. Còn lại: {remaining} luồng đang chạy")

    return StreamingResponse(
        gen(),
        media_type="audio/wav",
        headers={
            "Content-Type": "audio/wav",
            "X-Audio-Sample-Rate": str(target_sr),
            "X-Audio-Channels": "1",
            "X-Audio-Format": "PCM_S16LE",
        }
    )


class StreamReq(BaseModel):
    text: str = Field(
        default="Xin chào các bạn, tôi là trợ lý ảo được tích hợp mô hình VieNeu-TTS v3 Turbo.",
        title="Văn bản tiếng Việt",
        description="Đoạn văn bản tiếng Việt cần đọc thành giọng nói. Hỗ trợ chữ viết, số đếm, ngày tháng và các ký tự chấm phẩy ngắt câu.",
        examples=["Xin chào các bạn, tôi là trợ lý ảo được tích hợp mô hình VieNeu-TTS v3 Turbo."]
    )
    voice_id: Optional[str] = Field(
        default="Minh Quân",
        title="Tên giọng đọc (Preset Voice)",
        description="Tên giọng đọc mẫu từ danh sách hỗ trợ (gọi GET /voices để xem). Bỏ trống hoặc null sẽ dùng giọng mặc định ('Minh Quân'). Ví dụ: 'Minh Quân', 'Mai Anh', 'Quỳnh Anh', 'Thái Sơn', 'Trúc Ly', 'Ngọc Linh'...",
        examples=["Minh Quân"]
    )
    sample_rate: Optional[int] = Field(
        default=None,
        title="Tần số lấy mẫu (Sample Rate)",
        description="Tùy chọn tần số mẫu: 48000 (mặc định) hoặc 16000 (chuẩn Camera).",
        examples=[48000, 16000]
    )
    camera_mode: Optional[bool] = Field(
        default=False,
        title="Chế độ Loa Camera 16kHz",
        description="Cờ bật chuẩn 16,000 Hz 16-bit Mono cho Loa Camera Imou/Dahua hoặc thiết bị IoT. Khi bật True, luồng âm thanh tự động hạ mẫu về 16kHz trực tiếp theo từng chunk stream.",
        examples=[False, True]
    )
    token: Optional[str] = Field(
        default=None,
        title="API Token",
        description="Token bảo mật API nếu server yêu cầu xác thực (có thể truyền tại đây hoặc qua Header Authorization Bearer, X-API-Key, Query ?token=).",
        examples=["<YOUR_TTS_TOKEN>"]
    )


class VoiceItem(BaseModel):
    id: str = Field(..., description="ID / tên định danh giọng đọc để truyền vào request TTS (voice_id)")
    label: str = Field(..., description="Tên hiển thị kèm mô tả ngắn gọn")
    gender: Optional[str] = Field(None, description="Giới tính của giọng đọc: 'male' (nam) hoặc 'female' (nữ)")
    description: Optional[str] = Field(None, description="Mô tả vùng miền và phong cách phát âm")


class VoicesResponse(BaseModel):
    default_voice: str = Field(..., description="Tên giọng đọc được dùng mặc định khi không truyền voice_id")
    total: int = Field(..., description="Tổng số giọng đọc preset khả dụng")
    voices: List[VoiceItem] = Field(..., description="Danh sách các giọng đọc")


@app.post(
    "/stream",
    summary="Stream Audio TTS (Khuyến nghị cho AI Agent / Ứng dụng)",
    description="""
Gửi văn bản tiếng Việt qua **JSON body** và nhận về luồng âm thanh **WAV (16-bit Mono)** theo cơ chế HTTP chunked streaming.

---

### ⚡ CÁCH GỌI ĐỂ PHÁT ÂM THANH LẬP TỨC (Độ trễ cực thấp ~100-300ms)

> **⚠️ Lưu ý quan trọng:** Không đợi tải xong toàn bộ file mới phát, cũng không dán link stream trực tiếp vào thẻ HTML5 `<audio>` hoặc thanh địa chỉ trình duyệt (vì trình duyệt sẽ tự động buffer 1-2 giây âm thanh mới chịu phát ra loa).

Để phát ngay tức thì khi âm thanh vừa được sinh ra (Time-to-First-Audio):
1. **Bỏ qua 44 byte đầu tiên**: Chunk đầu tiên từ server trả về chứa 44 byte WAV header. Nếu đưa vào luồng Raw PCM thì bỏ qua 44 byte này (`chunk[44:]`), các chunk sau là dữ liệu âm thanh PCM 16-bit nguyên bản.
2. **Đọc chunk tới đâu đẩy ra loa tới đó**: Sử dụng stream reader đọc từng chunk nhị phân và ghi thẳng vào sound driver (PortAudio / sounddevice / Web Audio API) theo vòng lặp thời gian thực.
3. **Bật `camera_mode: true` (nếu cần tối ưu mạng)**: Xuất chuẩn 16,000 Hz giúp giảm 66% băng thông, chunk nhỏ hơn truyền qua mạng nhanh hơn.

---

### 💻 Code Mẫu Phát Lập Tức (Instant Playback):

#### 1. Python (dùng `httpx` + `sounddevice`):
```python
import httpx
import sounddevice as sd
import numpy as np

URL = "http://localhost:18001/stream"  # hoặc link Cloudflare Tunnel
PAYLOAD = {
    "text": "Xin chào, đây là âm thanh được phát lập tức sau 200 mili giây.",
    "voice_id": "Minh Quân",
    "sample_rate": 48000,
    "camera_mode": False
}

sample_rate = 16000 if PAYLOAD.get("camera_mode") else PAYLOAD.get("sample_rate", 48000)

with sd.OutputStream(samplerate=sample_rate, channels=1, dtype="int16") as stream:
    with httpx.stream("POST", URL, json=PAYLOAD, timeout=60.0) as resp:
        resp.raise_for_status()
        is_first = True
        for chunk in resp.iter_bytes():
            if not chunk:
                continue
            if is_first:
                # 44 byte đầu là WAV header, phần còn lại là audio PCM16
                chunk = chunk[44:]
                is_first = False
            if chunk:
                data = np.frombuffer(chunk, dtype=np.int16)
                stream.write(data)  # Đẩy thẳng ra loa ngay lập tức!
```

#### 2. JavaScript Web (Web Audio API - Không bị trình duyệt buffer):
```javascript
const sampleRate = 48000;
const audioCtx = new (window.AudioContext || window.webkitAudioContext)({ sampleRate });
let nextPlayTime = audioCtx.currentTime;

async function playStreamTTS(text, voice = "Minh Quân") {
    const res = await fetch("http://localhost:18001/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ text, voice_id: voice })
    });

    const reader = res.body.getReader();
    let isFirst = true;

    while (true) {
        const { done, value } = await reader.read();
        if (done) break;

        let pcmData = value;
        if (isFirst) {
            pcmData = value.subarray(44); // Bỏ 44 byte WAV header
            isFirst = false;
        }

        if (pcmData.length > 0) {
            // Chuyển Int16 sang Float32 cho Web Audio API
            const int16 = new Int16Array(pcmData.buffer, pcmData.byteOffset, pcmData.length / 2);
            const float32 = new Float32Array(int16.length);
            for (let i = 0; i < int16.length; i++) float32[i] = int16[i] / 32768.0;

            const buffer = audioCtx.createBuffer(1, float32.length, sampleRate);
            buffer.copyToChannel(float32, 0);

            const source = audioCtx.createBufferSource();
            source.buffer = buffer;
            source.connect(audioCtx.destination);

            const startTime = Math.max(audioCtx.currentTime, nextPlayTime);
            source.start(startTime);
            nextPlayTime = startTime + buffer.duration;
        }
    }
}
```

---

### ⚙️ Các tham số:
* **text** *(bắt buộc)*: Chuỗi văn bản tiếng Việt.
* **voice_id** *(tùy chọn)*: Tên giọng đọc (ví dụ: `"Minh Quân"`, `"Mai Anh"`). Nếu bỏ trống sẽ dùng `"Minh Quân"`.
* **sample_rate** *(tùy chọn)*: `48000` hoặc `16000`.
* **camera_mode** *(tùy chọn)*: `true` nếu muốn xuất chuẩn 16,000 Hz cho Loa Camera Imou/Dahua.

### Định dạng trả về:
* **Header**: `Content-Type: audio/wav`
* **Body**: Stream dữ liệu âm thanh nhị phân (Binary WAV). Bạn có thể phát trực tiếp ra loa qua Audio Player hoặc ghi vào file `.wav`.
    """,
    response_description="Luồng dữ liệu âm thanh nhị phân WAV 16-bit PCM Mono",
    responses={
        200: {
            "content": {"audio/wav": {}},
            "description": "Stream âm thanh WAV thành công"
        }
    }
)
async def stream_post(
    req: StreamReq,
    bearer: Optional[HTTPAuthorizationCredentials] = Security(security_bearer),
    header_key: Optional[str] = Security(security_header),
    query_token: Optional[str] = Security(security_query),
):
    verify_token(bearer=bearer, header_key=header_key, query_token=query_token, body_token=req.token)
    return _create_audio_stream(
        text=req.text,
        voice_id=req.voice_id,
        sample_rate=req.sample_rate,
        camera_mode=req.camera_mode or False,
    )


@app.get(
    "/stream",
    summary="Stream Audio TTS qua Query Parameters (Trình duyệt / Test nhanh)",
    description="""
Tương tự như `POST /stream` nhưng nhận dữ liệu qua Query Parameters trên URL.
Phù hợp khi nhúng trực tiếp vào thẻ HTML5 `<audio src="http://.../stream?text=...&token=..."/>` hoặc thử nhanh trên trình duyệt.
    """,
    response_description="Luồng dữ liệu âm thanh nhị phân WAV 16-bit PCM Mono",
    responses={
        200: {
            "content": {"audio/wav": {}},
            "description": "Stream âm thanh WAV thành công"
        }
    }
)
async def stream_get(
    text: str = Query(
        ...,
        title="Văn bản tiếng Việt",
        description="Đoạn văn bản cần đọc thành tiếng",
        examples=["Xin chào bạn"]
    ),
    voice_id: Optional[str] = Query(
        default=None,
        title="Tên giọng đọc",
        description="Tên giọng mẫu (mặc định: Minh Quân)",
        examples=["Minh Quân"]
    ),
    sample_rate: Optional[int] = Query(
        default=None,
        title="Tần số lấy mẫu",
        description="Tần số mẫu đầu ra: 48000 (mặc định) hoặc 16000 (chuẩn Camera).",
        examples=[48000, 16000]
    ),
    camera_mode: bool = Query(
        default=False,
        title="Chế độ Camera 16kHz",
        description="Cờ chuyên dụng cho Camera Imou/Dahua. Khi bật True, tự động xuất chuẩn 16,000 Hz 16-bit Mono."
    ),
    token: Optional[str] = Query(
        default=None,
        title="API Token",
        description="Token xác thực API bảo mật nếu server yêu cầu."
    ),
    bearer: Optional[HTTPAuthorizationCredentials] = Security(security_bearer),
    header_key: Optional[str] = Security(security_header),
):
    verify_token(bearer=bearer, header_key=header_key, query_token=token)
    return _create_audio_stream(
        text=text,
        voice_id=voice_id,
        sample_rate=sample_rate,
        camera_mode=camera_mode,
    )


@app.get(
    "/voices",
    summary="Lấy danh sách các giọng đọc hỗ trợ (Preset Voices)",
    description="Trả về toàn bộ danh sách các giọng đọc tiếng Việt sẵn có, giới tính, phong cách và giọng mặc định.",
    response_model=VoicesResponse
)
async def list_voices():
    presets = getattr(vieneu, "_preset_voices", {})
    default_v = getattr(vieneu, "_default_voice", "Minh Quân")
    
    voices_list = []
    for name, v in presets.items():
        desc = v.get("description", "")
        gender = v.get("gender", "")
        label = f"{name} ({desc})" if desc else name
        voices_list.append(VoiceItem(
            id=name,
            label=label,
            gender=gender,
            description=desc
        ))
    
    return VoicesResponse(
        default_voice=default_v,
        total=len(voices_list),
        voices=voices_list
    )


def main():
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "18001"))
    print(f"Mo http://localhost:{port} (host={host}) de test VieNeu v3 Turbo streaming (CPU)")
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
