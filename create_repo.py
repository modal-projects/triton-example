import modal
import urllib.request
from pathlib import Path

app = modal.App("kokoro-onnx-repo-builder")

repo_vol = modal.Volume.from_name("kokoro-onnx-repo", create_if_missing=True)

image = modal.Image.debian_slim(python_version="3.10")

HF_BASE = "https://huggingface.co/onnx-community/Kokoro-82M-v1.0-ONNX/resolve/main"
MODEL_URL = f"{HF_BASE}/onnx/model.onnx"

# Available voices from the model
VOICES = [
    "af_heart", "af_alloy", "af_aoede", "af_bella", "af_jessica", "af_kore",
    "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky",
    "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael",
    "am_onyx", "am_puck", "am_santa",
    "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
    "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
]


@app.function(
    image=image,
    volumes={"/mnt/kokoro": repo_vol},
    timeout=30 * 60,
)
def build_repo():
    # Download ONNX model
    model_dir = Path("/mnt/kokoro/kokoro-onnx/1")
    model_dir.mkdir(parents=True, exist_ok=True)
    
    model_path = model_dir / "model.onnx"
    print(f"Downloading model to {model_path}...")
    urllib.request.urlretrieve(MODEL_URL, model_path)
    print("✅ Model download complete!")
    
    # Download voice files
    voices_dir = Path("/mnt/kokoro/voices")
    voices_dir.mkdir(parents=True, exist_ok=True)
    
    for voice in VOICES:
        voice_url = f"{HF_BASE}/voices/{voice}.bin"
        voice_path = voices_dir / f"{voice}.bin"
        print(f"Downloading voice: {voice}...")
        urllib.request.urlretrieve(voice_url, voice_path)
    
    print(f"✅ Downloaded {len(VOICES)} voices!")
    
    repo_vol.commit()