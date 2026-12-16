import os
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent

# --- Camera ---
# On macOS an iPhone (Continuity Camera) can take index 0; set VISIONSENSE_CAMERA=1 to pick another.
CAMERA_INDEX = int(os.environ.get("VISIONSENSE_CAMERA", 0))
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# --- Object detection (Ultralytics) ---
# Downloaded automatically on first run if missing. yolo26s.pt is more accurate but ~25% slower.
YOLO_MODEL = str(PROJECT_ROOT / "models" / "yolo" / "yolo26n.pt")
YOLO_DEVICE = None  # None = auto: GPU first (cuda, then mps on Apple Silicon), CPU only if no GPU

# --- Vision-language model (llama.cpp llama-server) ---
LLAMA_SERVER = (
    os.environ.get("LLAMA_SERVER")
    or shutil.which("llama-server")
    or str(Path.home() / "llama.cpp" / "build" / "bin" / "llama-server")
)
VLM_MODEL = PROJECT_ROOT / "models" / "qwen_vl" / "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"
VLM_MMPROJ = PROJECT_ROOT / "models" / "qwen_vl" / "mmproj-Qwen2.5-VL-3B-Instruct-f16.gguf"
VLM_PORT = 8080
VLM_GPU_LAYERS = 99         # offload every layer (Metal on macOS, CUDA on Linux)
VLM_CONTEXT = 2048
VLM_IMAGE_WIDTH = 640       # frames are downscaled before sending: fewer image tokens, faster replies
VLM_MAX_TOKENS = 60
VLM_STARTUP_TIMEOUT = 120   # seconds to wait for the model to load
VLM_REQUEST_TIMEOUT = 30    # seconds before a stuck request is abandoned
VLM_LOG_FILE = PROJECT_ROOT / "outputs" / "llama-server.log"

VLM_INTERVAL = 15  # try a new description every N frames (skipped while one is in progress)

WINDOW_NAME = "VisionSense"
