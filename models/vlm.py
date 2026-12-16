import atexit
import base64
import json
import subprocess
import threading
import time
import urllib.error
import urllib.request

import cv2

from config import (
    LLAMA_SERVER,
    VLM_CONTEXT,
    VLM_GPU_LAYERS,
    VLM_IMAGE_WIDTH,
    VLM_LOG_FILE,
    VLM_MAX_TOKENS,
    VLM_MMPROJ,
    VLM_MODEL,
    VLM_PORT,
    VLM_REQUEST_TIMEOUT,
    VLM_STARTUP_TIMEOUT,
)


class VisionLLM:
    def __init__(self):
        for path in (VLM_MODEL, VLM_MMPROJ):
            if not path.exists():
                raise FileNotFoundError(f"Missing model file: {path} (see 'Model Setup' in README.md)")

        self.base_url = f"http://127.0.0.1:{VLM_PORT}"
        self.scene_text = "Analyzing scene..."
        self.busy = False

        print(f"Starting llama-server: {LLAMA_SERVER}")
        VLM_LOG_FILE.parent.mkdir(exist_ok=True)
        self.log_file = open(VLM_LOG_FILE, "w")
        self.server_process = subprocess.Popen(
            [
                LLAMA_SERVER,
                "-m", str(VLM_MODEL),
                "--mmproj", str(VLM_MMPROJ),
                "-ngl", str(VLM_GPU_LAYERS),
                "-c", str(VLM_CONTEXT),
                "--host", "127.0.0.1",
                "--port", str(VLM_PORT),
            ],
            stdout=self.log_file,
            stderr=subprocess.STDOUT,
        )
        atexit.register(self.close)

        self._wait_until_ready()
        print("Vision LLM loaded successfully")

    def _wait_until_ready(self):
        # /health returns 503 while the model loads and 200 once it can serve requests
        deadline = time.time() + VLM_STARTUP_TIMEOUT
        while time.time() < deadline:
            if self.server_process.poll() is not None:
                raise RuntimeError(
                    f"llama-server exited with code {self.server_process.returncode}; see {VLM_LOG_FILE}"
                )
            try:
                with urllib.request.urlopen(f"{self.base_url}/health", timeout=2) as response:
                    if response.status == 200:
                        return
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                pass
            time.sleep(0.5)

        self.close()
        raise TimeoutError(f"llama-server not ready after {VLM_STARTUP_TIMEOUT}s; see {VLM_LOG_FILE}")

    def close(self):
        if self.server_process.poll() is None:
            self.server_process.terminate()
            try:
                self.server_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.server_process.kill()
        self.log_file.close()

    def _run_vlm(self, frame, labels):
        try:
            # Downscale: a 1280x720 frame costs ~4x the image tokens of 640x360
            height, width = frame.shape[:2]
            if width > VLM_IMAGE_WIDTH:
                new_size = (VLM_IMAGE_WIDTH, int(height * VLM_IMAGE_WIDTH / width))
                frame = cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)

            _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            b64_str = base64.b64encode(buffer).decode('utf-8')

            prompt = f"Objects detected: {', '.join(labels)}. Describe the scene briefly in one short sentence."

            payload = {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": prompt},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64_str}"}}
                        ]
                    }
                ],
                "max_tokens": VLM_MAX_TOKENS,
            }

            req = urllib.request.Request(
                f"{self.base_url}/v1/chat/completions",
                data=json.dumps(payload).encode('utf-8'),
                headers={"Content-Type": "application/json"}
            )

            with urllib.request.urlopen(req, timeout=VLM_REQUEST_TIMEOUT) as response:
                res_data = json.loads(response.read().decode('utf-8'))
                text = res_data["choices"][0]["message"]["content"]
                if text:
                    self.scene_text = text.strip()

        except Exception as e:
            print("VLM ERROR:", e)

        finally:
            self.busy = False

    def describe_scene(self, frame, labels):
        if not self.busy:
            self.busy = True  # set before starting so two requests can't overlap
            thread = threading.Thread(
                target=self._run_vlm,
                args=(frame.copy(), labels.copy()),
                daemon=True,
            )
            thread.start()
        return self.scene_text
