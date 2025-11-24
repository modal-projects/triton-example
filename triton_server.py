"""
Deploy a Triton server in Modal and interact with it using HTTP.

1. deploy using `modal deploy triton_server.py`
2. query API endpoint

"""

import json
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

# GPU Config
GPU_TYPE = "H100"

# Modal storage
model_volume = modal.Volume.from_name("triton-cache", create_if_missing=True)

# Path specification for HF and Triton caches
VOL_MNT = Path("/data")
HF_HOME = VOL_MNT / "huggingface"
MODEL_REPO = VOL_MNT / "triton_repo" / GPU_TYPE

# # Image
triton_image = (
    modal.Image.from_registry(
        "nvcr.io/nvidia/tritonserver:25.06-py3",
        add_python="3.12",
    )
    # This stuff is used to build the Triton Model repo.
    .uv_pip_install(
        "torch",
        "transformers",
        "pillow",
        "tritonclient[all]",
        "tqdm",
        "hf_transfer",
        "tensorrt",
        "onnx",
        "onnxscript",
        "pynvml",
        "fastapi",
        "ftfy",
        "hf-xet",
    )
    .env({"HF_HOME": HF_HOME.as_posix(), "HF_XET_HIGH_PERFORMANCE": "1"})
    .entrypoint([])
    .add_local_python_source("gte_repo_helper")
)

# Cache imports in the image
with triton_image.imports():
    import urllib.request

    from tqdm import tqdm

    from gte_repo_helper import build_default_triton_gte_repo


app = modal.App(
    "triton-embedding",
    image=triton_image,
    volumes={VOL_MNT.as_posix(): model_volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)


@app.cls(
    cpu=8,
    memory=6 * 1024,
    gpu=GPU_TYPE,
    timeout=30 * 60,
)
@modal.concurrent(max_inputs=1000)
class TritonServer:
    @modal.enter()
    def _start_triton(self):
        # 1) Build (or reuse) the Triton repo
        self.triton_model_name = build_default_triton_gte_repo(
            model_volume=model_volume,
            repo_path=MODEL_REPO,
            GPU=GPU_TYPE,
        )

        # 2) Start Triton server
        # Default ports: HTTP=8000, gRPC=8001, metrics=8002.
        self.triton_proc = subprocess.Popen(
            [
                "tritonserver",
                f"--model-repository={MODEL_REPO}",
                "--exit-on-error=true",
                "--model-control-mode=none",
            ]
        )

        # 3) Wait for HTTP health endpoint to be ready
        self._wait_for_http_ready()

    def _wait_for_http_ready(self, minutes_wait: float = 5.0):
        """Poll Triton's HTTP health endpoint until it's ready."""
        url = "http://localhost:8000/v2/health/ready"
        check_rate_hz = 2
        n_iter = int(minutes_wait * 60 * check_rate_hz)

        for _ in tqdm(
            range(n_iter),
            total=n_iter,
            desc="[Modal App]: Waiting for Triton HTTP heartbeat",
        ):
            try:
                with urllib.request.urlopen(url, timeout=1.0) as resp:
                    if resp.status == 200:
                        print("Triton HTTP ready for inference!")
                        return
            except Exception:
                pass
            time.sleep(1 / check_rate_hz)

        raise RuntimeError("Triton failed to become HTTP-ready")

    @modal.method()
    def get_model_name(self):
        return self.triton_model_name

    @modal.web_server(
        port=8000,
        label="gte-embeddings",
    )
    def serve(self):
        """
        Port-forward Triton's HTTP API.

        (server started in _start_triton once per container)
        """
        pass

    @modal.exit()
    def _cleanup(self):
        """Terminate Triton on shutdown."""
        print("Shutting down Triton server...")
        if hasattr(self, "triton_proc"):
            self.triton_proc.terminate()
