import subprocess
import time
import urllib.request
from pathlib import Path

import modal

# Path specification for HF and Triton caches
VOL_MNT: Path = Path("/mnt/cache")
HF_HOME: Path = VOL_MNT / "huggingface"
MODEL_REPO_PATH: Path = Path("/root/models")

# Use a Volume to cache HuggingFace models so we don't download them on
# every container start.
model_volume = modal.Volume.from_name("triton-cache", create_if_missing=True)


# Build a Triton image with our model configuration.
triton_image = (
    modal.Image.from_registry(
        "nvcr.io/nvidia/tritonserver:25.06-py3",
    )
    .entrypoint([])
    .run_commands("ln -sf /usr/bin/python3 /usr/bin/python")
    .uv_pip_install("torch==2.9.1", "transformers==4.57.3")
    .env({"HF_HOME": HF_HOME.as_posix(), "HF_XET_HIGH_PERFORMANCE": "1"})
    .add_local_dir("./models", MODEL_REPO_PATH.as_posix())
)


app = modal.App(
    "triton-embedding",
    image=triton_image,
    volumes={VOL_MNT.as_posix(): model_volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
)


@app.cls(
    cpu=8,
    memory=6 * 1024,
    gpu="a10g",
    timeout=30 * 60,
)
@modal.concurrent(
    # Concurrent requests a single Triton server can handle.
    # Modal will scale containers using this.
    max_inputs=1_000,
)
class TritonServer:
    @modal.enter()
    def _start_triton(self):
        # 1) Start Triton server as a background process
        # Default ports: HTTP=8000, gRPC=8001, metrics=8002.
        self.triton_proc = subprocess.Popen(
            [
                "tritonserver",
                f"--model-repository={MODEL_REPO_PATH}",
                "--exit-on-error=true",
            ]
        )

        # 2) Wait for Triton server to be ready
        self._wait_for_server_ready()

    @staticmethod
    def _wait_for_server_ready():
        url = "http://localhost:8000/v2/health/ready"
        start = time.time()
        while True:
            try:
                with urllib.request.urlopen(url, timeout=1.0) as resp:
                    if resp.status == 200:
                        print("Triton HTTP ready for inference!")
                        return
            except Exception:
                pass

            # Exit after 5 minutes
            if (time.time() - start) > 60 * 5:
                raise RuntimeError("Triton startup timed out")

    # Expose the server running on port 8000 as Modal web endpoint.
    @modal.web_server(
        port=8000,
        label="gte-embeddings",
    )
    def serve(self):
        pass

    @modal.exit()
    def shutdown_triton_server(self):
        print("Shutting down Triton server...")
        self.triton_proc.terminate()
