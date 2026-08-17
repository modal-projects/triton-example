import json
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

# Path specification for HF and Triton caches
VOL_MNT: Path = Path("/mnt/cache")
HF_HOME: Path = VOL_MNT / "cache"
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
)


@app.server(
    gpu="a10g",
    port=8000,
    # Allow Triton up to 5 minutes to start serving on container start.
    startup_timeout=5 * 60,
    # Concurrent requests a single Triton server can handle.
    # Modal will scale containers using this.
    target_concurrency=1_000,
    # Accept public traffic without a Modal proxy auth token.
    unauthenticated=True,
    # Snapshot this container, GPU memory included, once Triton is warm.
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
)
class TritonServer:
    @modal.enter(snap=True)
    def _start_triton(self):
        # 1) Start Triton server as a background process
        # Default ports: HTTP=8000, gRPC=8001, metrics=8002.
        self.triton_proc = subprocess.Popen(
            [
                "tritonserver",
                f"--model-repository={MODEL_REPO_PATH}",
                "--exit-on-error=true",
                # Triton polls the GPU for metrics from a background thread, and that
                # does not survive being checkpointed: with GPU metrics on, snapshot
                # creation fails and the container is restarted, repeatedly. The rest
                # of Triton's metrics, on port 8002, are unaffected and stay on.
                "--allow-gpu-metrics=false",
            ]
        )

        # 2) Wait for Triton server to be ready
        self._wait_for_server_ready()

        # 3) Warm up before the snapshot is taken, so that the CUDA contexts, the
        # weights on the GPU and the kernels this request compiles are all in it.
        self._warmup()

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

    @staticmethod
    def _warmup():
        """Run one inference, to move the model onto the GPU and compile its kernels."""
        payload = json.dumps(
            {
                "inputs": [
                    {
                        "name": "text",
                        "datatype": "BYTES",
                        "shape": [1, 1],
                        "data": ["warm up the CUDA kernels"],
                    }
                ],
                "outputs": [{"name": "prompt_embedding"}],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            "http://localhost:8000/v2/models/gte-embedding/infer",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            assert resp.status == 200
        print("Triton warm, ready to snapshot")

    @modal.exit()
    def shutdown_triton_server(self):
        print("Shutting down Triton server...")
        self.triton_proc.terminate()
