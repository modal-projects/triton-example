import asyncio
import json
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import modal

MODEL_REPO_PATH: Path = Path("/root/models")
KOKORO_VOL_PATH: Path = Path("/mnt/kokoro")

# Volume containing ONNX model and voice files (built by create_repo.py)
kokoro_volume = modal.Volume.from_name("kokoro-onnx-repo", create_if_missing=True)

# Ports
TRITON_HTTP_PORT = 8000
TRITON_GRPC_PORT = 8001
WEBSOCKET_PORT = 8080

DEFAULT_VOICE = "af_heart"


# Build a Triton image with our model configuration.
triton_image = (
    modal.Image.from_registry(
        "nvcr.io/nvidia/tritonserver:25.06-py3",
    )
    .entrypoint([])
    .run_commands("ln -sf /usr/bin/python3 /usr/bin/python")
    # Install misaki for phoneme conversion (required by kokoro-tts)
    # https://github.com/hexgrad/misaki
    .uv_pip_install(
        # WebSocket endpoint dependencies
        "fastapi[standard]",
        "uvicorn[standard]",
        # Triton gRPC client
        "tritonclient[grpc]",
        "torch",
    )
    .add_local_dir("./models", MODEL_REPO_PATH.as_posix())
)


app = modal.App(
    "triton-kokoro-tts",
    image=triton_image,
    volumes={KOKORO_VOL_PATH.as_posix(): kokoro_volume},
)


@app.cls(
    gpu="L40S",
    timeout=30 * 60,
    min_containers=1,
    cpu=8,
    memory=16 * 1024,
    region='us-east',
)
@modal.concurrent(
    # Concurrent requests a single Triton server can handle.
    # Modal will scale containers using this.
    max_inputs=1_000,
)
class TritonServer:
    @modal.enter()
    def _start_triton(self):
        # 1) Symlink ONNX model from volume to model repository
        onnx_model_dir = MODEL_REPO_PATH / "kokoro-onnx" / "1"
        onnx_model_dir.mkdir(parents=True, exist_ok=True)
        
        src = KOKORO_VOL_PATH / "kokoro-onnx" / "1" / "model.onnx"
        dst = onnx_model_dir / "model.onnx"
        if src.exists() and not dst.exists():
            dst.symlink_to(src)
            print(f"✅ Linked ONNX model: {dst} -> {src}")
        
        # 2) Start Triton server as a background process
        # Default ports: HTTP=8000, gRPC=8001, metrics=8002.
        self.triton_proc = subprocess.Popen(
            [
                "tritonserver",
                f"--model-repository={MODEL_REPO_PATH}",
                "--exit-on-error=true",
            ]
        )

        # 3) Wait for Triton server to be ready
        self._wait_for_server_ready()

        # 4) Start WebSocket server
        self._start_websocket_server()

        # 5) Create tunnels for WebSocket and gRPC endpoints
        self.ws_tunnel_ctx = modal.forward(WEBSOCKET_PORT)
        self.ws_tunnel = self.ws_tunnel_ctx.__enter__()
        self.websocket_url = self.ws_tunnel.url.replace("https://", "wss://") + "/ws"
        print(f"🔌 WebSocket URL: {self.websocket_url}")

        # gRPC tunnel - use unencrypted TCP for direct gRPC access
        # This avoids TLS/ALPN issues with Modal's HTTPS tunnels
        self.grpc_tunnel_ctx = modal.forward(TRITON_GRPC_PORT, unencrypted=True)
        self.grpc_tunnel = self.grpc_tunnel_ctx.__enter__()
        # tcp_socket returns (host, port) tuple
        grpc_host, grpc_port = self.grpc_tunnel.tcp_socket
        print(f"🔌 gRPC URL: {grpc_host}:{grpc_port}")

    @staticmethod
    def _wait_for_server_ready():
        url = f"http://localhost:{TRITON_HTTP_PORT}/v2/health/ready"
        start = time.time()
        while True:
            try:
                with urllib.request.urlopen(url, timeout=1.0) as resp:
                    if resp.status == 200:
                        print("✅ Triton HTTP ready for inference!")
                        return
            except Exception:
                pass

            # Exit after 5 minutes
            if (time.time() - start) > 60 * 5:
                raise RuntimeError("Triton startup timed out")

    def _start_websocket_server(self):
        """
        Start FastAPI/uvicorn WebSocket server in background thread.
        
        Client sends pre-tokenized input_ids, receives raw float32 audio.
        Client handles tokenization (misaki) and post-processing (silence trim, int16).
        """
        from fastapi import FastAPI, WebSocket, WebSocketDisconnect
        from starlette.websockets import WebSocketState
        import numpy as np
        import uvicorn
        import tritonclient.grpc.aio as grpcclient

        self.webapp = FastAPI()
        grpc_url = f"localhost:{TRITON_GRPC_PORT}"

        @self.webapp.websocket("/ws")
        async def websocket_endpoint(ws: WebSocket):
            prompt_queue: asyncio.Queue = asyncio.Queue()
            audio_queue: asyncio.Queue = asyncio.Queue()

            async def recv_loop(ws: WebSocket, prompt_queue: asyncio.Queue):
                """Receive pre-tokenized prompts from client."""
                while True:
                    msg = await ws.receive_text()
                    try:
                        data = json.loads(msg)
                        if data.get("type") == "prompt":
                            input_ids = data.get("input_ids", [])
                            print(f"📝 Received {len(input_ids)} tokens")
                            await prompt_queue.put({
                                "input_ids": np.array(input_ids, dtype=np.int64),
                                "voice": data.get("voice", DEFAULT_VOICE),
                            })
                    except Exception as e:
                        print(f"Error parsing message: {e}")
                        continue

            async def inference_loop(prompt_queue: asyncio.Queue, audio_queue: asyncio.Queue):
                """Send tokens to Triton, receive raw float32 audio."""
                triton_client = grpcclient.InferenceServerClient(url=grpc_url)

                while True:
                    try:
                        prompt_msg = await prompt_queue.get()
                        input_ids = prompt_msg["input_ids"]
                        voice = prompt_msg["voice"]

                        start_time = time.perf_counter()

                        # Send pre-tokenized input_ids with batch dimension [1, seq_len]
                        input_ids_2d = input_ids.reshape(1, -1)
                        ids_input = grpcclient.InferInput("input_ids", list(input_ids_2d.shape), "INT64")
                        ids_input.set_data_from_numpy(input_ids_2d)

                        # Voice with batch dimension [1, 1]
                        voice_input = grpcclient.InferInput("voice", [1, 1], "BYTES")
                        voice_input.set_data_from_numpy(np.array([[voice]], dtype=object))

                        audio_output = grpcclient.InferRequestedOutput("audio")

                        result = await triton_client.infer(
                            model_name="kokoro-tts",
                            inputs=[ids_input, voice_input],
                            outputs=[audio_output],
                        )

                        # Return raw float32 audio - client does post-processing
                        audio_float32 = result.as_numpy("audio")
                        audio_bytes = audio_float32.tobytes()

                        await audio_queue.put(audio_bytes)
                        elapsed = time.perf_counter() - start_time
                        print(f"🎵 Generated {len(audio_bytes)} bytes in {elapsed:.3f}s")

                    except Exception as e:
                        print(f"Inference error: {e}")
                        continue

            async def send_loop(audio_queue: asyncio.Queue, ws: WebSocket):
                """Send raw float32 audio to client."""
                while True:
                    audio = await audio_queue.get()
                    await ws.send_bytes(audio)
                    print(f"📤 Sent {len(audio)} bytes")

            await ws.accept()
            print("🔌 WebSocket connected")

            tasks = []
            try:
                tasks = [
                    asyncio.create_task(recv_loop(ws, prompt_queue)),
                    asyncio.create_task(inference_loop(prompt_queue, audio_queue)),
                    asyncio.create_task(send_loop(audio_queue, ws)),
                ]
                await asyncio.gather(*tasks)
            except WebSocketDisconnect:
                print("🔌 WebSocket disconnected")
            except Exception as e:
                print(f"WebSocket error: {e}")
            finally:
                if ws.application_state is WebSocketState.CONNECTED:
                    await ws.close(code=1011)
                for task in tasks:
                    if not task.done():
                        task.cancel()
                        try:
                            await task
                        except asyncio.CancelledError:
                            pass

        def run_server():
            uvicorn.run(self.webapp, host="0.0.0.0", port=WEBSOCKET_PORT, log_level="warning")

        self.server_thread = threading.Thread(target=run_server, daemon=True)
        self.server_thread.start()
        print(f"✅ WebSocket server started on port {WEBSOCKET_PORT}")

    @modal.exit()
    def shutdown_triton_server(self):
        print("Shutting down Triton server...")
        if self.ws_tunnel_ctx:
            self.ws_tunnel_ctx.__exit__(None, None, None)
        if self.grpc_tunnel_ctx:
            self.grpc_tunnel_ctx.__exit__(None, None, None)
        self.triton_proc.terminate()
