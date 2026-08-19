"""
Test script to send concurrent requests to Kokoro TTS via WebSocket or gRPC.
Spawns NUM_PARALLEL Modal containers, each making NUM_REQUESTS serial requests.

Client-side processing:
- Tokenization (text → phonemes → tokens) using misaki
- Post-processing (silence trimming, int16 conversion)

Usage:
    modal run test_concurrent.py --parallel 4 --requests 10 --mode ws
    modal run test_concurrent.py --parallel 4 --requests 10 --mode grpc
"""

import json
import time
import modal

app = modal.App("kokoro-tts-load-test")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("websockets", "misaki[en]", "numpy", "tritonclient[grpc]")
    .run_commands("python -m spacy download en_core_web_sm")
)

# Update these with your actual endpoints (from server logs)
WEBSOCKET_URL = "wss://ta-01kft07ghskw9p8bqp7xrcpq9j-8080. wo-umpo5offj580i6fleajnmsqj8.w.modal.host/ws"
# gRPC uses unencrypted TCP tunnel - format is host:port from server logs
GRPC_URL = "r449.modal.host:46299"  # Update with actual host:port from server logs

DEFAULT_VOICE = "af_heart"
SAMPLE_RATE = 24000

# Test phrases
TEST_PHRASES = [
    "Hello, this is a test of the Kokoro text to speech system.",
    "The quick brown fox jumps over the lazy dog.",
    "Life is like a box of chocolates, you never know what you're gonna get.",
    "To be or not to be, that is the question.",
]

# Phoneme to token ID mapping
VOCAB = {
    "": 0, " ": 1, "!": 2, '"': 3, "#": 4, "$": 5, "%": 6, "&": 7, "'": 8,
    "(": 9, ")": 10, "*": 11, "+": 12, ",": 13, "-": 14, ".": 15, "/": 16,
    "0": 17, "1": 18, "2": 19, "3": 20, "4": 21, "5": 22, "6": 23, "7": 24,
    "8": 25, "9": 26, ":": 27, ";": 28, "<": 29, "=": 30, ">": 31, "?": 32,
    "@": 33, "A": 34, "B": 35, "C": 36, "D": 37, "E": 38, "F": 39, "G": 40,
    "H": 41, "I": 42, "J": 43, "K": 44, "L": 45, "M": 46, "N": 47, "O": 48,
    "P": 49, "Q": 50, "R": 51, "S": 52, "T": 53, "U": 54, "V": 55, "W": 56,
    "X": 57, "Y": 58, "Z": 59, "[": 60, "\\": 61, "]": 62, "^": 63, "_": 64,
    "`": 65, "a": 66, "b": 67, "c": 68, "d": 69, "e": 70, "f": 71, "g": 72,
    "h": 73, "i": 74, "j": 75, "k": 76, "l": 77, "m": 78, "n": 79, "o": 80,
    "p": 81, "q": 82, "r": 83, "s": 84, "t": 85, "u": 86, "v": 87, "w": 88,
    "x": 89, "y": 90, "z": 91, "{": 92, "|": 93, "}": 94, "~": 95, "¡": 96,
    "¢": 97, "§": 98, "¨": 99, "©": 100, "ª": 101, "«": 102, "¬": 103,
    "®": 104, "°": 105, "±": 106, "²": 107, "³": 108, "´": 109, "µ": 110,
    "¶": 111, "·": 112, "¸": 113, "¹": 114, "º": 115, "»": 116, "¼": 117,
    "½": 118, "¾": 119, "¿": 120, "À": 121, "Á": 122, "Â": 123, "Ã": 124,
    "Ä": 125, "Å": 126, "Æ": 127, "Ç": 128, "È": 129, "É": 130, "Ê": 131,
    "Ë": 132, "Ì": 133, "Í": 134, "Î": 135, "Ï": 136, "Ð": 137, "Ñ": 138,
    "Ò": 139, "Ó": 140, "Ô": 141, "Õ": 142, "Ö": 143, "×": 144, "Ø": 145,
    "Ù": 146, "Ú": 147, "Û": 148, "Ü": 149, "Ý": 150, "Þ": 151, "ß": 152,
    "à": 153, "á": 154, "â": 155, "ã": 156, "ä": 157, "å": 158, "æ": 159,
    "ç": 160, "è": 161, "é": 162, "ê": 163, "ë": 164
}


def get_tokenizer_and_postprocessor():
    """Return tokenization and post-processing functions."""
    import numpy as np
    from misaki import en

    g2p = en.G2P(trf=False, british=False)

    def text_to_tokens(text: str) -> list[int]:
        """Convert text to phonemes, then to token IDs with padding."""
        phonemes, _ = g2p(text)
        tokens = [VOCAB.get(p, 0) for p in phonemes]
        if len(tokens) > 510:
            tokens = tokens[:510]
        return [0] + tokens + [0]

    def detect_leading_silence(audio: np.ndarray) -> int:
        """Detect leading silence, return sample index where speech starts."""
        chunk_samples = int(SAMPLE_RATE * 10 / 1000)
        rms_threshold = 10 ** (-50.0 / 20)
        trim_samples = 0
        while trim_samples + chunk_samples <= len(audio):
            chunk = audio[trim_samples:trim_samples + chunk_samples]
            rms = np.sqrt(np.mean(chunk ** 2))
            if rms >= rms_threshold:
                return max(0, trim_samples - chunk_samples)
            trim_samples += chunk_samples
        return 0

    def process_audio(audio_bytes: bytes) -> bytes:
        """Post-process: trim silence, convert to int16 PCM."""
        audio = np.frombuffer(audio_bytes, dtype=np.float32)
        trim_idx = detect_leading_silence(audio)
        audio = audio[trim_idx:]
        audio = np.clip(audio, -1.0, 1.0) * 32767
        return audio.astype(np.int16).tobytes()

    return text_to_tokens, process_audio


@app.function(image=image, timeout=600, region='us-east')
async def run_serial_requests_ws(worker_id: int, num_requests: int) -> list[dict]:
    """
    WebSocket mode: Open one connection and send multiple prompts serially.
    """
    import websockets

    text_to_tokens, process_audio = get_tokenizer_and_postprocessor()
    results = []

    try:
        async with websockets.connect(WEBSOCKET_URL, close_timeout=10) as ws:
            print(f"Worker {worker_id}: Connected to WebSocket")

            for i in range(num_requests):
                text = TEST_PHRASES[i % len(TEST_PHRASES)]
                input_ids = text_to_tokens(text)

                prompt_msg = json.dumps({
                    "type": "prompt",
                    "input_ids": input_ids,
                    "voice": DEFAULT_VOICE,
                })

                start = time.perf_counter()
                try:
                    await ws.send(prompt_msg)
                    response = await ws.recv()
                    
                    if isinstance(response, bytes):
                        audio_bytes = process_audio(response)
                        elapsed = time.perf_counter() - start
                        results.append({
                            "worker_id": worker_id,
                            "request_id": i,
                            "success": True,
                            "elapsed": elapsed,
                            "audio_bytes": len(audio_bytes),
                        })
                    else:
                        elapsed = time.perf_counter() - start
                        results.append({
                            "worker_id": worker_id,
                            "request_id": i,
                            "success": False,
                            "elapsed": elapsed,
                            "error": f"Unexpected response: {response[:100]}",
                        })

                except Exception as e:
                    elapsed = time.perf_counter() - start
                    results.append({
                        "worker_id": worker_id,
                        "request_id": i,
                        "success": False,
                        "elapsed": elapsed,
                        "error": str(e),
                    })

    except Exception as e:
        print(f"Worker {worker_id}: Connection error: {e}")
        for i in range(len(results), num_requests):
            results.append({
                "worker_id": worker_id,
                "request_id": i,
                "success": False,
                "elapsed": 0,
                "error": f"Connection error: {e}",
            })

    return results


@app.function(image=image, timeout=600, region='us-east')
async def run_serial_requests_grpc(worker_id: int, num_requests: int) -> list[dict]:
    """
    gRPC mode: Call Triton directly via gRPC.
    """
    import numpy as np
    import tritonclient.grpc.aio as grpcclient

    text_to_tokens, process_audio = get_tokenizer_and_postprocessor()
    results = []

    try:
        # Using unencrypted TCP tunnel - no SSL needed
        triton_client = grpcclient.InferenceServerClient(
            url=GRPC_URL,
            ssl=False,
        )
        
        print(f"Worker {worker_id}: Connected to gRPC")

        for i in range(num_requests):
            text = TEST_PHRASES[i % len(TEST_PHRASES)]
            input_ids = text_to_tokens(text)

            start = time.perf_counter()
            try:
                # Build gRPC request with batch dimension [1, seq_len]
                input_ids_np = np.array(input_ids, dtype=np.int64).reshape(1, -1)
                ids_input = grpcclient.InferInput("input_ids", list(input_ids_np.shape), "INT64")
                ids_input.set_data_from_numpy(input_ids_np)

                voice_input = grpcclient.InferInput("voice", [1, 1], "BYTES")
                voice_input.set_data_from_numpy(np.array([[DEFAULT_VOICE]], dtype=object))

                audio_output = grpcclient.InferRequestedOutput("audio")

                result = await triton_client.infer(
                    model_name="kokoro-tts",
                    inputs=[ids_input, voice_input],
                    outputs=[audio_output],
                )

                # Get raw float32 audio and post-process
                audio_float32 = result.as_numpy("audio")
                audio_bytes = process_audio(audio_float32.tobytes())
                elapsed = time.perf_counter() - start

                results.append({
                    "worker_id": worker_id,
                    "request_id": i,
                    "success": True,
                    "elapsed": elapsed,
                    "audio_bytes": len(audio_bytes),
                })

            except Exception as e:
                elapsed = time.perf_counter() - start
                results.append({
                    "worker_id": worker_id,
                    "request_id": i,
                    "success": False,
                    "elapsed": elapsed,
                    "error": str(e),
                })

    except Exception as e:
        print(f"Worker {worker_id}: Connection error: {e}")
        for i in range(len(results), num_requests):
            results.append({
                "worker_id": worker_id,
                "request_id": i,
                "success": False,
                "elapsed": 0,
                "error": f"Connection error: {e}",
            })

    return results


@app.local_entrypoint()
def main(parallel: int = 4, requests: int = 10, mode: str = "ws"):
    """
    Spawn NUM_PARALLEL containers, each making NUM_REQUESTS serial requests.
    
    Args:
        parallel: Number of parallel workers
        requests: Requests per worker
        mode: "ws" for WebSocket, "grpc" for direct gRPC
    """
    if mode not in ("ws", "grpc"):
        print(f"❌ Invalid mode: {mode}. Use 'ws' or 'grpc'")
        return

    url = WEBSOCKET_URL if mode == "ws" else GRPC_URL
    run_func = run_serial_requests_ws if mode == "ws" else run_serial_requests_grpc

    print(f"🎤 Kokoro TTS Load Test ({mode.upper()} mode)")
    print(f"   URL: {url}")
    print(f"   Parallel workers: {parallel}")
    print(f"   Requests per worker: {requests}")
    print(f"   Total requests: {parallel * requests}")
    print()

    total_start = time.perf_counter()

    # Spawn parallel workers
    worker_args = [(i, requests) for i in range(parallel)]
    all_results = []

    for result_batch in run_func.starmap(worker_args):
        all_results.extend(result_batch)

    total_elapsed = time.perf_counter() - total_start

    # Summary
    total_requests = len(all_results)
    successes = [r for r in all_results if r["success"]]
    failures = [r for r in all_results if not r["success"]]

    print()
    print("=" * 60)
    print(f"📊 Summary ({mode.upper()} mode)")
    print(f"   Total wall time: {total_elapsed:.2f}s")
    print(f"   Total requests: {total_requests}")
    print(f"   Successful: {len(successes)} ({100*len(successes)/total_requests:.1f}%)")
    print(f"   Failed: {len(failures)}")
    print(f"   Throughput: {len(successes)/total_elapsed:.2f} requests/sec")

    if successes:
        times = [r["elapsed"] for r in successes]
        audio_sizes = [r["audio_bytes"] for r in successes]
        print(f"   Latency: min={min(times):.2f}s, max={max(times):.2f}s, avg={sum(times)/len(times):.2f}s")
        print(f"   Audio size: min={min(audio_sizes)//1024}KB, max={max(audio_sizes)//1024}KB, avg={sum(audio_sizes)//len(audio_sizes)//1024}KB")

        # Per-worker stats
        print()
        print("📈 Per-worker stats:")
        for worker_id in range(parallel):
            worker_results = [r for r in successes if r["worker_id"] == worker_id]
            if worker_results:
                worker_times = [r["elapsed"] for r in worker_results]
                print(f"   Worker {worker_id}: {len(worker_results)} ok, avg={sum(worker_times)/len(worker_times):.2f}s")

    if failures:
        print()
        print("❌ Failures:")
        for f in failures[:5]:
            print(f"   Worker {f['worker_id']} req {f['request_id']}: {f.get('error', 'unknown')}")
        if len(failures) > 5:
            print(f"   ... and {len(failures) - 5} more")
