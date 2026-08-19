import asyncio
import json
from pathlib import Path

import numpy as np
import torch

import triton_python_backend_utils as pb_utils

DEFAULT_VOICE = "af_heart"


class TritonPythonModel:
    """
    Minimal Kokoro TTS Python backend.
    
    Accepts pre-tokenized input_ids from client, loads voice embedding,
    calls ONNX, and returns raw float32 audio.
    
    Client is responsible for:
    - Text → phonemes → tokens (preprocessing)
    - Silence trimming, int16 conversion (post-processing)
    """

    def initialize(self, args):
        self.model_config = json.loads(args["model_config"])
        params = self.model_config.get("parameters", {})
        
        # Path to voice .bin files
        self.voices_path = Path(
            params.get("voices_path", {}).get("string_value", "/mnt/kokoro/voices")
        )
        
        # Cache for loaded voice embeddings
        self.voice_cache = {}
        
        # Pre-load default voice to avoid first-request latency
        self._load_voice(DEFAULT_VOICE)
        
        print(f"✅ Kokoro TTS initialized. Voices path: {self.voices_path}")

    def _load_voice(self, voice_name: str) -> np.ndarray:
        """Load voice style vectors from .bin file."""
        if voice_name in self.voice_cache:
            return self.voice_cache[voice_name]
        
        voice_file = self.voices_path / f"{voice_name}.bin"
        if not voice_file.exists():
            raise ValueError(f"Voice file not found: {voice_file}")
        
        # Shape: (num_positions, 1, 256)
        voices = np.fromfile(voice_file, dtype=np.float32).reshape(-1, 1, 256)
        self.voice_cache[voice_name] = voices
        return voices

    def _parse_request(self, req) -> tuple[np.ndarray, str, np.ndarray]:
        """Parse a single request and return (input_ids, voice, speed)."""
        # Get pre-tokenized input_ids from client
        input_ids_tensor = pb_utils.get_input_tensor_by_name(req, "input_ids")
        input_ids = input_ids_tensor.as_numpy().astype(np.int64)

        # Get optional voice (default: af_heart)
        voice_tensor = pb_utils.get_input_tensor_by_name(req, "voice")
        if voice_tensor is not None:
            voice_arr = voice_tensor.as_numpy().flatten()
            voice = voice_arr[0]
            if isinstance(voice, bytes):
                voice = voice.decode("utf-8")
            voice = str(voice)
        else:
            voice = DEFAULT_VOICE

        # Get optional speed (default: 1.0)
        speed_tensor = pb_utils.get_input_tensor_by_name(req, "speed")
        if speed_tensor is not None:
            speed = speed_tensor.as_numpy().astype(np.float32)
        else:
            speed = np.ones(1, dtype=np.float32)

        return input_ids, voice, speed

    def _prepare_bls_request(
        self, input_ids: np.ndarray, voice: str, speed: np.ndarray
    ):
        """Load voice embedding and create BLS inference request."""
        # Token count (excluding pad tokens) for voice style selection
        # input_ids already has pad tokens from client: [0, tokens..., 0]
        token_count = input_ids.shape[-1] - 2
        
        # Load voice style vector based on token length
        voice_data = self._load_voice(voice)
        style_idx = min(token_count, voice_data.shape[0] - 1)
        ref_s = voice_data[style_idx]  # Shape: (1, 256)

        # Reshape input_ids to [1, seq_len] if needed
        if input_ids.ndim == 1:
            input_ids = input_ids.reshape(1, -1)

        # Create BLS inference request
        return pb_utils.InferenceRequest(
            model_name="kokoro-onnx",
            requested_output_names=["waveform"],
            inputs=[
                pb_utils.Tensor("input_ids", input_ids),
                pb_utils.Tensor("style", ref_s),
                pb_utils.Tensor("speed", speed.reshape(1)),
            ]
        )

    def _process_response(self, inference_response):
        """Process BLS response: GPU->CPU, return raw float32 audio."""
        if inference_response.has_error():
            raise pb_utils.TritonModelException(
                inference_response.error().message()
            )

        # Get audio output (tensor may be on GPU)
        audio_tensor = pb_utils.get_output_tensor_by_name(
            inference_response, "waveform"
        )
        
        # Convert GPU tensor to numpy via dlpack with non-blocking transfer
        if audio_tensor.is_cpu():
            audio = audio_tensor.as_numpy().flatten().astype(np.float32)
        else:
            audio_torch = torch.from_dlpack(audio_tensor.to_dlpack())
            # Use non_blocking=True for async CPU transfer
            audio_cpu = audio_torch.to("cpu", non_blocking=True)
            # Sync before numpy conversion
            torch.cuda.synchronize()
            audio = audio_cpu.numpy().flatten().astype(np.float32)

        # Return raw float32 - client handles post-processing
        out_tensor = pb_utils.Tensor("audio", audio)
        return pb_utils.InferenceResponse([out_tensor])

    async def execute(self, requests):
        """
        Async execute with parallel BLS calls.
        
        Client sends pre-tokenized input_ids.
        We just load voice embeddings and call ONNX.
        """
        # 1. Parse requests and prepare BLS calls
        bls_requests = []
        for req in requests:
            input_ids, voice, speed = self._parse_request(req)
            bls_req = self._prepare_bls_request(input_ids, voice, speed)
            bls_requests.append(bls_req)

        # 2. Fire all BLS calls in parallel using async_exec
        bls_awaitables = [req.async_exec() for req in bls_requests]
        bls_responses = await asyncio.gather(*bls_awaitables)

        # 3. Process responses (GPU->CPU transfer only, no post-processing)
        responses = [self._process_response(resp) for resp in bls_responses]

        return responses

    def finalize(self):
        print("Kokoro TTS model finalized.")
