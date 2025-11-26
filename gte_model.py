import json

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel
import triton_python_backend_utils as pb_utils


class TritonPythonModel:
    """
    Triton Python-backend model:
      input:  "text"  (TYPE_STRING, shape [batch])
      output: "prompt_embedding" (TYPE_FP32, shape [batch, hidden])

    Owns both
        tokenizer (which can't be traed) and
        embedding model (which could use TRT/Onnx/etc. backend)
    """

    def initialize(self, args):
        """
        Triton's version of __init__
        """
        # args["model_config"] is a JSON string
        model_config = json.loads(args["model_config"])
        params = model_config.get("parameters", {})

        def _get_param(name: str, default: str | None = None) -> str | None:
            """
            This is a helper for reading Triton's config.pbtext,
                which is passed here on init .
            """
            v = params.get(name, {}).get("string_value")
            return v if v is not None else default

        self.model_name = _get_param("hf_model_name")
        self.revision = _get_param("hf_revision", None)
        self.max_seq_len = int(_get_param("max_seq_len", "512"))

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        # Models
        self.tok = AutoTokenizer.from_pretrained(
            self.model_name,
            revision=self.revision,
            use_fast=True,
        )
        self.model = AutoModel.from_pretrained(
            self.model_name,
            revision=self.revision,
            trust_remote_code=True,
        ).to(self.device)
        self.model.eval()

    def execute(self, requests):
        """
        Triton's version of 'forward'
        """
        responses = []
        for req in requests:
            text_tensor = pb_utils.get_input_tensor_by_name(req, "text")
            raw = text_tensor.as_numpy().reshape(-1).tolist()

            # Bytes to text
            texts = [
                x.decode("utf-8") if isinstance(x, (bytes, bytearray)) else str(x)
                for x in raw
            ]
            # Tokenization
            enc = self.tok(
                texts,
                padding="max_length",
                truncation=True,
                max_length=self.max_seq_len,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}
            # Embedding
            with torch.no_grad():
                out = self.model(**enc)
                emb = out.last_hidden_state[:, 0]  # CLS token
                emb = F.normalize(emb, p=2, dim=1)

            emb_np = emb.cpu().numpy().astype("float32")
            responses.append(
                pb_utils.InferenceResponse(
                    [pb_utils.Tensor("prompt_embedding", emb_np)]
                )
            )

        return responses
