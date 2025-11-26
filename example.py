"""
Example Triton client for the Modal Triton server.

After deploying:
    modal deploy triton_server.py

Run:
    python triton_client.py --prompt "hello there"
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from typing import Any, List

import modal
from triton_server import APP_NAME, CLS_NAME


def build_payload(prompt: str) -> dict[str, Any]:
    """
    Hard codes stuff from our Triton config:
      max_batch_size = 1
      input dims = [-1]
    and converts a text prompt to a Triton payload:
      - datatype BYTES instead of string
      - shape includes batch dim first
    """
    return {
        "inputs": [
            {
                "name": "text",
                "datatype": "BYTES",
                "shape": [1, 1],
                "data": [prompt],
            }
        ],
        "outputs": [{"name": "prompt_embedding"}],
    }


def triton_infer(
    triton_url: str, model_name: str, payload: dict[str, Any]
) -> dict[str, Any]:
    req = urllib.request.Request(
        f"{triton_url}/v2/models/{model_name}/infer",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read().decode("utf-8"))


def reshape_embedding(response: dict[str, Any]) -> List[List[float]]:
    out0 = response["outputs"][0]
    flat: List[float] = out0["data"]
    dim: int = out0["shape"][-1]
    return [flat[i : i + dim] for i in range(0, len(flat), dim)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Query Modal-hosted Triton server.")
    parser.add_argument(
        "--prompt",
        type=str,
        default="Triton on Modal rocks!",
        help="Input text to embed.",
    )
    args = parser.parse_args()

    prompt = args.prompt

    # Connect to deployed class
    server = modal.Cls.from_name(APP_NAME, CLS_NAME)()
    triton_url = server.serve.get_web_url()
    # This call also triggers a container startup
    model_name = server.get_model_name.remote()

    print(f"model_name = {model_name}")
    print(f"triton_url = {triton_url}")

    payload = build_payload(prompt)
    response = triton_infer(triton_url, model_name, payload)
    emb = reshape_embedding(response)

    dim = len(emb[0]) if emb else 0
    print(f"embedding dim = {dim}")
    print("embedding[0][:8] =", emb[0][:8])


if __name__ == "__main__":
    main()
