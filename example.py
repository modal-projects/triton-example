"""
Example Triton client for the Modal Triton server.

After deploying:
    modal deploy triton_server.py

Run:
    python example.py --prompt "hello there"
"""

import argparse
import json
import os
import time
import urllib.request
from typing import Any

import modal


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
        headers={
            "Content-Type": "application/json",
            # The server requires a Modal proxy token, created with:
            #   modal workspace proxy-tokens create
            "Modal-Key": os.environ["MODAL_PROXY_TOKEN_ID"],
            "Modal-Secret": os.environ["MODAL_PROXY_TOKEN_SECRET"],
        },
        method="POST",
    )
    with urllib.request.urlopen(req) as r:
        return json.loads(r.read().decode("utf-8"))


def reshape_embedding(response: dict[str, Any]) -> list[list[float]]:
    output = response["outputs"][0]
    data: list[float] = output["data"]
    dim: int = output["shape"][-1]
    return [data[i : i + dim] for i in range(0, len(data), dim)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Query Modal-hosted Triton server.")
    parser.add_argument(
        "--prompt",
        type=str,
        default="Triton on Modal!",
        help="Input text to embed.",
    )
    args = parser.parse_args()

    # Connect to deployed server
    server = modal.Server.from_name("triton-embedding", "TritonServer")
    triton_url = server.get_url()

    print(f"Sending request to {triton_url=}")
    start = time.perf_counter()
    payload = build_payload(args.prompt)
    response = triton_infer(triton_url, "gte-embedding", payload)
    embedding = reshape_embedding(response)

    dim = len(embedding[0]) if embedding else 0
    print(f"elapsed = {time.perf_counter() - start:.3f}s")
    print(f"embedding dim = {dim}")
    print(f"embeddings[0][:8] = {embedding[0][:8]}")


if __name__ == "__main__":
    main()
