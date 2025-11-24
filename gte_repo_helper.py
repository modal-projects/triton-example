"""
Triton repo builder for GTE text embeddings

This module exports a simple encoder wrapper to ONNX (or TRT engine) with INT32
inputs for `input_ids` and `attention_mask`, plus an FP32, L2-normalized output
embedding. It writes artifacts and a matching `config.pbtxt` into a Triton model
repository so the server can load the model directly.
"""

import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import modal
import torch
import torch.nn.functional as F
from torch.jit import annotate
from torch.onnx import export as onnx_export
from transformers import AutoModel, AutoTokenizer


@dataclass(frozen=True)
class GTEBuildConfig:
    model_name: str = "Alibaba-NLP/gte-large-en-v1.5"
    revision: str = "104333d6af6f97649377c2afbde10a7704870c7b"
    backend: str = "tensorrt"
    max_seq_len: int = 512
    max_batch_size: int = 1
    force_rebuild: bool = False
    version: str = "1"


# Canonical Triton I/O names
@dataclass
class GTEConfig:
    prompt_id_in: str = "prompt_id_input"
    prompt_attn_in: str = "prompt_attn_input"
    prompt_out: str = "prompt_embedding"
    out_shape: int = 1024


def build_default_triton_gte_repo(
    model_volume: modal.Volume,
    repo_path: str | Path,
    GPU: str,
    n_instances: int = 1,
    cfg: GTEBuildConfig = GTEBuildConfig(),
) -> str:
    """
    Convenience wrapper around build_triton_gte_repo using GTEBuildConfig defaults.
    Only requires env-specific args.
    """
    return build_triton_gte_repo(
        model_name=cfg.model_name,
        revision=cfg.revision,
        model_volume=model_volume,
        max_batch_size=cfg.max_batch_size,
        max_seq_len=cfg.max_seq_len,
        backend=cfg.backend,
        repo_path=str(repo_path),
        GPU=GPU,
        version=cfg.version,
        force_rebuild=cfg.force_rebuild,
        n_instances=n_instances,
    )


# This helps automate building the GTE embedder repo/cache from Triton
def build_triton_gte_repo(
    model_name: str,
    revision: str,
    model_volume: modal.Volume,
    max_batch_size: int,
    max_seq_len: int,
    backend: str,
    repo_path: str,
    GPU: str,
    version: str = "1",
    force_rebuild: bool = False,
    n_instances: int = 1,
):
    """Create (or reuse) a Triton repo for a GTE text embedder.

    Args:
        model_name: Hugging Face repo id of the GTE checkpoint.
        revision: Exact git revision (sha/tag) to ensure deterministic builds.
        model_volume: Modal volume where artifacts are stored.
        max_batch_size: Maximum batch size supported by the artifact.
        max_seq_len: Maximum token length; longer inputs will be truncated.
        backend: 'onnxruntime' or 'tensorrt'.
        repo_path: Root of the Triton model repository on disk.
        version: Triton version subdir (e.g., "1").
        force_rebuild: If True, delete any existing ONNX/PLAN and rebuild.
        n_instances: Number of Triton instances to configure per GPU.

    Returns:
        str: Triton model name (e.g., "tensorrt::Alibaba-NLP_gte-large-en-v1.5").

    Raises:
        ValueError: If `backend` is not one of {'onnxruntime', 'tensorrt'}.
        subprocess.CalledProcessError: If `trtexec` fails during TRT build.
    """

    # 0) Set up repo
    gte_repo_name = backend + "_" + GPU + "::" + model_name.replace("/", "_")

    repo_dir = Path(repo_path) / gte_repo_name / version
    repo_dir.mkdir(parents=True, exist_ok=True)

    if backend == "pytorch":
        artifact = repo_dir / "model.pt"
    else:
        onnx_path = repo_dir / "model.onnx"
        plan_path = repo_dir / "model.plan"
        artifact = plan_path if backend == "tensorrt" else onnx_path

        if force_rebuild and onnx_path.exists():
            onnx_path.unlink(missing_ok=True)
        if force_rebuild and plan_path.exists():
            plan_path.unlink(missing_ok=True)

    cfg_file = Path(repo_path) / gte_repo_name / "config.pbtxt"
    if artifact.exists() and cfg_file.exists() and (not force_rebuild):
        print("GTE repo already complete - skipping build.")
        return gte_repo_name

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cuda.sdp_kernel(
        enable_flash=False, enable_mem_efficient=False, enable_math=True
    )
    # 1) Load model/tokenizer
    tok = AutoTokenizer.from_pretrained(
        model_name,
        revision=revision,
        use_fast=True,
    )
    base = AutoModel.from_pretrained(
        model_name,
        revision=revision,
        trust_remote_code=True,
    )  # FP32, CPU
    hidden = base.config.hidden_size

    class GTEEncoder(torch.nn.Module):
        """
        Wrapper around a HF encoder that returns a single normalized vector.

        The forward pass:
        * calls the underlying Transformer with (input_ids, attention_mask),
        * selects the CLS token embedding (index 0) from `last_hidden_state`,
        * L2-normalizes the vector for retrieval use-cases.

        Notes:
            This wrapper intentionally avoids serializing the HF class path by storing
            the base model as a generic `nn.Module` (via `torch.jit.annotate`), which
            keeps TorchScript/ONNX export self-contained.

        Args:
            model: A Hugging Face `AutoModel`-compatible encoder (e.g., GTE).
        """

        def __init__(self, model: torch.nn.Module):
            super().__init__()
            model.eval()

            # Store as a generic nn.Module so TorchScript doesn't serialize the HF remote class path
            self.model = annotate(torch.nn.Module, model)

        @torch.no_grad()
        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor):
            out = self.model(input_ids=input_ids, attention_mask=attention_mask)
            embeddings = out.last_hidden_state[:, 0]
            # (Optionally) normalize embeddings
            embeddings = F.normalize(embeddings, p=2, dim=1)
            return embeddings

    model = GTEEncoder(base).eval()

    # 2) Example inputs for trace (max batch = MAX_BATCH_SIZE)
    ex = tok(
        ["hello world"] * max_batch_size,
        padding="max_length",
        truncation=True,
        max_length=max_seq_len,
        return_tensors="pt",
    )

    st = time.perf_counter()
    onnx_export(
        model.cpu(),
        (
            ex["input_ids"].cpu().to(torch.int32),
            ex["attention_mask"].cpu().to(torch.int32),
        ),
        onnx_path.as_posix(),
        input_names=[GTEConfig.prompt_id_in, GTEConfig.prompt_attn_in],
        output_names=[GTEConfig.prompt_out],
        dynamic_axes={
            GTEConfig.prompt_id_in: {0: "batch", 1: "seq"},
            GTEConfig.prompt_attn_in: {0: "batch", 1: "seq"},
            GTEConfig.prompt_out: {0: "batch"},
        },
        opset_version=17,
        do_constant_folding=True,
    )
    print(f"GTE: PyTorch -> ONNX export took {time.perf_counter() - st:.2E}s")

    # 3.  Write backend-specific artifact
    if backend == "tensorrt":
        st = time.perf_counter()
        mid_bsz = max(1, max_batch_size // 2)
        cmd = [
            "/usr/src/tensorrt/bin/trtexec",
            f"--onnx={onnx_path.as_posix()}",
            f"--saveEngine={plan_path.as_posix()}",
            # If your GPU supports fp16, uncomment:
            # "--fp16",
            f"--minShapes={GTEConfig.prompt_id_in}:1x8,{GTEConfig.prompt_attn_in}:1x8",
            f"--optShapes={GTEConfig.prompt_id_in}:{mid_bsz}x{max_seq_len},{GTEConfig.prompt_attn_in}:{mid_bsz}x{max_seq_len}",
            f"--maxShapes={GTEConfig.prompt_id_in}:{max_batch_size}x{max_seq_len},{GTEConfig.prompt_attn_in}:{max_batch_size}x{max_seq_len}",
            "--verbose",
        ]
        subprocess.run(cmd, check=True)
        print(f"GTE: ONNX -> TensorRT build took {time.perf_counter() - st:.2E}s")
    elif backend != "onnxruntime":
        raise ValueError(
            f"Triton backend `{backend}` notrecognized; try `onnxruntime` or `tensorrt`"
        )

    # 4) Config (PyTorch backend; one output)
    cfg = make_gte_config(
        name=gte_repo_name,
        output_dim=hidden,
        backend=backend,
        max_batch_size=max_batch_size,
        n_instances=n_instances,
    )
    cfg_file.write_text(cfg)
    model_volume.commit()
    print(
        f"Wrote GTE {artifact.name} + config for backend='pytorch' (GTE, dim={hidden})"
    )
    return gte_repo_name


# `make_config` creates the `config.pbtxt` config file that is necessary
# for Triton to run. Be sure to see their documentation if you
# are optimizing Triton for a specific model.
def make_gte_config(
    name: str,
    output_dim: int,
    backend: str,
    max_batch_size: int = 1,
    n_instances: int = 1,
) -> str:
    """
    Render a Triton `config.pbtxt` for the GTE encoder.

    Args:
        name: Triton model name (e.g., "tensorrt::Alibaba-NLP_gte-large-en-v1.5").
        output_dim: Size of the embedding vector (hidden size from the model config).
        backend: 'onnxruntime' or 'tensorrt' (reflected in the `backend:` field).
        max_batch_size: Maximum batch size Triton should accept for this model.
        n_instances: Number of model instances to run per GPU.

    Returns:
        str: The text contents of `config.pbtxt` (ready to write to disk).
    """
    from textwrap import dedent

    cfg = f"""\
        name: "{name}"
        backend: "{backend}"
        max_batch_size: {max_batch_size}

        input [
            {{
                name: "{GTEConfig.prompt_id_in}"
                data_type: TYPE_INT32
                dims: [ -1 ]
            }},
            {{
                name: "{GTEConfig.prompt_attn_in}"
                data_type: TYPE_INT32
                dims: [ -1 ]
            }}
        ]

        output [
            {{
                name: "{GTEConfig.prompt_out}"
                data_type: TYPE_FP32
                dims: [ {output_dim} ]
            }}
        ]

        instance_group [ {{ kind: KIND_GPU, count: {n_instances} }} ]
    """
    return dedent(cfg)
