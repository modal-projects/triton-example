from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent

import modal


@dataclass(frozen=True)
class GTEBuildConfig:
    # Repo names and build options
    model_name: str = "Alibaba-NLP/gte-large-en-v1.5"
    revision: str = "104333d6af6f97649377c2afbde10a7704870c7b"
    force_rebuild: bool = False
    version: str = "1"
    # backend is kept for compatibility but unused now
    backend: str = "python"
    # Model shapes and names
    prompt_in: str = "prompt_input"
    prompt_out: str = "prompt_embedding"
    out_shape: int = 1024  # GTE-large dimension
    max_seq_len: int = 512
    max_batch_size: int = 1


def build_default_triton_gte_repo(
    model_volume: modal.Volume,
    repo_path: str | Path,
    cfg: GTEBuildConfig = GTEBuildConfig(),
) -> str:
    """
    Defaults wrapper for `build_triton_gte_repo` below
    """
    return build_triton_gte_repo(
        model_name=cfg.model_name,
        revision=cfg.revision,
        model_volume=model_volume,
        max_batch_size=cfg.max_batch_size,
        max_seq_len=cfg.max_seq_len,
        backend=cfg.backend,
        repo_path=str(repo_path),
        version=cfg.version,
        force_rebuild=cfg.force_rebuild,
        model_implementation=Path(__file__).with_name("gte_model.py"),
        cfg=cfg,
    )


def build_triton_gte_repo(
    model_name: str,
    revision: str,
    model_volume: modal.Volume,
    max_batch_size: int,
    max_seq_len: int,
    backend: str,
    repo_path: str,
    model_implementation: Path | str,
    version: str = "1",
    force_rebuild: bool = False,
    cfg: GTEBuildConfig | None = None,
) -> str:
    """
    Build (or reuse) a Triton repo with tokenizer + GTE engine.

    Returns:
        model_root:str (string)
    """
    if cfg is None:
        cfg = GTEBuildConfig(
            model_name=model_name,
            revision=revision,
            backend=backend,
            max_seq_len=max_seq_len,
            max_batch_size=max_batch_size,
            force_rebuild=force_rebuild,
            version=version,
        )

    repo_root = Path(repo_path)
    repo_root.mkdir(parents=True, exist_ok=True)

    # Name of the actual encoder model
    triton_model_name = cfg.model_name.replace("/", "_")
    model_root = repo_root / triton_model_name
    version_root = model_root / cfg.version  # Triton convention
    version_root.mkdir(parents=True, exist_ok=True)

    cfg_file = model_root / "config.pbtxt"
    model_py = version_root / "model.py"

    # Sanity check
    print(f"MODEL REPO PATH: {version_root}")
    print(f"MODEL NAME: {triton_model_name}")

    # Fast path: already built and no force rebuild
    if cfg_file.exists() and model_py.exists() and not cfg.force_rebuild:
        print(f"\tPython GTE model already exists at `{model_root}` - reusing.")
        model_volume.commit()
        return triton_model_name

    # Write Triton config for python-backend model
    cfg_file.write_text(triton_config(triton_model_name, cfg))

    # Give Triton the Python implementation

    model_py.write_text(model_implementation.read_text())

    model_volume.commit()
    print(f"\tWrote Triton artifacts to {model_root}.")
    return triton_model_name


# -------------------------
# Encoder helpers
# -------------------------
def triton_config(triton_model_name: str, gte_cfg: GTEBuildConfig):
    return dedent(
        f"""\
        name: "{triton_model_name}"
        backend: "python"
        max_batch_size: {gte_cfg.max_batch_size}

        input [
          {{
            name: "text"
            data_type: TYPE_STRING
            dims: [ -1 ]
          }}
        ]

        output [
          {{
            name: "{gte_cfg.prompt_out}"
            data_type: TYPE_FP32
            dims: [ {gte_cfg.out_shape} ]
          }}
        ]

        instance_group [ {{ kind: KIND_GPU, count:1 }} ]

        parameters: {{
          key: "hf_model_name"
          value: {{ string_value: "{gte_cfg.model_name}" }}
        }}
        parameters: {{
          key: "hf_revision"
          value: {{ string_value: "{gte_cfg.revision}" }}
        }}
        parameters: {{
          key: "max_seq_len"
          value: {{ string_value: "{gte_cfg.max_seq_len}" }}
        }}
        """
    )
