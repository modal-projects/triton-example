# Serving GTE embeddings using Triton

Deploy a Triton server on Modal serving a text embedding model.

Triton is a high-performance model serving engine from NVIDIA. It's designed to serve multiple models concurrently, saturating a GPU. Triton reads models from a repository path. A "model" is a combination of files that obey this structure:

```
MODEL_REPO/
  ├── gte-embedding/         # model name
  │     ├── 1/               # model version
  │     │    └── model.py    # model implementaiton
  │     └── config.pbtxt     # Triton configuration file
```

The Triton configuration file (`config.pbtxt`) contains detail about how this model should be run ([docs](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html#minimal-model-configuration)). In this case, we run the embedding model [Alibaba-NLP/gte-large-en-v1.5](https://huggingface.co/Alibaba-NLP/gte-large-en-v1.5) using `transformers` (and `torch`) as a backend (Triton can also run other backends, like ONNX).

## Deployment

Deploy this server using:

```shell
modal deploy triton_server.py
```

The server endpoint will be available with a public URL.

## Usage

Run the example script with a prompt as follows:

```shell
$ python example.py --prompt "Triton on Modal"
```
