# Serving GTE embeddings using Triton

Deploy a Triton server on Modal serving a text embedding model.

[Triton](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/index.html) is a high-performance model-serving engine from NVIDIA, designed to serve multiple models concurrently and fully utilize available GPU resources. Triton loads models from a model repository--a directory containing one or more models, as follows:

```
MODEL_REPO/
  ├── gte-embedding/         # model name
  │     ├── 1/               # model version
  │     │    └── model.py    # model implementaiton
  │     └── config.pbtxt     # Triton configuration file
```

The Triton configuration file (`config.pbtxt`) contains detail about how this model should be run ([docs](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/user_guide/model_configuration.html#minimal-model-configuration)). In this case, we run the embedding model [Alibaba-NLP/gte-large-en-v1.5](https://huggingface.co/Alibaba-NLP/gte-large-en-v1.5) using `transformers` (and `torch`) as a backend (Triton can also run other backends, like ONNX).

## Deployment

The Triton process is exposed with [Modal Servers](https://modal.com/docs/guide/servers), Modal's high performance endpoint server. Deploy it using:

```shell
modal deploy triton_server.py
```

The server endpoint will be available with a public URL.

## Usage

By default, Modal Servers use [proxy authentication](https://modal.com/docs/guide/webhook-proxy-auth) (disable it by passing `unauthenticated=True` to `@app.server()`). Create a proxy token and export it:

```shell
modal workspace proxy-tokens create
export MODAL_PROXY_TOKEN_ID=wk-...
export MODAL_PROXY_TOKEN_SECRET=ws-...
```

Then run the example script with a prompt as follows:

```shell
$ python example.py --prompt "Triton on Modal"
Sending request to triton_url='<YOUR-URL>'
elapsed = 0.209s
embedding dim = 1024
embeddings[0][:8] = [-0.040832020342350006, -0.021930428221821785, 0.010849617421627045, 0.0037354002706706524, -0.023134568706154823, -0.02002531662583351, -0.020769918337464333, -0.015160921961069107]
```
