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

## GPU memory snapshots

Triton is compatible with Modal's
[GPU memory snapshots](https://modal.com/docs/guide/memory-snapshot). The server boots
Triton, loads the model onto the GPU and sends one warmup request inside a `snap=True`
lifecycle hook, and Modal checkpoints all of it -- device memory included -- so later
cold starts restore that work instead of repeating it.

Both of the container's CUDA sessions are checkpointed: `tritonserver` itself, and the
Python backend's stub process, which is where `model.py` and the weights live. Neither
`model.py` nor `config.pbtxt` needs to change.

```
Found 2 PID(s) with CUDA sessions: [4, 72]
Checkpointing 2 CUDA sessions took => 0.616s
Snapshot created. Restoring Function from memory snapshot.
Restoring 2 CUDA session(s) took => 0.657s
```

One Triton setting has to change: snapshot creation fails while Triton is polling the GPU
for metrics, and the worker then restarts the container and tries again, over and over, so
a request can hang for minutes. `--allow-gpu-metrics=false` is the whole fix, and it costs
only the GPU gauges -- the Prometheus endpoint on port 8002 and its request metrics stay.
Triton's pinned and CUDA memory pools were the more obvious suspect and make no difference
either way; disabling either, or both, still fails.

Snapshots are an alpha feature, and the first request after each deploy pays for creating
the snapshot rather than restoring it. Restoring one is worth roughly half the cold start
here (median 21s against 39s over six forced cold starts each), and should be worth more
for a model whose startup does work a snapshot can capture, such as a TensorRT engine
build or `torch.compile`.

## Usage

Run the example script with a prompt as follows:

```shell
$ python example.py --prompt "Triton on Modal"
Sending request to triton_url='<YOUR-URL>'
elapsed = 0.209s
embedding dim = 1024
embeddings[0][:8] = [-0.040832020342350006, -0.021930428221821785, 0.010849617421627045, 0.0037354002706706524, -0.023134568706154823, -0.02002531662583351, -0.020769918337464333, -0.015160921961069107]
```
