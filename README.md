# ServeBench

How fast can a language model run on an ordinary CPU, and what does the speed cost in quality? Three measured experiments with Qwen2.5 1.5B and [llama.cpp](https://github.com/ggml-org/llama.cpp), plus an earlier one with a text encoder.

![Speed and accuracy of six versions of the same model](docs/quantisation.png)

## Results

Measured on a free GitHub runner with 4 virtual CPUs. Accuracy is the share of 300 Vietnamese requests sorted into the right one of 18 classes.

| Weights | Size | Writing speed | Accuracy | Answers that became wrong / right |
| --- | ---: | ---: | ---: | ---: |
| FP16 | 3,395 MiB | 10.7 tokens/s | 52.7% | – |
| **Q8** | **1,807 MiB** | **19.8 tokens/s** | **52.3%** | **1 / 0** |
| Q5_K_M | 1,226 MiB | 22.8 tokens/s | 48.3% | 14 / 1 |
| Q4_K_M | 1,066 MiB | 30.1 tokens/s | 46.7% | 23 / 5 |
| Q3_K_M | 882 MiB | 26.4 tokens/s | 44.0% | 44 / 18 |
| Q2_K | 718 MiB | 31.1 tokens/s | 19.0% | 105 / 4 |

- **Q8 is the safe choice here.** It is 1.9 times as fast as FP16 and changed one correct answer out of 300.
- **The popular Q4_K_M costs six points.** It is 2.8 times as fast, but 23 answers became wrong and only 5 became right. A quick look at a few chats would not show this.
- **Smaller is not always faster.** Q3_K_M is smaller than Q4_K_M and slower.
- **Reusing the shared instructions saved the most waiting.** The median time to the first token fell from 2,590 ms to 297 ms, because only 16 of 186 prompt tokens had to be computed.
- **Answering requests together helped little on a CPU.** Four at once gave 26.0 tokens per second in total instead of 22.3, and eight gave 22.7.

All tables are in [reports/llm.md](reports/llm.md).

## How it works

Each version runs in its own `llama-server` process. [`llm/bench.py`](llm/bench.py) sends the same requests to each one and reads the speeds that the server reports. Peak memory comes from the operating system.

Every version answers the same 300 questions, so they are compared answer by answer. A model that gets 23 answers wrong and 5 right has changed in a direction. One that gets 14 wrong and 14 right has only changed.

## Run it

Python 3.12 is enough for the benchmark. It needs a [llama.cpp](https://github.com/ggml-org/llama.cpp/releases) build and [model files](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF) in GGUF format:

```bash
export LLAMA_SERVER=$(python -m llm.get_llama_cpp)     # Linux x64
python -m llm.bench quantisation models/fp16.gguf models/q8_0.gguf models/q4_k_m.gguf
python -m llm.bench prefix models/q4_k_m.gguf
python -m llm.bench parallel models/q4_k_m.gguf
```

Or add the label `benchmark` to a pull request, and GitHub downloads everything and runs all three.

Tests use a stand-in server and need no model: `python -m unittest discover -s llm/tests -t .`

## Text encoder

[`encoder/`](encoder/README.md) holds an earlier experiment with a small embedding model. ONNX with INT8 cut the median time from 10.27 ms to 2.96 ms on a laptop CPU, and changed the top search result for 4 of 24 queries. It also includes an API with dynamic batching and overload protection.

## Limits

- One model, one task and one run on a shared machine. Speeds on your hardware will differ.
- 1.5B is weak at this task. A stronger model may lose less from the same quantisation.
- The differences between Q5, Q4 and Q3 are a few points and could change places on another test.
- On a GPU, answering requests together usually helps far more than it did here.
