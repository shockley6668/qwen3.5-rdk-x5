# Qwen3.5-0.8B on the RDK X5

[中文说明](README.zh.md)

A vision language model running fully offline on a D-Robotics RDK X5: text on its eight Cortex-A55 cores (llama.cpp), pictures on its BPU.

| | Before | Now |
|---|---|---|
| Encode one 448×448 picture | 16.9 s (CPU) | **0.91 s (BPU)** |
| Write text | 12.4 tokens/s (public Q4_0) | **14.9 tokens/s** |
| Perplexity, English / Chinese (lower is better) | 19.15 / 6.90 | 19.81 / 6.99 (slightly worse) |
| First word after sending a picture | – | 4.3 s |
| Memory of the server | – | about 1.2 GB, plus BPU memory |

Measured on an RDK X5 (X5M, 8 GB, 1.5 GHz, 8 threads).

## Install

On the RDK X5:

```bash
curl -fsSL https://raw.githubusercontent.com/shockley6668/qwen3.5-rdk-x5/main/install.sh | bash
```

It downloads about 1.2 GB into `~/qwen35`, checks every file, and asks before it changes the BPU memory setting.

```bash
cd ~/qwen35
HOST=0.0.0.0 ./run.sh web                         # chat window for every browser on your network, pictures included
./run.sh chat                                     # chat in the terminal
./run.sh see eagle.jpg "What is in this picture?" # one picture, one answer (loads the models each time, about 18 s)
./run.sh serve                                    # only the server: OpenAI-compatible API on http://127.0.0.1:8080
./ask_image.py eagle.jpg "What is this?"          # ask the running server about a picture
```

- **Chat window:** `run.sh web` prints its address, for example `http://192.168.1.20:8080`. It is llama.cpp's own page, so there is nothing else to install. Stop it with Ctrl+C or `pkill -f ollama_api.py`.
- **Ollama apps:** the same command also answers Ollama's API on port 11434. Enter `http://<board>:11434` as the server in any Ollama app and choose `qwen3.5:0.8b`. Ollama itself is not needed, and pictures still go through the BPU.
- `HOST=0.0.0.0` opens it to your network and there is no password. Leave it out to keep everything on the board.
- `CPU_VISION=1` encodes pictures on the CPU. `THINK=1` lets the model reason first.
- If the BPU cannot be used, pictures fall back to the CPU: same answers, about 17 s each.

**BPU memory.** The vision model needs one block of about 450 MB; the default pools are 320 MB. The installer offers to switch to the 1.6 GB preset with `srpi-config`, keeps a backup and asks you to reboot. Undo: `sudo cp /boot/config.txt.bak-qwen35 /boot/config.txt && sudo reboot`

## How it works

**Text.** Every generated token reads all the weights from memory, so file size sets the speed. In the public Q4_0 file one layer, the output vocabulary, is stored at 6 bits and makes up 41% of the file. Storing it at 4 bits gives most of the gain. See `quant/`.

**Vision.** Quantising the encoder directly breaks it: cosine similarity to the original output is 0.36 at int8 and 0.74 at int16. Three causes, each fixed by rewriting the graph without changing the maths (`bpu/vit_bpu.py`):

1. **A few channels are huge.** Some reach 90 while the rest stay near 1, so one shared scale erases the small ones. Sixteen channels are moved into tensors of their own.
2. **MatMul inputs are 8-bit**, and most attention weights are far below 1/127. They are split into small and large parts and multiplied twice.
3. **exp, GELU and friends are lookup tables with a fixed number of straight segments.** Over too wide a range, `exp(0)` becomes 0.72. Only the part that bends goes through the table.

| Same held-out picture | Cosine similarity |
|---|---|
| int8 / int16 as is | 0.36 / 0.74 |
| + large channels split off | 0.77 |
| + attention split | 0.92 |
| + table ranges | 0.95 |
| final graph | 0.96 |

On eight other held-out pictures the mean is 0.94. Descriptions stay close to the original model's; measured by perplexity, about 10% of the visual information is lost.

Three input sizes are compiled (448×448, 576×352, 352×576). Each picture uses the one closest to its shape.

## Build it yourself

On x86_64 Ubuntu 22.04, without root or Docker:

```bash
scripts/10_server_setup.sh       # cross compiler, BPU toolchain, original weights, all in ~/qwen35-x5
scripts/11_build_llama.sh host   # quantisation tools
quant/quantize_text.sh           # text model
scripts/11_build_llama.sh a55    # programs for the board (first copy /usr/include/dnn from the board)
bpu/build_vit.sh 448 448         # vision model, about an hour
```

## Limits

- A 0.8B model describes pictures fairly well, but it invents facts and gets simple time arithmetic wrong.
- Video input is not compiled for the BPU and falls back to the CPU.

## License

Code and weights: Apache-2.0. `vlm/llama.cpp-bpu.patch` changes llama.cpp (MIT). Weights are converted from [Qwen/Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B) and live on [Hugging Face](https://huggingface.co/ShockleyWong/Qwen3.5-0.8B-RDK-X5-GGUF). This is an unofficial project.
