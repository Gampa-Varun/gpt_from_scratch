# GPT from Scratch in PyTorch

Two character-level language models that learn to predict the next character in Tiny Shakespeare. Start with the bigram model to see the training loop, then try the Transformer to see how causal self-attention uses a longer context.

| Script | Model | Default training steps |
| --- | --- | ---: |
| [`bigram.py`](bigram.py) | An embedding table maps each character directly to logits for the next character. | 3,000 |
| [`v2.py`](v2.py) | A decoder-only Transformer with learned positional embeddings, six blocks, and six attention heads per block. It uses up to 256 characters of context. | 5,000 |

## Setup

From the repository root, create a Python 3 virtual environment and install PyTorch.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install torch
```

## Train and generate text

Run either script from the repository root.

```bash
python bigram.py
python v2.py
```

Both scripts use CUDA when PyTorch detects it and otherwise run on the CPU. On the first run, the script downloads Tiny Shakespeare to `input.txt` in the current directory. If `input.txt` already exists, it uses that UTF-8 file. Both scripts use the first 90% of the text for training and the final 10% to estimate held-out loss.

Each script prints training and held-out loss periodically, then samples 1,000 new characters and prints the generated text. Each run trains a fresh model.

The default Transformer run can be slow on a CPU. For a shorter run, lower `max_iters` and `eval_iters` near the top of `v2.py`.
