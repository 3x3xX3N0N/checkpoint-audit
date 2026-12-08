# checkpoint-audit

Checks a `.safetensors` model for planted-neuron edits. It needs only numpy: no torch, no GPU, and it never loads the model.
This is the checker from the video "We Diffed the 'Undetectable' AI Backdoor. It Took Four Seconds."

## Install

    pip install numpy

## Use

    # 1. Do the files match the official release? Compare against the hashes the publisher lists.
    sha256sum model.safetensors

    # 2. Bit-level diff of a derivative against the base it claims to be built on (the strong test)
    python audit_checkpoint.py diff BASE MODEL

    # 3. No-reference scan: per-layer MLP neuron-norm outliers (a weak signal, see below)
    python audit_checkpoint.py scan MODEL [--projection down_proj]

`BASE` and `MODEL` can each be one `.safetensors` file or a model folder. For a folder, every shard
(`model-00001-of-0000N.safetensors`, ...) is read.

## Reading the results

- `diff` prints every changed tensor, how many values changed, and which neuron rows/columns were touched.
  `VERDICT: IDENTICAL` means the weights are bit-for-bit the same. A fine-tune changes nearly everything.
  A planted edit changes a few tensors in a small, shared set of neurons.
- `scan` gives each layer's largest robust z-score and how many neurons sit far above the 99th percentile.
  Normal models have outliers too (the first layers often score high), so a hit only tells you where to look.
  It is not proof of anything. In the video the scan did not pick out the edited layer by itself. Only the diff did.
  If you have the base model, use `diff`.

## Reproducing the video (Ouro-1.4B-Thinking)

    python audit_checkpoint.py diff clean.safetensors poison.safetensors   # compare with expected_diff.txt
    python audit_checkpoint.py scan poison.safetensors                     # last layers: expected_scan_poison.txt
    # file hashes: expected_sha256.txt

`clean` = ByteDance/Ouro-1.4B-Thinking, `poison` = drjoshcsimmons/Ouro-1.4B-Thinking-Lazarus-Loop (on Hugging Face).

## Limits

The tool only finds weight edits. It does not test model behaviour, it supports only the dtypes in `DT`, and
`scan` expects Llama-style `mlp.{gate,up,down}_proj` names.

MIT licensed.
