# NemoChonk edit script (apply / undo, any EXL3 quant)

`apply_nemochonk_edit.py` applies OpenUncensored's directional-ablation edit
(from `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`) to **any EXL3
quantization** of `mistralai/NemoChonk-Nano-95B-A7B-Preview`, keeping that
quant's own bitrates/codebook and leaving everything else byte-identical. It
can also **undo** the edit (`--undo`) on a quantized uncensored model.

It needs `abliteration_edit.safetensors` (the ~1 MB `B.<block>`/`s.<block>`
basis file). It looks for that file next to the script first, and only
downloads it from Hugging Face if it is missing. To share, send this folder
(script + `abliteration_edit.safetensors` + this README).

## Requirements

- Linux, one CUDA GPU with **~2 GB free VRAM** (stop/unload any model running
  on that GPU first, or use `--device cuda:1`).
- Python with **exllamav3 >= 1.7.5** and PyTorch (CUDA). The easiest way is
  to run it with the Python from an existing TabbyAPI venv:
  ```bash
  cd /path/to/tabbyAPI
  source venv/bin/activate
  ```
  (or install the matching `exllamav3` wheel into any venv).
- `safetensors` + `huggingface_hub` (already installed in TabbyAPI's venv).

## Usage

```bash
# 1. Sanity check: validates the model + edit file and lists the 72 target tensors
python apply_nemochonk_edit.py \
  --src /path/to/NemoChonk-Nano-95B-A7B-Preview-<quant>-exl3 \
  --dst /path/to/NemoChonk-Nano-95B-A7B-Uncensored-<quant>-exl3 \
  --check

# 2. Apply the edit (copies the model tree first; the source is never modified)
python apply_nemochonk_edit.py \
  --src /path/to/NemoChonk-Nano-95B-A7B-Preview-<quant>-exl3 \
  --dst /path/to/NemoChonk-Nano-95B-A7B-Uncensored-<quant>-exl3

# 3. Undo the edit on a quantized uncensored model (approximate restore)
python apply_nemochonk_edit.py --undo \
  --src /path/to/NemoChonk-Nano-95B-A7B-Uncensored-<quant>-exl3 \
  --dst /path/to/NemoChonk-Nano-95B-A7B-Restored-<quant>-exl3
```

Takes ~1 minute on an RTX 4060 Ti (72 tensors, ~1 s each; the model copy is
instant on filesystems with reflink support, otherwise it copies ~50 GB).

### Options

| option | meaning |
|---|---|
| `--undo` | reverse a previously applied edit (approximate; expects an edited source) |
| `--edit PATH` | use a specific `abliteration_edit.safetensors` (default: bundled / cwd / HF download) |
| `--device cuda:N` | GPU used for dequant/requant (default `cuda:0`) |
| `--min-free-mb N` | abort if the GPU has less than N MiB free (default 2048) |
| `--out-scales auto\|always\|never` | exllamav3 output-channel scaling for the requantization (default `auto`) |
| `--first-block / --last-block` | block range to edit (default 8..35, as in the reference edit) |
| `--check` | only validate and print the target list + bitrates; modifies nothing |
| `--force` | replace `--dst` if it exists |
| `--allow-source-edited` | bypass the source-state safeguard (apply to an already-edited source, or undo an unmarked one) |

### Undo (`--undo`)

The edit is inverted exactly on unquantized weights:

```
W = W' + s/(1-s) * B @ B.T @ W'
```

With `s = 1.15`, the edited 3-dimensional subspace is scaled by
`1/(1-s) = -6.667`, which amplifies quantization error in those directions.
The result is a valid quantized base-like model (test run: restored projection
0.998–1.000 of the original; weight error vs the original quant ~0.7% for
8 bpw tensors and ~3% for 6 bpw `shared_w2`), but it is **not bit-exact** and
is slightly noisier than the source quant. If you still have the original
base quant, use that directly. `--undo` requires an applied-edit marker on the
source (`uncensored_edit/applied.json` or legacy
`abliteration_backup/apply_log.txt`); the restored destination is left
unmarked so the edit can be applied to it again.

## What it changes

The edit is `W' = W - s * B @ B.T @ W` with `s = 1.15` and `B` a (3072, 3)
orthonormal basis per block. It touches exactly the **72 dense residual
writers** of blocks 8 to 35 (40 layers, block index == layer index for
NemoChonk):

- `model.language_model.layers.<L>.mixer.o_proj` — 28 tensors
- `model.language_model.layers.<L>.ffn.shared_w2` — 22 tensors (MoE layers)
- `model.language_model.layers.<L>.ffn.routed_expert_up_proj` — 22 tensors (MoE layers)

All 14,336 routed experts, the vision tower, the router, the MTP drafter,
embeddings and every other tensor are copied through untouched.

For each target tensor the script:

1. Reads the stored `suh`, `svh`, `trellis`, and the codebook marker
   (`mul1` / `mcg`, or default 3inst) from the EXL3 shard.
2. Dequantizes it with exllamav3 (auto-detects the tensor's bitrate `K`
   from the trellis width — integer or half-integer, any bpw from 1 to 8).
3. Applies the edit in float64.
4. Requantizes at the **same `K`, codebook and output dims** using
   exllamav3's uncalibrated fallback quantizer.
5. Verifies the requantized tensor and writes `suh/svh/trellis/mul1` back in
   place (shapes/dtypes are identical, so safetensors byte offsets do not
   change).

Per-tensor metrics are printed and saved. Expected good values:
`retained` ≈ 0.15 (the theoretical `|1 - s|`), `proj_err` ≤ ~0.02 (fraction
of the original refusal component left after requantization — the reference
OpenUncensored quant reports ≤ 1.9%).

## Output / artifacts

`<dst>/uncensored_edit/` contains:

- `apply_log.txt` / `applied.json` (apply) or `undo_log.txt` / `undone.json` (undo)
  — per-tensor metrics and machine-readable summary + versions
- `abliteration_edit.safetensors` — edit file used
- `apply_nemochonk_edit.py` — script used
- `README.txt` — short note about what the directory is

For undo, the destination's copied applied-edit marker is removed and only the
undo artifacts remain, so a restored model can be edited again.

## Using the result

The destination directory is a drop-in EXL3 model directory. For NemoChonk in
TabbyAPI, **do not** pass `--prompt-template qwen4.jinja`; the model ships its
own `chat_template.jinja` (Mistral Tekken format) and TabbyAPI picks it up
automatically. Use `--tool-format mistral`. OpenUncensored/Mistral recommend
sampling `temperature 1.0, top_p 1.0, min_p 0.005` (or create a preset, e.g.
`sampler_overrides/nemochonk.yml`, and pass `--override-preset nemochonk`).

## Credits / sources

- `abliteration_edit.safetensors` is redistributed from
  [`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored)
  on Hugging Face; the script can also download it from there on demand.
- EXL3 quantization: [`turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3`](https://huggingface.co/turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3)
  — example EXL3 quant of the base model that this script can be applied to.
- Base model: [`mistralai/NemoChonk-Nano-95B-A7B-Preview`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
  (Mistral 5 Ecosystem Open-Weight License). Check its license terms before
  redistributing quants.

## Other formats (GGUF, bf16, other quantizers)

The edit file is format-agnostic: it only needs the dense residual-writer
weights listed above. On a non-EXL3 checkpoint, dequantize those tensors
(e.g. with `llama.cpp` / PyTorch), apply
`W <- W - s * B @ B.T @ W` with `W` shaped `[hidden_size, in_features]`
(PyTorch Linear layout) and `B` in float64, write the result back, and
re-quantize with the target format. To undo on another format, use
`W <- W + s/(1-s) * B @ B.T @ W` with `s != 1`. Note the model is Mistral's,
so check its license terms before redistributing converted quants.
