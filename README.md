# NemoChonk edit script (apply / undo, any EXL3 quant)

`apply_nemochonk_edit.py` applies OpenUncensored's directional-ablation edit
(from `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`) to **any EXL3
quantization** of `mistralai/NemoChonk-Nano-95B-A7B-Preview`, keeping that
quant's own bitrates/codebook and leaving everything else byte-identical. It
also saves a **~412 MiB** raw backup of the original edited tensors, so
`--undo` can later restore the model **bit-for-bit** to the original source
quant (without a GPU).

## Edit modes (you must choose one)

Every run requires exactly one of:

- `--in-place` — edit the model directory at `--src` directly. **No model
  copy.** Changes the 72 target tensors in the existing shard files and adds
  the ~412 MiB exact-undo backup in `<src>/uncensored_edit/` (skip with
  `--no-save-original`, but then exact undo is unavailable).
- `--dst DIR` — copy the whole model directory to `DIR` and edit the copy;
  the source is untouched. **Costs a full second model copy** (~54 GB for the
  4.12 bpw NemoChonk) unless the filesystem supports reflink/CoW cloning, in
  which case the copy is instant and mostly shared; plus the ~412 MiB backup
  inside `DIR/uncensored_edit/`.

The script exits with an error if neither `--in-place` nor `--dst` is given
(or if both are given). Undo uses the same choice.

It needs `abliteration_edit.safetensors` (the ~1 MB `B.<block>`/`s.<block>`
basis file). It looks for that file next to the script first, and only
downloads it from Hugging Face if it is missing. To share, send this folder
(script + `abliteration_edit.safetensors` + this README).

## Requirements

- **Apply / approximate undo:** Linux, one CUDA GPU with **~2 GB free VRAM**
  (stop/unload any model running on that GPU first, or use `--device cuda:1`),
  and Python with **exllamav3 >= 1.7.5** + PyTorch (CUDA). The easiest way is
  to run it with the Python from an existing TabbyAPI venv:
  ```bash
  cd /path/to/tabbyAPI
  source venv/bin/activate
  ```
  (or install the matching `exllamav3` wheel into any venv). `safetensors` +
  `huggingface_hub` are already installed in TabbyAPI's venv.
- **Bit-exact undo (`--undo` with backup) and `--backup-only`:** pure Python,
  no GPU or exllamav3 needed. Just needs the `uncensored_edit/` backup files
  next to the edited model.

## Usage

```bash
# 1. Sanity check: validates the model + edit file and lists the 72 target tensors
python apply_nemochonk_edit.py --check --in-place \
  --src /path/to/NemoChonk-Nano-95B-A7B-Preview-<quant>-exl3

# 2a. Apply the edit IN PLACE (no model copy; writes ~412 MiB exact-undo backup)
python apply_nemochonk_edit.py --in-place \
  --src /path/to/NemoChonk-Nano-95B-A7B-Preview-<quant>-exl3

# 2b. Apply the edit to a COPY (source untouched; full copy ~54 GB unless reflink)
python apply_nemochonk_edit.py \
  --src /path/to/NemoChonk-Nano-95B-A7B-Preview-<quant>-exl3 \
  --dst /path/to/NemoChonk-Nano-95B-A7B-Uncensored-<quant>-exl3

# 3a. Undo IN PLACE -> bit-for-bit original; no copy, no GPU (~5 s)
python apply_nemochonk_edit.py --undo --in-place \
  --src /path/to/NemoChonk-Nano-95B-A7B-Uncensored-<quant>-exl3

# 3b. Undo into a separate copy (copy cost as above; no GPU)
python apply_nemochonk_edit.py --undo \
  --src /path/to/NemoChonk-Nano-95B-A7B-Uncensored-<quant>-exl3 \
  --dst /path/to/NemoChonk-Nano-95B-A7B-Restored-<quant>-exl3

# Optional: attach the exact-undo backup to an edited model made by an old run
python apply_nemochonk_edit.py --backup-only \
  --src /path/to/NemoChonk-Nano-95B-A7B-Preview-<quant>-exl3 \
  --dst /path/to/NemoChonk-Nano-95B-A7B-Uncensored-<quant>-exl3
```

Apply takes ~1 minute on an RTX 4060 Ti (72 tensors, ~1 s each). In-place
mode edits the existing shards directly (extra disk: ~412 MiB backup). Copy
mode additionally copies the model tree (~54 GB on a normal filesystem;
instant and mostly CoW-shared on reflink filesystems). Exact undo only patches
the saved raw bytes (~432 MB) and takes ~5 s.

### Options

| option | meaning |
|---|---|
| `--in-place` | **required choice**: edit `--src` directly, no model copy (adds ~412 MiB backup unless `--no-save-original`) |
| `--dst DIR` | **required choice** (alternative to `--in-place`): copy model to `DIR` and edit the copy (source untouched) |
| `--undo` | reverse the edit; bit-exact if the backup is present, else approximate fallback |
| `--exact` | with `--undo`: require the backup (error instead of approximate fallback) |
| `--no-save-original` | apply: don't save the ~412 MiB exact-undo backup |
| `--backup-only` | create the exact-undo backup in edited model `--dst` from original base `--src` (no GPU, no weight changes) |
| `--edit PATH` | use a specific `abliteration_edit.safetensors` (default: bundled / cwd / HF download) |
| `--device cuda:N` | GPU used for dequant/requant (default `cuda:0`) |
| `--min-free-mb N` | abort if the GPU has less than N MiB free (default 2048) |
| `--out-scales auto\|always\|never` | exllamav3 output-channel scaling for the requantization (default `auto`) |
| `--first-block / --last-block` | block range to edit (default 8..35, as in the reference edit) |
| `--check` | only validate/print targets and whether exact undo is available; modifies nothing |
| `--force` | replace `--dst` if it exists (copy mode only) |
| `--allow-source-edited` | bypass the source-state safeguard (apply to an already-edited source, or undo an unmarked one) |

### Undo (`--undo`)

**Exact bit-for-bit (`uncensored_edit/original_tensors.{bin,json}` present):**
the apply step stores the raw original bytes of all 72 edited tensors (288
pieces: `suh`/`svh`/`trellis`/`mul1`, 431,733,024 bytes = 411.7 MiB) with a
per-piece SHA-256 manifest. `--undo` verifies every piece and writes those
exact bytes back into the shards (in place with `--in-place`, or in a copy
with `--dst`). Every other tensor was already untouched, so all seven
`.safetensors` shards come out **byte-identical to the original source
quant** (verified: `cmp` on all shards = identical). No GPU/exllamav3
required. The target's backup and applied-edit marker are removed, and only
undo provenance remains, so the restored model can be edited again. Note:
extra non-weight provenance files (e.g. `uncensored_edit/`) still exist in
the restored directory. In `--in-place` undo the backup is consumed; if you
want to keep the uncensored model, use `--undo --dst` or keep another copy.

**Approximate fallback (no backup):** invert the transform on dequantized
weights:

```
W = W' + s/(1-s) * B @ B.T @ W'
```

With `s = 1.15`, the edited 3-dimensional subspace is scaled by
`1/(1-s) = -6.667`, amplifying quantization error in those directions. This
gives a valid base-like model (restored projection 0.998–1.000 of original;
weight error vs original quant ~0.7% for 8 bpw, ~3% for 6 bpw `shared_w2`),
but it is **not bit-exact**. Pass `--exact` to refuse this fallback.

`--undo` expects an applied-edit marker on the source
(`uncensored_edit/applied.json` or legacy
`abliteration_backup/apply_log.txt`); override with `--allow-source-edited`.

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

1. Saves the exact original bytes of `suh`, `svh`, `trellis` and the codebook
   marker into `original_tensors.bin` + `original_tensors.json` (SHA-256 per
   piece) so `--undo` can restore the source bit-for-bit.
2. Reads the stored `suh`, `svh`, `trellis`, and the codebook marker
   (`mul1` / `mcg`, or default 3inst) from the EXL3 shard.
3. Dequantizes it with exllamav3 (auto-detects the tensor's bitrate `K`
   from the trellis width — integer or half-integer, any bpw from 1 to 8).
4. Applies the edit in float64.
5. Requantizes at the **same `K`, codebook and output dims** using
   exllamav3's uncalibrated fallback quantizer.
6. Verifies the requantized tensor and writes `suh/svh/trellis/mul1` back in
   place (shapes/dtypes are identical, so safetensors byte offsets do not
   change).

Per-tensor metrics are printed and saved. Expected good values:
`retained` ≈ 0.15 (the theoretical `|1 - s|`), `proj_err` ≤ ~0.02 (fraction
of the original refusal component left after requantization — the reference
OpenUncensored quant reports ≤ 1.9%).

## Output / artifacts

`<target>/uncensored_edit/` (the `--src` directory for `--in-place`, the
`--dst` directory for copy mode) contains:

- `apply_log.txt` / `applied.json` (apply) or `undo_log.txt` / `undone.json` (undo)
  — per-tensor metrics and machine-readable summary + versions
- `original_tensors.bin` + `original_tensors.json` (apply, exact-undo backup)
  — raw original bytes + offsets/shapes/SHA-256 for all edited tensor pieces
  (~412 MiB; omit with `--no-save-original`)
- `abliteration_edit.safetensors` — edit file used
- `apply_nemochonk_edit.py` — script used
- `README.txt` — short note about what the directory is

For undo, the target's applied-edit marker and backup are removed and only
the undo artifacts remain, so a restored model can be edited again.

## Using the result

The edited/restored model directory (the `--src` directory for `--in-place`, or
`--dst`) is a drop-in EXL3 model directory. For NemoChonk in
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
