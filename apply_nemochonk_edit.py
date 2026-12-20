#!/usr/bin/env python3
"""
Apply (or undo) the OpenUncensored directional-ablation edit to any
EXL3-quantized NemoChonk-Nano-95B-A7B-preview model, preserving the source
quantization's per-tensor bitrates and codebook.

Background
----------
OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored removes refusals from
Mistral's NemoChonk Nano 95B A7B Preview by editing every dense residual
writer in blocks 8..35:

    W' = W - s * B @ B.T @ W

where B.<block> is a (3072, 3) orthonormal basis and s.<block> is the
strength (1.15) stored in abliteration_edit.safetensors. The edited tensors
are, per block:

    model.language_model.layers.<L>.mixer.o_proj                (always)
    model.language_model.layers.<L>.ffn.shared_w2               (MoE layers)
    model.language_model.layers.<L>.ffn.routed_expert_up_proj   (MoE layers)

The routed experts, the vision tower, the router, the MTP drafter and every
other tensor stay byte-identical. Because only dense tensors are touched,
the edit can be applied to any EXL3 quantization of the base model
regardless of its bits-per-weight budget (for example
turboderp/NemoChonk-Nano-95B-A7B-Preview-exl3 on Hugging Face).

Undo (--undo)
-------------
Two modes:

1. Bit-exact (automatic when the original-tensor backup exists in
   <src>/uncensored_edit/original_tensors.{bin,json}):
   The script restores the exact original bytes of the 72 edited tensors
   (288 raw pieces: suh/svh/trellis/mul1) from the backup, verifying each
   SHA-256. All other tensors were already untouched, so every safetensors
   shard ends up byte-for-byte identical to the original source quant.
   This path needs no GPU. Applying the edit saves this backup by default
   (~412 MiB: original_tensors.bin + original_tensors.json); for an edited
   model created by an older version, attach it with --backup-only.

2. Approximate fallback (no backup present): invert the transform on
   dequantized weights:
       W = W' + s/(1-s) * B @ B.T @ W'
   With s = 1.15 the edit subspace is scaled by 1/(1-s) = -6.667, which
   amplifies quantization error in those 3 directions. This produces a
   valid base-like model but is NOT bit-exact. Use --exact to refuse this
   fallback and require the backup.

--undo expects a model carrying the applied-edit marker (or pass
--allow-source-edited to force it on an unmarked model).

What this script does
---------------------
1. You must choose the edit mode explicitly:
     --in-place   edit the source model directory directly (NO model copy; the
                  default apply still writes the ~412 MiB exact-undo backup
                  into <model>/uncensored_edit/ unless --no-save-original)
     --dst DIR    copy the model tree to DIR first (full copy unless the
                  filesystem supports reflink) and edit the copy; source
                  untouched
2. For every target tensor: dequantizes the EXL3 trellis with exllamav3,
   applies the rank-3 edit in float64, requantizes at the tensor's original
   bitrate and codebook (detected from the stored trellis/marker tensors),
   verifies the result, and patches suh/svh/trellis/mul1 in place inside the
   target safetensors shards (same shapes/dtypes => same byte offsets).
   Before patching, the exact original bytes of those tensors are saved in
   original_tensors.bin + original_tensors.json for bit-exact undo.
3. Writes verification metrics and provenance into <target>/uncensored_edit/.

Requirements
------------
- Applying / approximate undo: Linux, a CUDA GPU with ~1-2 GB free VRAM
  (exllamav3's dequantize/quantize kernels are CUDA-only) and
  exllamav3 >= 1.7.5 installed (e.g. inside the TabbyAPI venv). No model
  should be loaded on that GPU.
- Bit-exact undo (backup present) and --backup-only: pure Python, no GPU
  and no exllamav3 needed.
- Disk: --in-place only needs the ~412 MiB backup (omit with
  --no-save-original); --dst DIR needs a full second model copy (~54 GB for
  the 4.12 bpw NemoChonk) unless the filesystem supports reflink/CoW cloning.

Usage
-----
    # apply IN PLACE (no model copy; writes ~412 MiB backup for exact undo)
    python apply_nemochonk_edit.py --in-place \
        --src /path/to/NemoChonk-Nano-95B-A7B-Preview-<quant>-exl3

    # apply to a COPY (source untouched; ~54 GB extra unless reflink)
    python apply_nemochonk_edit.py \
        --src /path/to/NemoChonk-Nano-95B-A7B-Preview-<quant>-exl3 \
        --dst /path/to/NemoChonk-Nano-95B-A7B-Uncensored-<quant>-exl3

    # undo IN PLACE (bit-exact via backup, no copy, no GPU)
    python apply_nemochonk_edit.py --undo --in-place \
        --src /path/to/NemoChonk-Nano-95B-A7B-Uncensored-<quant>-exl3

    # undo into a separate restored copy
    python apply_nemochonk_edit.py --undo \
        --src /path/to/NemoChonk-Nano-95B-A7B-Uncensored-<quant>-exl3 \
        --dst /path/to/NemoChonk-Nano-95B-A7B-Restored-<quant>-exl3

    # attach an exact-undo backup to an edited model made by an older run
    python apply_nemochonk_edit.py --backup-only \
        --src /path/to/NemoChonk-Nano-95B-A7B-Preview-<quant>-exl3 \
        --dst /path/to/NemoChonk-Nano-95B-A7B-Uncensored-<quant>-exl3

You must pass exactly one of --in-place or --dst. The script exits with an
error if neither is given.

The script looks for abliteration_edit.safetensors next to itself or takes
--edit <path>; if missing it downloads it from
OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored via huggingface_hub.

Other options:
    --undo                   reverse the edit (exact with backup, else approximate)
    --exact                  require the backup for --undo (error if missing)
    --no-save-original       apply: skip saving the exact-undo backup
    --backup-only            create original-tensor backup in --dst from base --src
    --device cuda:0          CUDA device used for dequant/requant
    --out-scales auto        auto|always|never (exllamav3 output scales)
    --check                  only validate and list targets; modify nothing
    --force                  allow overwriting an existing --dst directory
    --allow-source-edited    skip the source-state safeguard
"""
from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import os
import shutil
import struct
import subprocess
import sys
import time

EDIT_SUBKEYS = ("suh", "svh", "trellis", "mul1", "mcg")
CORE_SUBKEYS = ("suh", "svh", "trellis")  # must exist in modern exl3 quant
MARKER_SUBKEYS = ("mul1", "mcg")
CANDIDATE_SUFFIXES = (
    "mixer.o_proj",
    "ffn.shared_w2",
    "ffn.routed_expert_up_proj",
    "ffn.w2",
)
DEFAULT_BLOCKS = (8, 35)
EDIT_REPO = "OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored"
EDIT_FILENAME = "abliteration_edit.safetensors"
MARKER_FILE = "applied.json"
ORIGINAL_BIN = "original_tensors.bin"
ORIGINAL_MANIFEST = "original_tensors.json"
BACKUP_FORMAT = "nemochonk-original-tensors-v1"


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def log(msg: str, fh=None):
    print(msg, flush=True)
    if fh is not None:
        fh.write(msg + "\n")
        fh.flush()


def load_safetensors_header(path: str):
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        header = json.loads(f.read(hlen))
    return header, 8 + hlen


def patch_tensor_bytes_in_place(path: str, name: str, raw: bytes):
    header, base = load_safetensors_header(path)
    if name not in header:
        raise KeyError(f"{name} not found in {path}")
    start_rel, end_rel = header[name]["data_offsets"]
    start, end = base + start_rel, base + end_rel
    if len(raw) != end - start:
        raise ValueError(
            f"byte size mismatch for {name}: new {len(raw)} vs stored {end - start}; "
            "refusing to patch (shapes/dtypes should have matched)"
        )
    with open(path, "r+b") as f:
        f.seek(start)
        f.write(raw)


def read_tensor_raw(path: str, name: str, header_cache=None):
    """Return the exact stored bytes of one tensor in a safetensors file."""
    if header_cache is not None and path in header_cache:
        header, base = header_cache[path]
    else:
        header, base = load_safetensors_header(path)
        if header_cache is not None:
            header_cache[path] = (header, base)
    if name not in header:
        raise KeyError(f"{name} not found in {path}")
    start_rel, end_rel = header[name]["data_offsets"]
    with open(path, "rb") as f:
        f.seek(base + start_rel)
        raw = f.read(end_rel - start_rel)
    if len(raw) != end_rel - start_rel:
        raise IOError(f"short read for {name} in {path}")
    return raw


def patch_tensor_in_place(path: str, name: str, tensor):
    """Overwrite a tensor's raw bytes in a safetensors file.

    Only safe because shape/dtype are verified identical to the original,
    which keeps the tensor's data_offsets unchanged.
    """
    raw = tensor.detach().cpu().contiguous().reshape(-1).view(torch_uint8()).numpy().tobytes()
    patch_tensor_bytes_in_place(path, name, raw)


def torch_uint8():
    import torch
    return torch.uint8


def tree_size_bytes(path: str) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


def copy_model_tree(src: str, dst: str, force: bool) -> str:
    """Copy src to dst; returns 'reflink' if CoW cloning succeeded, else 'copy'."""
    if os.path.abspath(src) == os.path.abspath(dst):
        raise SystemExit("error: --src and --dst must be different directories")
    if os.path.exists(dst):
        if not force:
            raise SystemExit(f"error: destination exists: {dst} (use --force to replace it)")
        shutil.rmtree(dst)
    os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True)
    # Try reflink-only first so we can honestly report whether the destination
    # is copy-on-write (near-zero extra disk) or a full duplicate copy.
    if shutil.which("cp"):
        rc = subprocess.run(
            ["cp", "-a", "--reflink=always", src, dst],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        if rc.returncode == 0:
            return "reflink"
        if os.path.exists(dst):
            shutil.rmtree(dst, ignore_errors=True)
        rc = subprocess.run(
            ["cp", "-a", "--reflink=auto", src, dst],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        if rc.returncode == 0:
            return "copy"
        err = rc.stderr.decode(errors="replace")
        if os.path.exists(dst):
            shutil.rmtree(dst, ignore_errors=True)
        print(f"warning: 'cp -a --reflink=auto' failed ({err.strip()}); falling back to shutil.copytree",
              file=sys.stderr, flush=True)
    shutil.copytree(src, dst, symlinks=True, copy_function=shutil.copy2)
    return "copy"


def prepare_target(args, in_place: bool) -> str:
    """Return target model dir; edit src in place or copy to args.dst."""
    global _DST_FOR_ERROR_REPORT
    if in_place:
        target = args.src
        print(f"Target : {target} (IN PLACE; source model is modified, no copy made)", flush=True)
        _DST_FOR_ERROR_REPORT = target
        return target
    target = args.dst
    src_size = tree_size_bytes(args.src)
    print(f"Target : separate copy at {target} (source untouched)", flush=True)
    print(f"Copying model tree ({src_size / (1024 ** 3):.1f} GiB) ...", flush=True)
    _DST_FOR_ERROR_REPORT = target
    t0 = time.time()
    method = copy_model_tree(args.src, target, args.force)
    if method == "reflink":
        print(f"Copied in {time.time() - t0:.1f}s using reflink (CoW): no full duplicate; "
              "only changed blocks consume extra disk.", flush=True)
    else:
        print(f"Copied in {time.time() - t0:.1f}s as a FULL copy: "
              f"~{src_size / (1024 ** 3):.1f} GiB extra disk.", flush=True)
    return target


def ensure_edit_file(path_arg: str | None) -> str:
    if path_arg:
        if not os.path.isfile(path_arg):
            raise SystemExit(f"error: edit file not found: {path_arg}")
        return os.path.abspath(path_arg)
    candidates = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), EDIT_FILENAME),
        os.path.join(os.getcwd(), EDIT_FILENAME),
    ]
    for c in candidates:
        if os.path.isfile(c):
            return os.path.abspath(c)
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise SystemExit(
            "error: abliteration_edit.safetensors not found next to the script and "
            "huggingface_hub is not installed.\n"
            f"Download {EDIT_REPO}/resolve/main/{EDIT_FILENAME} and pass --edit <path>."
        )
    print(f"Downloading {EDIT_FILENAME} from {EDIT_REPO} ...", flush=True)
    return hf_hub_download(repo_id=EDIT_REPO, filename=EDIT_FILENAME)


# --------------------------------------------------------------------------
# model inspection
# --------------------------------------------------------------------------

def parse_hybrid_pattern(config: dict):
    """Return {block_index: layer_index} for the M/* mixer blocks.

    In NemoChonk's pattern each checkpoint layer is encoded as one mixer
    character ('M' or '*') optionally followed by 'E' (MoE layer). Hyphens
    separate entries. The block number used by the edit file is the index
    among M/* characters. For NemoChonk block index == layer index.
    """
    tc = config.get("text_config", config)
    pattern = tc.get("hybrid_layer_pattern") or config.get("hybrid_layer_pattern")
    if not pattern:
        return None
    mapping = {}
    block = 0
    layer = 0
    i = 0
    while i < len(pattern):
        c = pattern[i]
        i += 1
        if c in "M*":
            mapping[block] = layer
            block += 1
            layer += 1
            if i < len(pattern) and pattern[i] == "E":
                i += 1
        elif c in "-E":
            continue
        else:
            raise SystemExit(f"error: unrecognised character {c!r} in hybrid_layer_pattern")
    return mapping


def discover_targets(model_dir: str, index: dict, config: dict, first_block: int, last_block: int):
    tc = config.get("text_config", config)
    hidden = tc.get("hidden_size") or config.get("hidden_size")
    mapping = parse_hybrid_pattern(config)

    targets = []
    layer_set = []
    for block in range(first_block, last_block + 1):
        layer = mapping.get(block, block) if mapping else block
        layer_set.append(layer)
        prefix = f"model.language_model.layers.{layer}."
        for suffix in CANDIDATE_SUFFIXES:
            key = prefix + suffix
            if f"{key}.trellis" in index and f"{key}.suh" in index and f"{key}.svh" in index:
                targets.append({"block": block, "layer": layer, "key": key, "suffix": suffix})
    return targets, hidden, layer_set


# --------------------------------------------------------------------------
# original-tensor backup (for bit-exact undo)
# --------------------------------------------------------------------------

def build_original_backup(art_dir: str, base_dir: str, index: dict, targets):
    """Save the exact original bytes of all edited tensors into art_dir.

    The backup is a raw blob (original_tensors.bin) plus a JSON manifest with
    offsets/lengths/dtypes/SHA-256 per tensor, so undo can restore the exact
    source bytes instead of inverting a lossy requantization.
    """
    os.makedirs(art_dir, exist_ok=True)
    bin_path = os.path.join(art_dir, ORIGINAL_BIN)
    manifest_path = os.path.join(art_dir, ORIGINAL_MANIFEST)
    tmp_bin = bin_path + ".tmp"
    header_cache = {}
    entries = {}
    offset = 0
    with open(tmp_bin, "wb") as f:
        for t in targets:
            key = t["key"]
            for sub in CORE_SUBKEYS + MARKER_SUBKEYS:
                name = f"{key}.{sub}"
                if name not in index:
                    continue
                shard_path = os.path.join(base_dir, index[name])
                header, _base = (header_cache.get(shard_path)
                                 or load_safetensors_header(shard_path))
                header_cache[shard_path] = (header, _base)
                info = header[name]
                raw = read_tensor_raw(shard_path, name, header_cache)
                if len(raw) != info["data_offsets"][1] - info["data_offsets"][0]:
                    raise IOError(f"unexpected length for {name}")
                entries[name] = {
                    "offset": offset,
                    "length": len(raw),
                    "dtype": info["dtype"],
                    "shape": info["shape"],
                    "sha256": hashlib.sha256(raw).hexdigest(),
                }
                f.write(raw)
                offset += len(raw)
    manifest = {
        "format": BACKUP_FORMAT,
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "source_model_dir": os.path.abspath(base_dir),
        "size": offset,
        "entry_count": len(entries),
        "entries": entries,
    }
    tmp_manifest = manifest_path + ".tmp"
    with open(tmp_manifest, "w") as f:
        json.dump(manifest, f, indent=1)
    os.replace(tmp_bin, bin_path)
    os.replace(tmp_manifest, manifest_path)
    return manifest


def load_original_backup(model_dir: str):
    art_dir = os.path.join(model_dir, "uncensored_edit")
    manifest_path = os.path.join(art_dir, ORIGINAL_MANIFEST)
    bin_path = os.path.join(art_dir, ORIGINAL_BIN)
    if not (os.path.isfile(manifest_path) and os.path.isfile(bin_path)):
        return None
    try:
        manifest = json.load(open(manifest_path))
    except Exception as e:
        raise SystemExit(f"error: cannot read {manifest_path}: {e}")
    if manifest.get("format") != BACKUP_FORMAT:
        raise SystemExit(f"error: unsupported original backup format in {manifest_path}: "
                         f"{manifest.get('format')!r}")
    size = os.path.getsize(bin_path)
    if size != manifest.get("size"):
        raise SystemExit(f"error: original backup size mismatch: {bin_path} is {size} bytes, "
                         f"manifest says {manifest.get('size')}")
    return manifest, bin_path


def run_exact_undo(args, index, targets, manifest, bin_path):
    """Bit-exact undo: restore the raw tensor bytes from original backup."""
    entries = manifest["entries"]
    expected = set()
    for t in targets:
        for sub in CORE_SUBKEYS + MARKER_SUBKEYS:
            name = f"{t['key']}.{sub}"
            if name in index:
                expected.add(name)
    missing = sorted(expected - set(entries))
    if missing:
        raise SystemExit(
            f"error: original backup is incomplete ({len(missing)} missing entries, e.g. {missing[0]}).\n"
            "       Rebuild it with --backup-only from the original base quant."
        )

    print(f"Backup : {len(entries)} raw tensor pieces ({manifest['size'] / (1024 ** 2):.1f} MiB) "
          f"-> exact bit-for-bit restore")
    in_place = args.in_place
    target_dir = prepare_target(args, in_place)

    started = time.time()
    results = []
    log_lines = []
    total_bytes = 0
    with open(bin_path, "rb") as bf:
        for t in targets:
            block, layer, key, suffix = t["block"], t["layer"], t["key"], t["suffix"]
            t0 = time.time()
            sub_hashes = {}
            pieces = 0
            tensor_bytes = 0
            for sub in CORE_SUBKEYS + MARKER_SUBKEYS:
                name = f"{key}.{sub}"
                if name not in index:
                    continue
                info = entries[name]
                bf.seek(info["offset"])
                raw = bf.read(info["length"])
                if len(raw) != info["length"]:
                    raise SystemExit(f"error: short read in {bin_path} for {name}")
                sha = hashlib.sha256(raw).hexdigest()
                if sha != info["sha256"]:
                    raise SystemExit(f"error: backup checksum mismatch for {name}")
                shard_path = os.path.join(target_dir, index[name])
                patch_tensor_bytes_in_place(shard_path, name, raw)
                sub_hashes[sub] = sha
                pieces += 1
                tensor_bytes += len(raw)
                total_bytes += len(raw)
            line = (f"exact block {block:2d} layer {layer:2d} {suffix:<24} "
                    f"pieces={pieces} bytes={tensor_bytes} sha256={sub_hashes.get('trellis','')[:16]}... "
                    f"({time.time() - t0:.1f}s)")
            log_lines.append(line)
            print(line, flush=True)
            results.append({
                "block": block, "layer": layer, "key": key, "suffix": suffix,
                "pieces": pieces, "bytes": tensor_bytes, "sha256": sub_hashes,
            })

    elapsed = time.time() - started
    summary = (f"Exact undo: {len(results)}/{len(targets)} tensors, {len(expected)} raw pieces, "
               f"{total_bytes} bytes restored in {elapsed:.1f}s | bit-for-bit original bytes")
    print(summary, flush=True)

    # Restore succeeded: now drop the backup/marker from the target and write undo artifacts.
    art_dir = os.path.join(target_dir, "uncensored_edit")
    if os.path.isdir(art_dir):
        shutil.rmtree(art_dir)
    legacy_dir = os.path.join(target_dir, "abliteration_backup")
    legacy_marker = os.path.join(legacy_dir, "apply_log.txt")
    if os.path.exists(legacy_marker):
        os.remove(legacy_marker)
    if os.path.isdir(legacy_dir) and not os.listdir(legacy_dir):
        os.rmdir(legacy_dir)
    os.makedirs(art_dir, exist_ok=True)
    with open(os.path.join(art_dir, "undo_log.txt"), "w") as f:
        f.write("\n".join(log_lines + [summary]) + "\n")

    edit_src = args.edit
    if not edit_src:
        for c in (os.path.join(os.path.dirname(os.path.abspath(__file__)), EDIT_FILENAME),
                  os.path.join(os.getcwd(), EDIT_FILENAME)):
            if os.path.isfile(c):
                edit_src = c
                break
    if edit_src and os.path.isfile(edit_src):
        shutil.copy2(edit_src, os.path.join(art_dir, EDIT_FILENAME))
    shutil.copy2(os.path.abspath(__file__), os.path.join(art_dir, os.path.basename(__file__)))

    marker = {
        "operation": "undo-exact",
        "undone_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "source_model_dir": os.path.abspath(args.src),
        "target_model_dir": os.path.abspath(target_dir),
        "in_place": bool(args.in_place),
        "exact": True,
        "backup_format": BACKUP_FORMAT,
        "tensors_edited": len(results),
        "tensors_planned": len(targets),
        "raw_pieces_restored": len(expected),
        "bytes_restored": total_bytes,
        "summary": summary,
        "results": results,
    }
    with open(os.path.join(art_dir, "undone.json"), "w") as f:
        json.dump(marker, f, indent=1)
    with open(os.path.join(art_dir, "README.txt"), "w") as f:
        f.write(
            "This directory is a bit-for-bit restoration of the original source EXL3\n"
            "quantization. All edited tensors (the 72 dense residual writers) were restored\n"
            "from uncensored_edit/original_tensors.{bin,json} (raw original bytes + SHA-256\n"
            "manifest), so the restored safetensors shards are byte-identical to the original\n"
            "base quant; all other tensors were already copied through unchanged.\n\n"
            "Per-tensor checksums are in undo_log.txt and undone.json.\n"
        )
    print(f"Artifacts written to {art_dir}/")
    return 0


def check_source(model_dir: str, allow_edited: bool, undo: bool = False):
    if not os.path.isdir(model_dir):
        raise SystemExit(f"error: source directory not found: {model_dir}")
    required = ("config.json", "model.safetensors.index.json")
    for name in required:
        if not os.path.isfile(os.path.join(model_dir, name)):
            raise SystemExit(f"error: {model_dir} is not an EXL3 safetensors model (missing {name})")
    qc = os.path.join(model_dir, "quantization_config.json")
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    arch = " ".join(cfg.get("architectures") or []) + " " + str(cfg.get("model_type", ""))
    if "nemochonk" not in arch.lower() and "nemochonk" not in json.dumps(cfg.get("text_config", {})).lower():
        print("warning: model does not look like NemoChonk; target discovery may find nothing", file=sys.stderr)
    qcfg = None
    if os.path.isfile(qc):
        qcfg = json.load(open(qc))
        if qcfg.get("quant_method") != "exl3":
            raise SystemExit(f"error: {model_dir} has quant_method={qcfg.get('quant_method')!r}, expected 'exl3'")
    marker = os.path.join(model_dir, "uncensored_edit", MARKER_FILE)
    legacy_marker = os.path.join(model_dir, "abliteration_backup", "apply_log.txt")
    incomplete = os.path.join(model_dir, "uncensored_edit", "INCOMPLETE.txt")
    marked = os.path.exists(marker) or os.path.exists(legacy_marker)
    if os.path.exists(incomplete) and not allow_edited:
        raise SystemExit(
            f"error: source {model_dir} is marked INCOMPLETE (a previous run failed or was interrupted).\n"
            "       It is only partially edited and not a valid model; pass --allow-source-edited to override."
        )
    if undo:
        if not marked and not allow_edited:
            raise SystemExit(
                f"error: source {model_dir} has no applied-edit marker; --undo expects an edited model.\n"
                "       Pass --allow-source-edited to force undo on an unmarked model."
            )
    elif marked and not allow_edited:
        raise SystemExit(
            f"error: source {model_dir} already has an applied-edit marker; refusing to apply twice.\n"
            "       Use --undo to reverse an edit, or --allow-source-edited only if you know what you are doing."
        )
    return cfg, qcfg


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Apply or undo the OpenUncensored directional-ablation edit on an EXL3 NemoChonk quant.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Usage\n-----", 1)[-1] if "Usage\n-----" in __doc__ else None,
    )
    ap.add_argument("--src", required=True, help="EXL3 model directory to edit")
    ap.add_argument("--in-place", action="store_true",
                    help="REQUIRED CHOICE (alternative to --dst): edit --src directly in place; no model copy")
    ap.add_argument("--dst", default=None,
                    help="REQUIRED CHOICE (alternative to --in-place): write a separate copy to this new directory "
                         "(full copy unless the filesystem supports reflink) and edit the copy; source untouched")
    ap.add_argument("--undo", action="store_true",
                    help="undo a previously applied edit (bit-exact if original backup is present, else approximate)")
    ap.add_argument("--exact", action="store_true",
                    help="with --undo: require the original-tensor backup (bit-exact); error if it is missing")
    ap.add_argument("--no-save-original", action="store_true",
                    help="apply: do not save the ~412 MiB original-tensor backup (exact undo unavailable)")
    ap.add_argument("--backup-only", action="store_true",
                    help="create original-tensor backup in edited model --dst from original base --src "
                         "(no GPU, no weight changes; requires --dst)")
    ap.add_argument("--edit", default=None, help=f"path to {EDIT_FILENAME} (default: sibling file, else download)")
    ap.add_argument("--device", default="cuda:0", help="CUDA device for dequant/requant (default: cuda:0)")
    ap.add_argument("--out-scales", default="auto", choices=("auto", "always", "never"),
                    help="exllamav3 output-channel scaling mode for requantization (default: auto)")
    ap.add_argument("--first-block", type=int, default=DEFAULT_BLOCKS[0], help="first edited block (default: 8)")
    ap.add_argument("--last-block", type=int, default=DEFAULT_BLOCKS[1], help="last edited block (default: 35)")
    ap.add_argument("--check", action="store_true", help="validate inputs and list target tensors; do not modify")
    ap.add_argument("--force", action="store_true", help="replace --dst if it already exists (only with --dst)")
    ap.add_argument("--min-free-mb", type=int, default=2048,
                    help="abort if the chosen GPU has less free VRAM than this (default: 2048)")
    ap.add_argument("--allow-source-edited", action="store_true",
                    help="bypass the source-state safeguard (apply to an already-edited source, or undo an unmarked one)")
    ap.add_argument("--limit", type=int, default=0, help=argparse.SUPPRESS)  # debugging aid
    args = ap.parse_args(argv)

    if args.in_place and args.dst:
        raise SystemExit("error: choose exactly one of --in-place or --dst DIR (not both)")
    if not args.in_place and not args.dst:
        raise SystemExit(
            "error: you must choose how to edit the model:\n"
            "       --in-place        edit --src directly (no model copy; ~412 MiB backup unless --no-save-original)\n"
            "       --dst DIR         copy the model to DIR and edit the copy (source untouched)"
        )
    in_place = args.in_place

    if args.backup_only:
        if not args.dst:
            raise SystemExit("error: --backup-only requires --dst <edited_model_dir> (and --src <original_base_dir>)")
        if args.in_place:
            raise SystemExit("error: --backup-only cannot be combined with --in-place")
        base, edited = args.src, args.dst
        for name in ("config.json", "model.safetensors.index.json"):
            if not os.path.isfile(os.path.join(base, name)):
                raise SystemExit(f"error: base model {base} is missing {name}")
        edited_index_path = os.path.join(edited, "model.safetensors.index.json")
        if not os.path.isfile(edited_index_path):
            raise SystemExit(f"error: edited model {edited} is missing model.safetensors.index.json")
        cfg = json.load(open(os.path.join(base, "config.json")))
        index = json.load(open(os.path.join(base, "model.safetensors.index.json")))["weight_map"]
        targets, _hidden, _layers = discover_targets(base, index, cfg, args.first_block, args.last_block)
        if not targets:
            raise SystemExit("error: no editable residual-writer tensors found in --src")
        edited_index = json.load(open(edited_index_path))["weight_map"]
        missing = []
        for t in targets:
            for sub in CORE_SUBKEYS + MARKER_SUBKEYS:
                name = f"{t['key']}.{sub}"
                if name in index and name not in edited_index:
                    missing.append(name)
        if missing:
            raise SystemExit(f"error: edited model is missing target tensor {missing[0]} (key/shard layout mismatch)")
        art_dir = os.path.join(edited, "uncensored_edit")
        os.makedirs(art_dir, exist_ok=True)
        manifest = build_original_backup(art_dir, base, index, targets)
        print(f"Original backup written to {art_dir}/: {manifest['entry_count']} pieces, "
              f"{manifest['size'] / (1024 ** 2):.1f} MiB ({manifest['size']} bytes).", flush=True)
        print("Exact undo from this edited model is now available with --undo.")
        return 0

    cfg, qcfg = check_source(args.src, args.allow_source_edited, undo=args.undo)
    index = json.load(open(os.path.join(args.src, "model.safetensors.index.json")))["weight_map"]
    targets, hidden, layers = discover_targets(args.src, index, cfg, args.first_block, args.last_block)
    moe_layers = {t["layer"] for t in targets if "ffn." in t["suffix"]}
    if args.undo:
        mode = "undo (exact bit-for-bit if backup present)" if args.exact else "undo (exact if backup present, else approximate)"
    else:
        mode = "apply (uncensor)"
    print(f"Mode   : {mode}")
    print(f"Source : {args.src}")
    print(f"Blocks : {args.first_block}..{args.last_block} -> layers {layers[0]}..{layers[-1]} "
          f"({len(moe_layers)} MoE, {len(layers) - len(moe_layers)} dense)")
    print(f"Targets: {len(targets)} tensors")
    if not targets:
        raise SystemExit("error: no editable residual-writer tensors found; is this a NemoChonk EXL3 model?")
    by_suffix = {}
    for t in targets:
        by_suffix[t["suffix"]] = by_suffix.get(t["suffix"], 0) + 1
    print("        " + ", ".join(f"{k}: {v}" for k, v in sorted(by_suffix.items())))

    backup = load_original_backup(args.src) if args.undo else None
    if args.undo and backup is not None:
        manifest, bin_path = backup
        if args.check:
            expected = set()
            for t in targets:
                for sub in CORE_SUBKEYS + MARKER_SUBKEYS:
                    name = f"{t['key']}.{sub}"
                    if name in index:
                        expected.add(name)
            missing = sorted(expected - set(manifest["entries"]))
            if missing:
                raise SystemExit(f"error: original backup is incomplete ({len(missing)} entries missing)")
            print(f"Backup : exact restore data found ({len(manifest['entries'])} raw pieces, "
                  f"{manifest['size'] / (1024 ** 2):.1f} MiB)")
            print("Check OK (no files modified; exact bit-for-bit undo available).")
            return 0
        return run_exact_undo(args, index, targets, manifest, bin_path)
    if args.undo and args.exact:
        raise SystemExit(
            "error: --exact requested, but no original-tensor backup was found in\n"
            f"       {os.path.join(args.src, 'uncensored_edit')}\n"
            "       Create one from the original base quant with --backup-only, e.g.:\n"
            "       python apply_nemochonk_edit.py --backup-only \\\n"
            "         --src /path/to/Original-Preview-<quant>-exl3 \\\n"
            "         --dst /path/to/Uncensored-<quant>-exl3"
        )
    if args.undo:
        print("Backup : NONE found in source/uncensored_edit -> undo will be APPROXIMATE, not bit-exact")

    import torch
    from safetensors import safe_open
    from exllamav3.modules.quant.exl3 import LinearEXL3
    from exllamav3.modules.quant.exl3_lib.quantize import quantize_exl3
    from exllamav3.version import __version__ as exl3_version

    if not torch.cuda.is_available():
        raise SystemExit("error: CUDA GPU required (exllamav3's EXL3 kernels are CUDA-only)")
    device = torch.device(args.device)
    torch.cuda.set_device(device)

    edit_path = ensure_edit_file(args.edit)
    edit_tensors = {}
    with safe_open(edit_path, "pt", "cpu") as f:
        edit_keys = set(f.keys())
        for block in range(args.first_block, args.last_block + 1):
            bk, sk = f"B.{block}", f"s.{block}"
            if bk not in edit_keys or sk not in edit_keys:
                raise SystemExit(f"error: edit file missing {bk} or {sk}")
            B = f.get_tensor(bk).to(device, torch.float64).contiguous()
            s = float(f.get_tensor(sk)[0])
            if B.ndim != 2 or B.shape[0] != hidden or B.shape[1] < 1:
                raise SystemExit(f"error: {bk} has shape {tuple(B.shape)}, expected ({hidden}, r)")
            eye = torch.eye(B.shape[1], dtype=torch.float64, device=device)
            ortho = (B.T @ B - eye).abs().max().item()
            if ortho > 1e-4:
                raise SystemExit(f"error: {bk} is not orthonormal (max |B^T B - I| = {ortho:.2e})")
            edit_tensors[block] = (B, s)
    print(f"Edit   : {edit_path} (strength s={sorted({round(v[1], 4) for v in edit_tensors.values()})})")
    if args.undo:
        alphas = sorted({round(s / (1.0 - s), 4) for _B, s in edit_tensors.values() if abs(1.0 - s) > 1e-6})
        bad = [s for _B, s in edit_tensors.values() if abs(1.0 - s) <= 1e-6]
        if bad:
            raise SystemExit(f"error: cannot undo edit with s={bad[0]}: transform is not invertible")
        print(f"Undo   : W = W' + alpha * B @ B.T @ W' with alpha={alphas} (amplifies quant error in span(B))")

    if args.check:
        for t in targets:
            key = t["key"]
            fn = os.path.join(args.src, index[f"{key}.trellis"])
            with safe_open(fn, "pt", "cpu") as f:
                tr = f.get_tensor(f"{key}.trellis")
                suh = f.get_tensor(f"{key}.suh")
                svh = f.get_tensor(f"{key}.svh")
                codebook = "3inst"
                for mk in MARKER_SUBKEYS:
                    if f"{key}.{mk}" in index:
                        codebook = mk
            words = tr.shape[-1]
            if words % 8 != 0:
                raise SystemExit(f"error: {key} unsupported trellis width {words}")
            Kf = words / 16
            K = int(Kf) if float(Kf).is_integer() else Kf
            print(f"  block {t['block']:2d} layer {t['layer']:2d} {t['suffix']:<24} "
                  f"in={suh.numel():4d} out={svh.numel():4d} K={K} codebook={codebook}")
        print("Check OK (no files modified).")
        return 0

    free_bytes, _total = torch.cuda.mem_get_info(device)
    if free_bytes < args.min_free_mb * 1024 * 1024:
        raise SystemExit(
            f"error: {device} has only {free_bytes / (1024 ** 2):.0f} MiB free VRAM "
            f"(need at least {args.min_free_mb} MiB, see --min-free-mb).\n"
            "       Unload/stop any model running on the GPU, pick another --device (e.g. cuda:1),\n"
            "       or lower --min-free-mb if you are sure there is enough headroom."
        )

    in_place_target = args.in_place
    target_dir = prepare_target(args, in_place_target)
    if in_place_target:
        if not args.undo and not args.no_save_original:
            print("Storage: editing in place, but a ~412 MiB exact-undo backup is written to "
                  f"{os.path.join(target_dir, 'uncensored_edit')} (use --no-save-original to skip).",
                  flush=True)
        else:
            print("Storage: no model copy is made; only the target weights/artifacts are rewritten.",
                  flush=True)

    art_dir = os.path.join(target_dir, "uncensored_edit")
    if os.path.isdir(art_dir):
        shutil.rmtree(art_dir)
    if args.undo:
        # The target is restored, no longer an edited model: drop copied markers
        legacy_dir = os.path.join(target_dir, "abliteration_backup")
        legacy_marker = os.path.join(legacy_dir, "apply_log.txt")
        if os.path.exists(legacy_marker):
            os.remove(legacy_marker)
        if os.path.isdir(legacy_dir) and not os.listdir(legacy_dir):
            os.rmdir(legacy_dir)
    os.makedirs(art_dir, exist_ok=True)
    saved_manifest = None
    if not args.undo and not args.no_save_original:
        print("Saving original tensor backup for bit-exact undo ...", flush=True)
        t_bak = time.time()
        saved_manifest = build_original_backup(art_dir, args.src, index, targets)
        print(f"Original backup: {saved_manifest['entry_count']} raw pieces, "
              f"{saved_manifest['size'] / (1024 ** 2):.1f} MiB ({time.time() - t_bak:.1f}s)", flush=True)
    shutil.copy2(edit_path, os.path.join(art_dir, EDIT_FILENAME))
    shutil.copy2(os.path.abspath(__file__), os.path.join(art_dir, os.path.basename(__file__)))
    log_name = "undo_log.txt" if args.undo else "apply_log.txt"
    log_path = os.path.join(art_dir, log_name)
    logfh = open(log_path, "a")

    started = time.time()
    results = []
    n_done = 0
    for t in targets:
        if args.limit and n_done >= args.limit:
            break
        block, layer, key, suffix = t["block"], t["layer"], t["key"], t["suffix"]
        t0 = time.time()

        def shard(sub):
            return os.path.join(target_dir, index[f"{key}.{sub}"])

        tensors = {}
        for sub in CORE_SUBKEYS + MARKER_SUBKEYS:
            if f"{key}.{sub}" in index:
                with safe_open(shard(sub), "pt", "cpu") as f:
                    tensors[sub] = f.get_tensor(f"{key}.{sub}")

        device_tensors = {k: v.to(device) for k, v in tensors.items()}
        suh, svh, trellis = (device_tensors[k] for k in CORE_SUBKEYS)
        in_f, out_f = suh.numel(), svh.numel()
        if hidden is not None and out_f != hidden:
            raise SystemExit(f"error: {key} output dim {out_f} != hidden_size {hidden}")
        if trellis.ndim != 3 or trellis.shape[0] * 16 != in_f or trellis.shape[1] * 16 != out_f:
            raise SystemExit(f"error: {key} trellis shape {tuple(trellis.shape)} does not match in={in_f} out={out_f}")
        words = trellis.shape[-1]
        # 16*K uint16 words per 256-weight tile; half-integer K (mul1) gives 8 mod 16
        if words % 8 != 0:
            raise SystemExit(f"error: {key} unsupported trellis width {words}")
        Kf = words / 16
        if abs(Kf * 2 - round(Kf * 2)) > 1e-9:
            raise SystemExit(f"error: {key} unsupported bitrate K={Kf}")
        K = int(Kf) if float(Kf).is_integer() else Kf
        codebook = "3inst"
        if "mul1" in device_tensors:
            codebook = "mul1"
        elif "mcg" in device_tensors:
            codebook = "mcg"

        # Dequantize original weight, shape [in_features, out_features]
        lin = LinearEXL3(None, in_f, out_f, suh=suh, svh=svh, trellis=trellis,
                         mul1=device_tensors.get("mul1"), mcg=device_tensors.get("mcg"))
        w_old = lin.get_weight_tensor().float()
        del lin
        torch.cuda.empty_cache()

        # Apply W' = W - s * B @ B.T @ W, or undo:
        # W = W' + s/(1-s) * B @ B.T @ W' (in exl3 [in, out] orientation)
        B, s = edit_tensors[block]
        w_old_d = w_old.double()
        if args.undo:
            alpha = s / (1.0 - s)
            w_new = (w_old_d + alpha * (w_old_d @ B) @ B.T).float().contiguous()
        else:
            w_new = (w_old_d - s * (w_old_d @ B) @ B.T).float().contiguous()
        proj_old = (B.T @ w_old_d.T).norm().item()  # float64 B^T W_old
        proj_tgt = (B.T @ w_new.double().T).norm().item()  # target projection after edit/undo
        # Normalize metrics to the ORIGINAL (un-edited) refusal component:
        # apply: input is original; undo: input is edited, original = input/|1-s|
        proj_orig = proj_old / abs(1.0 - s) if args.undo else proj_old

        w_ref = w_new.clone()
        H_data = {
            "H": torch.empty((in_f, in_f), dtype=torch.float32, device="meta"),
            "device": device,
            "first_key": key,
            "count": 0,
            "num_total": 0,
        }
        qa = {
            "seed": block * 1000 + CANDIDATE_SUFFIXES.index(suffix),
            "K": K,
            "devices": [device],
            "apply_out_scales": {"auto": None, "always": True, "never": False}[args.out_scales],
        }
        if codebook == "mul1":
            qa["mul1"] = True
        elif codebook == "mcg":
            qa["mcg"] = True
        _, proxy_err, out_t = quantize_exl3(w_new, H_data, qa, False, verbose=False)
        del w_new
        torch.cuda.empty_cache()

        # Result must have exactly the same core tensors + codebook marker as the source
        expected_markers = set(MARKER_SUBKEYS) & set(tensors)
        got_markers = set(MARKER_SUBKEYS) & set(out_t)
        if got_markers != expected_markers:
            raise SystemExit(f"error: {key} codebook marker mismatch: source {expected_markers}, new {got_markers}")
        for sub in CORE_SUBKEYS + MARKER_SUBKEYS:
            if sub in tensors:
                if sub not in out_t:
                    raise SystemExit(f"error: {key} missing output tensor {sub}")
                if tuple(out_t[sub].shape) != tuple(tensors[sub].shape) or out_t[sub].dtype != tensors[sub].dtype:
                    raise SystemExit(
                        f"error: {key}.{sub} shape/dtype changed: "
                        f"{tuple(tensors[sub].shape)}/{tensors[sub].dtype} -> "
                        f"{tuple(out_t[sub].shape)}/{out_t[sub].dtype}"
                    )

        # Verify requantization quality on the GPU before writing
        lin2 = LinearEXL3(
            None, in_f, out_f,
            suh=out_t["suh"].to(device), svh=out_t["svh"].to(device), trellis=out_t["trellis"].to(device),
            mul1=out_t["mul1"].to(device) if "mul1" in out_t else None,
            mcg=out_t["mcg"].to(device) if "mcg" in out_t else None,
        )
        w_newq = lin2.get_weight_tensor().float()
        del lin2
        rel_err = ((w_newq - w_ref).norm() / w_ref.norm()).item()
        proj_new = (B.T @ w_newq.double().T).norm().item()
        # apply: fraction of original refusal component retained (target |1-s| = 0.15)
        # undo : fraction of original refusal component restored (target 1.0)
        retained = proj_new / proj_orig
        proj_err = ((B.T @ (w_newq - w_ref).double().T).norm() / proj_orig).item()
        del w_old, w_old_d, w_ref, w_newq
        torch.cuda.empty_cache()

        # Patch the copied shards in place
        for sub in CORE_SUBKEYS + MARKER_SUBKEYS:
            if sub in out_t:
                patch_tensor_in_place(shard(sub), f"{key}.{sub}", out_t[sub])

        ratio_label = "restored" if args.undo else "retained"
        line = (f"{'undo ' if args.undo else ''}block {block:2d} layer {layer:2d} {suffix:<24} "
                f"K={str(K):<3} {codebook:<5} "
                f"in={in_f:4d} out={out_f:4d} rel_err={rel_err:.4e} proxy={proxy_err:.2e} "
                f"{ratio_label}={retained:.5f} proj_err={proj_err:.5f} ({time.time() - t0:.1f}s)")
        log(line, logfh)
        res = {
            "block": block, "layer": layer, "key": key, "K": K, "codebook": codebook,
            "rel_err": rel_err, "proxy_err": proxy_err, "proj_err": proj_err,
        }
        res[ratio_label] = retained
        results.append(res)
        n_done += 1

    elapsed = time.time() - started
    max_proj_err = max(r["proj_err"] for r in results)
    if args.undo:
        ratio_min = min(r["restored"] for r in results)
        ratio_max = max(r["restored"] for r in results)
        summary = (f"Undone: {len(results)}/{len(targets)} tensors in {elapsed:.1f}s | "
                   f"restored {ratio_min:.4f}..{ratio_max:.4f} (target 1.0) | "
                   f"max proj_err {max_proj_err:.5f} ({100 * max_proj_err:.2f}% of original component)")
    else:
        ratio_min = min(r["retained"] for r in results)
        ratio_max = max(r["retained"] for r in results)
        summary = (f"Done: {len(results)}/{len(targets)} tensors in {elapsed:.1f}s | "
                   f"retained {ratio_min:.4f}..{ratio_max:.4f} | max proj_err {max_proj_err:.5f} ({100 * max_proj_err:.2f}%)")
    log(summary, logfh)
    logfh.close()

    marker = {
        "operation": "undo" if args.undo else "apply",
        "applied_at" if not args.undo else "undone_at": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "source_model_dir": os.path.abspath(args.src),
        "target_model_dir": os.path.abspath(target_dir),
        "in_place": bool(args.in_place),
        "edit_file": EDIT_FILENAME,
        "strength": 1.15,
        "blocks": [args.first_block, args.last_block],
        "out_scales_mode": args.out_scales,
        "tensors_edited": len(results),
        "tensors_planned": len(targets),
        "original_backup": (None if saved_manifest is None else {
            "manifest": ORIGINAL_MANIFEST,
            "bin": ORIGINAL_BIN,
            "bytes": saved_manifest["size"],
            "entries": saved_manifest["entry_count"],
            "format": BACKUP_FORMAT,
        }),
        "exllamav3_version": exl3_version,
        "torch_version": torch.__version__,
        "summary": summary,
        "results": results,
    }
    marker_name = "undone.json" if args.undo else MARKER_FILE
    with open(os.path.join(art_dir, marker_name), "w") as f:
        json.dump(marker, f, indent=2)

    if args.undo:
        readme = (
            "This directory is an EXL3 quantization derived from an uncensored\n"
            "NemoChonk model with apply_nemochonk_edit.py --undo: the OpenUncensored\n"
            "directional-ablation edit (W' = W - s * B @ B.T @ W, s = 1.15, blocks 8..35)\n"
            "was inverted on the 72 dense residual writers:\n\n"
            f"    W = W' + s/(1-s) * B @ B.T @ W'   ({len(results)} tensors)\n\n"
            "This is a lossy requantization back to the original bitrates/codebooks; it is\n"
            "an approximation of the pre-edit quant, not a bit-exact copy. If the original\n"
            "base quant is available, prefer using that directly.\n\n"
            "Per-tensor metrics are in undo_log.txt and undone.json.\n"
        )
    else:
        readme = (
            "This directory is an EXL3 quantization of mistralai/NemoChonk-Nano-95B-A7B-Preview\n"
            "with the OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored directional-ablation\n"
            "edit applied (W' = W - s * B @ B.T @ W, s = 1.15, blocks 8..35).\n\n"
            f"Edited tensors: {len(results)} (dense residual writers only: mixer.o_proj,\n"
            "ffn.shared_w2, ffn.routed_expert_up_proj). Routed experts, vision tower, router,\n"
            "MTP drafter and all other tensors are unchanged from the source quant.\n\n"
            "Reproduce with uncensored_edit/apply_nemochonk_edit.py and the bundled\n"
            "abliteration_edit.safetensors; per-tensor metrics are in apply_log.txt and applied.json.\n\n"
            + ("A raw backup of the original edited tensors is in original_tensors.{bin,json};\n"
               "run apply_nemochonk_edit.py --undo for a bit-exact restore of the source quant.\n\n"
               if saved_manifest else
               "No original-tensor backup was saved (--no-save-original); --undo will be approximate.\n\n")
            + "Sampling recommended by OpenUncensored (Mistral): temperature 1.0, top_p 1.0, min_p 0.005.\n"
        )
    with open(os.path.join(art_dir, "README.txt"), "w") as f:
        f.write(readme)
    print(f"Artifacts written to {art_dir}/")
    return 0


_DST_FOR_ERROR_REPORT = None


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        if _DST_FOR_ERROR_REPORT and os.path.isdir(_DST_FOR_ERROR_REPORT):
            d = os.path.join(_DST_FOR_ERROR_REPORT, "uncensored_edit")
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "INCOMPLETE.txt"), "w") as f:
                f.write("Run was interrupted; this directory is only partially edited.\n")
        sys.exit(130)
    except SystemExit:
        raise
    except BaseException as e:
        if _DST_FOR_ERROR_REPORT and os.path.isdir(_DST_FOR_ERROR_REPORT):
            import traceback
            d = os.path.join(_DST_FOR_ERROR_REPORT, "uncensored_edit")
            os.makedirs(d, exist_ok=True)
            with open(os.path.join(d, "INCOMPLETE.txt"), "w") as f:
                f.write("Run failed; this directory is only partially edited and NOT usable.\n")
                f.write(f"{type(e).__name__}: {e}\n\n")
                f.write(traceback.format_exc())
        raise
