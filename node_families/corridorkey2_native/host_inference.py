"""Native CorridorKey inference with ComfyUI-owned model placement."""
from __future__ import annotations
import os
from pathlib import Path
import time
import traceback
import threading

import cv2
import numpy as np
import torch
from comfy import model_management as mm
from comfy.model_patcher import ModelPatcher

from .checkpoint_io import BUNDLE_FORMAT, ensure_checkpoint, load_checkpoint, prepare_runtime
from .color import srgb_to_linear
from .host_dependencies import dependencies
from .model_cache import ModelCache

ROOT = Path(__file__).resolve().parent
RUN_LOCK = threading.Lock()


class ComfyCorridorModule(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net
        self.device = torch.device("cpu")

    def forward(self, *args, **kwargs):
        return self.net(*args, **kwargs)


class ManagedCorridorModel:
    def __init__(self, model, device, memory_required=0, offload_inactive=False):
        self.model = model
        self.patchers = {
            name: ModelPatcher(ComfyCorridorModule(getattr(model, name)),
                               load_device=device, offload_device=torch.device("cpu"))
            for name in ("foundations", "stage1", "stage2")
        }
        self.memory_required = memory_required
        self.offload_inactive = offload_inactive
        # Low-VRAM execution changes module attributes, not weights. Restore
        # their original values before each video, including True -> False.
        attributes = ('low_vram_enc_frame_chunk', 'inference_chunk_tokens',
                      'inference_window_batch', 'inference_strip_batch',
                      'inference_query_chunk_tokens')
        self._inference_defaults = [(module, name, hasattr(module, name), getattr(module, name, None))
                                   for module in model.modules() for name in attributes]

    def prepare_run(self, memory_required, low_vram):
        self.memory_required = memory_required
        self.offload_inactive = low_vram
        for module, name, existed, value in self._inference_defaults:
            if existed:
                setattr(module, name, value)
            elif hasattr(module, name):
                delattr(module, name)
        self.model.eval()

    def set_active(self, *names):
        mm.throw_exception_if_processing_interrupted()
        for name, patcher in self.patchers.items():
            if self.offload_inactive and name not in names:
                mm.unload_model_and_clones(patcher, unload_additional_models=False)
        selected = [self.patchers[name] for name in names]
        # The runtime estimate includes weights; ComfyUI accounts for them itself.
        weights = sum(patcher.model_size() for patcher in selected)
        mm.load_models_gpu(selected, memory_required=max(0, self.memory_required - weights),
                           force_full_load=True)

    def offload(self):
        for patcher in self.patchers.values():
            mm.unload_model_and_clones(patcher, unload_additional_models=False)
            # A loading failure can precede registration in current_loaded_models.
            patcher.detach()
        mm.soft_empty_cache()


def get_managed_model(cache, checkpoint_path, device):
    path = Path(checkpoint_path).resolve()
    stat = path.stat()
    key = (str(path), stat.st_size, stat.st_mtime_ns, str(device))
    if cache.entry is not None and cache.key == key:
        return cache.entry, True
    if cache.entry is not None:
        # A single slot bounds CPU memory; never keep old checkpoints alive.
        cache.entry.offload()
        cache.clear()
    model = load_checkpoint(path, runtime_root=ROOT / 'runtime', device='cpu')
    managed = ManagedCorridorModel(model, device)
    cache.key, cache.entry = key, managed
    return managed, False


def write_frame(path, image):
    np.save(path, np.ascontiguousarray(image), allow_pickle=False)


def run_in_process(directory, images, hint_mask, settings, progress, log_path, *,
                   checkpoint_path, model_cache=None):
    """Write the same float32 result as the old bridge, without a worker or pip."""
    directory = Path(directory)
    start = time.monotonic()
    managed = None
    succeeded = False
    cache = model_cache if model_cache is not None else ModelCache()
    rng = np.random.get_state()

    def status(percent, message):
        mm.throw_exception_if_processing_interrupted()
        progress.update_absolute(percent)
        line = f"[CorridorKey2 {percent}%] {message}"
        print(line, flush=True)
        with Path(log_path).open("a", encoding="utf-8") as log:
            log.write(line + "\n")

    try:
        status(2, "Checking unchanged ComfyUI dependencies")
        versions = dependencies()
        device = mm.get_torch_device()
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("CorridorKey2 requires ComfyUI to use an NVIDIA CUDA GPU.")
        ck = prepare_runtime(ROOT / "runtime")
        status(4, "Checking combined CorridorKey checkpoint")
        downloaded = ensure_checkpoint(checkpoint_path, progress=lambda text: status(4, text))
        n, h, w, _ = images.shape
        model_h = max(1, round(h * settings["model_scale"]))
        model_w = max(1, round(w * settings["model_scale"]))
        clip = directory / "clip"
        clip.mkdir()
        status(7, f"Preparing {n} frames at {w}x{h} as lossless float32 linear arrays")
        for i in range(n):
            mm.throw_exception_if_processing_interrupted()
            rgb = images[i, ..., :3].detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
            linear = srgb_to_linear(np.clip(rgb, 0.0, 1.0))
            if (model_h, model_w) != (h, w):
                linear = cv2.resize(linear, (model_w, model_h), interpolation=cv2.INTER_LANCZOS4)
            write_frame(clip / f"{i:06d}.npy", linear[..., ::-1])
        del rgb, linear
        initial_hint = full_hints = None
        if hint_mask is not None:
            hint_dir = directory / "hints"
            hint_dir.mkdir()
            for i in range(len(hint_mask)):
                mm.throw_exception_if_processing_interrupted()
                hint = hint_mask[i].detach().to(device="cpu", dtype=torch.float32).numpy()
                hint = np.clip(hint, 0.0, 1.0)
                if settings["invert_hint_mask"]:
                    hint = 1.0 - hint
                if (model_h, model_w) != (h, w):
                    hint = cv2.resize(hint, (model_w, model_h), interpolation=cv2.INTER_LANCZOS4)
                write_frame(hint_dir / f"{i:06d}.npy", hint)
            del hint
            if len(hint_mask) == 1:
                initial_hint = str(hint_dir / "000000.npy")
            else:
                full_hints = str(hint_dir)
        cfg = ck.InferenceConfig(
            hann_chunk=settings["hann_chunk"], hann_stride=settings["hann_stride"],
            carry_hint=settings["carry_hint"], hint_quality=settings["hint_quality"],
            carry_hint_quality=settings["hint_quality"], low_vram=settings["low_vram"],
            low_vram_foundation_chunk=1, model_scale=1.0, seed=settings["seed"],
            outputs={"cutout"}, temp_dir=directory / "scratch", frame_dir_fps=settings["fps"],
            frame_dir_linear=True, despill_strength=settings["despill_strength"],
            output_format="exr", exr_dtype="float", sequence_format="npy")
        padded_h = ((model_h + cfg.shape_quantum - 1) // cfg.shape_quantum) * cfg.shape_quantum
        padded_w = ((model_w + cfg.shape_quantum - 1) // cfg.shape_quantum) * cfg.shape_quantum
        estimated_gib = ck.estimate_peak_vram_gb(padded_h * padded_w / 1e6,
                                               min(n, cfg.hann_chunk), cfg.low_vram)
        with torch.cuda.device(device), torch.random.fork_rng(devices=[device.index]):
            torch.random.default_generator.manual_seed(settings["seed"])
            torch.cuda.manual_seed(settings["seed"])
            np.random.seed(settings["seed"])
            status(12, "Preparing reusable CorridorKey models for ComfyUI management")
            load_start = time.monotonic()
            managed, reused = get_managed_model(cache, checkpoint_path, device)
            model = managed.model
            managed.prepare_run(int((estimated_gib * 1.1 + .3) * 1024**3), cfg.low_vram)
            model_load_seconds = time.monotonic() - load_start
            status(20, "Reusing cached CorridorKey models" if reused else "Loaded CorridorKey checkpoint on CPU")
            torch.cuda.reset_peak_memory_stats(device)
            status(30, "Running CorridorKey in the ComfyUI process")
            outputs = directory / "predictions"
            ck.run_inference(model, str(clip), str(outputs), cfg, ck.WriterConfig(),
                initial_hint_path=initial_hint, hint_video_path=full_hints,
                model_management=managed,
                progress=lambda done, total: status(30 + int(60 * done / total),
                    f"Rendering foreground + alpha: {done}/{total}"),
                check_interrupt=mm.throw_exception_if_processing_interrupted)
            peak_vram = torch.cuda.max_memory_allocated(device) / 1024**3
        for path in clip.glob("*.npy"):
            path.unlink()
        frames = sorted((outputs / "clip_cutout_npy").glob("cutout_*.npy"))
        if len(frames) != n:
            raise RuntimeError(f"Output frame count mismatch: expected {n}, received {len(frames)}")
        result = np.lib.format.open_memmap(directory / "linear_rgba.npy", mode="w+",
                                          dtype=np.float32, shape=(n, h, w, 4))
        try:
            for i, path in enumerate(frames):
                mm.throw_exception_if_processing_interrupted()
                bgra = np.load(path, allow_pickle=False)
                if bgra.shape != (model_h, model_w, 4) or not np.isfinite(bgra).all():
                    raise RuntimeError(f"Invalid prediction frame: {path}")
                if (model_h, model_w) != (h, w):
                    bgra = cv2.resize(bgra, (w, h), interpolation=cv2.INTER_LANCZOS4)
                result[i, ..., :3] = bgra[..., [2, 1, 0]]
                result[i, ..., 3] = np.clip(bgra[..., 3], 0.0, 1.0)
                path.unlink()
            result.flush()
        finally:
            result._mmap.close()
            del result
        report = {"model": "CorridorKey 2.0", "frames": n, "width": w, "height": h,
            "inference_input_width": model_w, "inference_input_height": model_h,
            "elapsed_seconds": round(time.monotonic() - start, 2),
            "peak_gpu_allocated_gib": round(peak_vram, 3), "settings": settings,
            "versions": versions, "downloaded_assets": downloaded,
            "execution_mode": "comfyui_process", "model_management": "ModelPatcher",
            "model_reused": reused, "model_load_seconds": round(model_load_seconds, 3),
            "model_lifecycle": "retain models; ComfyUI manages residency on demand",
            "process_id": os.getpid(), "device": str(device),
            "checkpoint": str(checkpoint_path), "checkpoint_format": BUNDLE_FORMAT,
            "original_weight_files_required": False,
            "foreground": "predicted clean RGB, straight/unassociated alpha",
            "internal_result": "float32 scene-linear RGBA arrays, no quantization",
            "comfy_images": "sRGB float32 clipped to [0,1]; alpha=foreground coverage"}
        status(95, "Inference complete; reusable models retained under ComfyUI management")
        succeeded = True
        return report
    except BaseException as exc:
        with Path(log_path).open("a", encoding="utf-8") as log:
            traceback.print_exc(file=log)
        # ComfyUI retains exceptions for reporting; completed forward frames must
        # not keep CUDA activations alive after an OOM or cancellation.
        traceback.clear_frames(exc.__traceback__)
        raise
    finally:
        try:
            if managed is not None and not succeeded:
                managed.offload()
        finally:
            np.random.set_state(rng)
