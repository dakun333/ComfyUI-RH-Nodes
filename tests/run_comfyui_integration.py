"""Manual real-ComfyUI smoke test using an isolated temporary base directory."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comfyui", type=Path, required=True)
    args = parser.parse_args()
    comfyui = args.comfyui.resolve()
    if not (comfyui / "folder_paths.py").is_file():
        raise ValueError(f"Not a ComfyUI directory: {comfyui}")

    with tempfile.TemporaryDirectory(prefix="rh-nodes-comfy-") as directory:
        work = Path(directory)
        sys.path.insert(0, str(comfyui))
        sys.argv = [
            sys.argv[0],
            "--cpu",
            "--base-directory",
            str(work),
        ]
        import comfy.options
        comfy.options.enable_args_parsing()
        spec = importlib.util.spec_from_file_location(
            "comfyui_rh_nodes_integration",
            ROOT / "__init__.py",
            submodule_search_locations=[str(ROOT)],
        )
        assert spec and spec.loader
        package = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = package
        spec.loader.exec_module(package)

        expected = {
            "RCMRobustMaskedColorMatch",
            "RCMCoreFeatherMask",
            "OPR_LargeObjectMask",
            "OPR_RestrictedComposite",
            "OPR_RestoreOriginalPixels",
            "OPR_LoadImageICC",
            "OPR_SaveImageICC",
            "OPR_SaveImagePrecision",
            "OPR_DiagnosticSteps",
            "MekajikiUnMult",
            "MekajikiMaskedUnMult",
            "SeedreamLayerColorReuseV64",
            "SeedreamLayerColorReuseV64Fast",
            "SeedreamV64LoadAlignedLayers",
            "SharedColorBroadbandDestripe",
            "CorridorKey2Matting",
            "PureLightMatting",
            "Y367CF1ProtectedDestripe",
            "CorridorKey2Native",
            "VRMBG3V6Loader",
            "VRMBG3V6Matting",
            "VRMBG3V6LoadVideo",
            "VRMBG3V6SaveVideo",
            "VRMBG3V6MattingVideo",
            "TransparentCanvasSplit",
            "TransparentCanvasParticleReorder",
        }
        registered = set(package.NODE_CLASS_MAPPINGS)
        if not expected <= registered:
            raise RuntimeError(
                f"Missing nodes: {sorted(expected - registered)}; "
                f"import errors: {package._IMPORT_ERRORS}"
            )

        import folder_paths
        import torch

        from utils.extra_config import load_extra_path_config
        loader = package.NODE_CLASS_MAPPINGS["VRMBG3V6Loader"]
        vrmbg = importlib.import_module(package.__name__ + ".node_families.vrmbg3_v6.nodes")
        loader.INPUT_TYPES()  # Populate the native file-list cache before adding paths.
        external = work / "external-model-drive"
        checkpoint = external / "matting" / vrmbg.DEFAULT_MODEL_NAME
        checkpoint.parent.mkdir(parents=True)
        checkpoint.write_bytes(b"path resolution test only, not model weights")
        config = work / "extra_model_paths.yaml"
        config.write_text(
            "shared_models:\n  base_path: external-model-drive\n  checkpoints: .\n",
            encoding="utf-8",
        )
        load_extra_path_config(str(config))
        relative_name = "matting/" + checkpoint.name
        fields = loader.INPUT_TYPES()["required"]["model_name"]
        if fields[1]["default"] != relative_name or relative_name not in fields[0]:
            raise RuntimeError("VRMBG3 did not discover the extra checkpoints path")
        if loader().load()[0].path != checkpoint.resolve():
            raise RuntimeError("VRMBG3 old bare filename did not resolve in the extra path")
        if loader().load(relative_name)[0].path != Path(folder_paths.get_full_path("checkpoints", relative_name)).resolve():
            raise RuntimeError("VRMBG3 does not match native checkpoints resolution")
        if loader.IS_CHANGED(checkpoint.name) != (checkpoint.stat().st_size, checkpoint.stat().st_mtime_ns):
            raise RuntimeError("VRMBG3 cache identity does not match the resolved checkpoint")

        split_cls = package.NODE_CLASS_MAPPINGS['TransparentCanvasSplit']
        reorder_cls = package.NODE_CLASS_MAPPINGS['TransparentCanvasParticleReorder']
        sprites = torch.zeros(2, 32, 48, 4)
        sprites[:, 4:12, 4:12] = torch.tensor([.8, .2, .1, 1.])
        sprites[:, 20:28, 36:44] = torch.tensor([.1, .6, .8, 1.])
        pieces, layout = split_cls.execute(sprites, {'mode': '粒子型', 'alpha_threshold': 193, 'padding': 0}, full_canvas=True).result
        ordered = reorder_cls.execute(pieces, [layout], [1.]).result[0]
        if len(ordered) != 4 or not torch.equal(ordered[0] + ordered[1], sprites[:1]):
            raise RuntimeError('Transparent particle split/reorder roundtrip failed')
        grid = split_cls.execute(sprites[:1], {'mode': '网格型', 'rows': 2, 'columns': 2}).result[0]
        if len(grid) != 4 or not torch.equal(grid[0], sprites[:1, :16, :24]):
            raise RuntimeError('Transparent grid split failed')
        yy, xx = np.mgrid[:160, :192]
        direction = np.array([.3, -.6, .8]); direction /= np.linalg.norm(direction)
        waves = np.cos(2*np.pi*48*xx/192) + .7*np.cos(2*np.pi*48*yy/160)
        stripes = torch.from_numpy(np.rint(150 + 3.5*waves[..., None]*direction).astype(np.float32)/255)[None]
        for node_id in ("Y367CF1ProtectedDestripe",):
            cls = package.NODE_CLASS_MAPPINGS[node_id]
            if "Protected" in node_id:
                schema = cls.define_schema()
                if schema.category != "RH-Nodes/restore" or len(schema.outputs) != 3:
                    raise RuntimeError("Y367 V3 schema changed")
                y367_result = cls.execute(stripes, orientation="both").result
            else:
                y367_result = cls().process(stripes, orientation="both")
            if y367_result[0].shape != stripes.shape or not torch.isfinite(y367_result[0]).all():
                raise RuntimeError("Y367 returned invalid output")

        light = package.NODE_CLASS_MAPPINGS["PureLightMatting"]()
        glow = torch.zeros(2, 16, 24, 3)
        glow[:, 4:12, 6:18] = torch.tensor([.04, .2, .08])
        result = light.matte(glow, auto_background=False, processing_device="cpu")
        torch.testing.assert_close(result[0] * result[1][..., None], glow)
        from comfy_api.latest import Types, InputImpl
        from fractions import Fraction
        source_video = InputImpl.VideoFromComponents(Types.VideoComponents(
            images=glow, frame_rate=Fraction(30000, 1001), metadata={"test": "matting"}))
        video_result = light.matte(video=source_video, output_mode="video", auto_background=False, processing_device="cpu")
        video_components = video_result[5].get_components()
        if video_components.frame_rate != Fraction(30000, 1001) or video_components.images.shape != (2, 16, 24, 4):
            raise RuntimeError("Pure-light VIDEO lost frame rate or RGBA")
        if not torch.equal(video_components.alpha, video_components.images[..., 3]):
            raise RuntimeError("Pure-light VIDEO alpha differs from RGBA")

        input_directory = work / "input"
        output_directory = work / "output"
        input_directory.mkdir(exist_ok=True)
        output_directory.mkdir(exist_ok=True)
        folder_paths.set_input_directory(str(input_directory))
        folder_paths.set_output_directory(str(output_directory))

        image = np.zeros((64, 64, 3), dtype=np.uint8)
        image[..., 0] = np.arange(64, dtype=np.uint8)[None, :] + 55
        image[..., 1] = np.arange(64, dtype=np.uint8)[:, None] + 60
        image[..., 2] = 90
        Image.fromarray(image).save(input_directory / "source.png")

        loaded, profile = package.NODE_CLASS_MAPPINGS["OPR_LoadImageICC"]().load(
            "source.png"
        )
        cleaned, report = package.NODE_CLASS_MAPPINGS[
            "SharedColorBroadbandDestripe"
        ]().process(loaded.repeat(2, 1, 1, 1), auto_scale=True)
        if cleaned.shape != (2, 64, 64, 3) or len(json.loads(report)["frames"]) != 2:
            raise RuntimeError("Destripe returned unexpected batch outputs")
        # Exercise the real standard LoadImage -> destripe -> SaveImage alpha path.
        import nodes as comfy_nodes
        saved_sprites = comfy_nodes.SaveImage().save_images(torch.cat(ordered), filename_prefix='e2e/particles')
        sprite_entry = saved_sprites['ui']['images'][0]
        with Image.open(output_directory / sprite_entry['subfolder'] / sprite_entry['filename']) as png:
            if png.mode != 'RGBA' or not np.array_equal(np.asarray(png)[..., 3], np.rint(ordered[0][0, ..., 3].numpy() * 255).astype(np.uint8)):
                raise RuntimeError('Transparent sprite Alpha save failed')
        bbox_image = torch.full((1, 64, 96, 3), .5)
        bbox_mask = torch.zeros_like(bbox_image)
        bbox_mask[:, 16:48, 48:80] = 1
        _, bbox_crop, bbox_info, _, _ = package.NODE_CLASS_MAPPINGS["BBoxMaskToReferenceImage"]().make_reference(
            bbox_image, bbox_mask, target_area=64 * 96, allow_upscale=False)
        bbox_outputs = package.NODE_CLASS_MAPPINGS["BBoxRestoreCropToCanvas"]().restore(
            bbox_crop, bbox_info, background="white")
        expected_region = torch.zeros((1, 64, 96))
        expected_region[:, 16:48, 48:80] = 1
        if not torch.equal(bbox_outputs[4], expected_region):
            raise RuntimeError("BBOX crop-region diagnostic has incorrect placement")
        if not torch.all(bbox_outputs[1] == 1):
            raise RuntimeError("BBOX test needs an opaque canvas to distinguish region from alpha")
        from comfy_extras.nodes_mask import MaskToImage
        mask_image, = MaskToImage.execute(bbox_outputs[4]).result
        saved_bbox_mask = comfy_nodes.SaveImage().save_images(mask_image, filename_prefix="bbox_region/mask")
        bbox_entry = saved_bbox_mask["ui"]["images"][0]
        with Image.open(output_directory / bbox_entry["subfolder"] / bbox_entry["filename"]) as saved_mask:
            np.testing.assert_array_equal(np.asarray(saved_mask)[..., 0], expected_region[0].numpy() * 255)
        ai = torch.zeros((1, 96, 96, 3), dtype=torch.float32)
        ai[:, 24:72, 24:72] = torch.tensor((.2, .5, .8))
        changed_reference = ai.clone()
        changed_reference[:, 24:72, 24:72] = torch.tensor((.8, .1, .2))
        v08 = package.NODE_CLASS_MAPPINGS["CCROcclusionColorRestoreAdvancedV08"]
        v08_options = {name: field[1]["default"]
                       for name, field in v08.INPUT_TYPES()["required"].items()
                       if name not in {"ai_image", "reference_image"}}
        fallback = v08().restore(ai, changed_reference, **v08_options)
        if not torch.equal(fallback[0], ai) or "skipped_low_similarity" not in fallback[6]:
            raise RuntimeError("V0.8 low-similarity bypass did not preserve the AI image")
        saved_fallback = comfy_nodes.SaveImage().save_images(fallback[0], filename_prefix="v08_fallback/result")
        fallback_entry = saved_fallback["ui"]["images"][0]
        if not (output_directory / fallback_entry["subfolder"] / fallback_entry["filename"]).is_file():
            raise RuntimeError("V0.8 bypass did not continue to downstream SaveImage")
        blank = torch.zeros_like(ai)
        foreground_fallback = v08().restore(blank, blank, **v08_options)
        if not torch.equal(foreground_fallback[0], blank) or "skipped_low_foreground" not in foreground_fallback[6]:
            raise RuntimeError("V0.8 low-foreground bypass did not preserve the AI image")
        saved_blank = comfy_nodes.SaveImage().save_images(foreground_fallback[0], filename_prefix="v08_fallback/blank")
        blank_entry = saved_blank["ui"]["images"][0]
        if not (output_directory / blank_entry["subfolder"] / blank_entry["filename"]).is_file():
            raise RuntimeError("V0.8 low-foreground bypass did not continue to downstream SaveImage")
        y, x = np.mgrid[:192, :320]
        color = np.array([.35, -.5, .8]); color /= np.linalg.norm(color)
        transparent = np.empty((192, 320, 4), dtype=np.uint8)
        transparent[..., :3] = np.rint(150 + 3.5*np.cos(2*np.pi*x/12 + .2*np.sin(y/25))[:, :, None]*color)
        transparent[..., 3] = 0
        transparent[24:168, 24:296, 3] = 255
        transparent[20:24, 24:296, 3] = 77
        transparent[168:172, 24:296, 3] = 77
        transparent[:4, :256, 3] = np.arange(256, dtype=np.uint8)
        Image.fromarray(transparent).save(input_directory / "transparent.png")
        rgb, mask = comfy_nodes.LoadImage().load_image("transparent.png")
        cleaned_rgba, report = package.NODE_CLASS_MAPPINGS[
            "SharedColorBroadbandDestripe"
        ]().process(rgb, mask=mask, auto_scale=True)
        if json.loads(report)["frames"][0]["status"] != "processed_not_quality_approved":
            raise RuntimeError("Transparent destripe did not process the typical input")
        saved_rgba = comfy_nodes.SaveImage().save_images(cleaned_rgba, filename_prefix="transparent/result")
        entry = saved_rgba["ui"]["images"][0]
        with Image.open(output_directory / entry["subfolder"] / entry["filename"]) as output_rgba:
            if output_rgba.mode != "RGBA":
                raise RuntimeError("Standard SaveImage did not save RGBA")
            np.testing.assert_array_equal(np.asarray(output_rgba)[..., 3], transparent[..., 3])
        layer_folder = input_directory / "layers"
        layer_folder.mkdir()
        Image.fromarray(image).convert("RGBA").save(layer_folder / "layer_1.png")
        layers, masks, _ = package.NODE_CLASS_MAPPINGS[
            "SeedreamV64LoadAlignedLayers"
        ]().load("layers")
        for node_id in ("SeedreamLayerColorReuseV64", "SeedreamLayerColorReuseV64Fast"):
            result = package.NODE_CLASS_MAPPINGS[node_id]().correct_and_reuse(
                [loaded], [layers], normalize_alpha_levels=[False], image_masks=[masks]
            )
            if len(result) != 8 or result[7].shape != (1, 64, 64, 4):
                raise RuntimeError("Seedream layer reuse returned unexpected outputs")
        restored = package.NODE_CLASS_MAPPINGS[
            "OPR_RestoreOriginalPixels"
        ]().restore(loaded, loaded, capture_steps=False)
        unmult_rgba, unmult_alpha = package.NODE_CLASS_MAPPINGS[
            "MekajikiUnMult"
        ]().apply(loaded, auto_background=False)
        if unmult_rgba.shape != (1, 64, 64, 4) or unmult_alpha.shape != (
            1,
            64,
            64,
        ):
            raise RuntimeError("UnMult returned unexpected output shapes")
        guided_rgba, guided_alpha = package.NODE_CLASS_MAPPINGS[
            "MekajikiMaskedUnMult"
        ]().apply(loaded, unmult_alpha)
        if guided_rgba.shape != (1, 64, 64, 4) or not torch.equal(
            guided_alpha, unmult_alpha
        ):
            raise RuntimeError("Mask-Guided UnMult returned unexpected outputs")
        overflow_image = torch.zeros((1, 64, 64, 3))
        overflow_image[:, 20:44, 20:44] = torch.tensor([0.8, 0.4, 0.1])
        overflow_mask = torch.zeros((1, 64, 64))
        overflow_mask[:, 20:44, 20:44] = 0.2
        adjusted_rgba, adjusted_alpha = package.NODE_CLASS_MAPPINGS[
            "MekajikiMaskedUnMult"
        ]().apply(overflow_image, overflow_mask, allow_alpha_adjustment=True)
        if not torch.equal(adjusted_rgba[..., 3], adjusted_alpha):
            raise RuntimeError("Adjusted RGBA and alpha outputs differ")
        if not 0 < float((adjusted_alpha - overflow_mask).max()) <= 43 / 255 + 1e-7:
            raise RuntimeError("Alpha adjustment did not respect its increase cap")
        support = torch.zeros((1, 64, 64), dtype=torch.float32)
        saved = package.NODE_CLASS_MAPPINGS["OPR_SaveImagePrecision"]().save(
            restored[0], support, "e2e/result", "16bit", icc_profile=profile
        )
        entry = saved["ui"]["images"][0]
        output = output_directory / entry["subfolder"] / entry["filename"]
        if not output.is_file():
            raise RuntimeError(f"Output was not written: {output}")
        raw = output.read_bytes()
        if raw[:8] != b"\x89PNG\r\n\x1a\n" or raw[24] != 16:
            raise RuntimeError("Save Precision did not write a 16-bit PNG")
        with Image.open(output) as saved_image:
            if saved_image.size != (64, 64):
                raise RuntimeError(f"Unexpected saved size: {saved_image.size}")
        print(
            json.dumps(
                {"registered_nodes": len(registered), "output_written": True,
                  "standard_transparent_png_roundtrip": True,
                  "vrmbg_extra_model_paths_resolved": True,
                  "reference_v08_low_similarity_fallback_saved": True,
                  "reference_v08_low_foreground_fallback_saved": True,
                  "bbox_crop_region_mask_saved": True,
                  "y367_cf1_protected_executed": True,
                  "transparent_canvas_split_reorder_alpha_saved": True}
            )
        )


if __name__ == "__main__":
    main()
