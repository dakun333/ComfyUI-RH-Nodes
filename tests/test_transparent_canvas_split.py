"""Dependency-light transparent canvas / particle layout contracts."""
import ast
import importlib
import json
from pathlib import Path
import types
import unittest
from unittest.mock import Mock

import torch
import torch.nn.functional as F

from test_native_matting import module_entries, package_context


class TransparentCanvasTests(unittest.TestCase):
    def setUp(self):
        class NodeOutput:
            def __init__(self, *result, ui=None):
                self.result, self.ui = result, ui
        api = types.ModuleType('comfy_api.latest')
        api.io = types.SimpleNamespace(ComfyNode=object, NodeOutput=NodeOutput)
        api.ui = types.SimpleNamespace(PreviewImage=Mock(side_effect=lambda images: images))
        utils = types.ModuleType('comfy.utils')
        utils.repeat_to_batch_size = lambda x, n: x.repeat((n + len(x) - 1) // len(x), *([1] * (x.ndim - 1)))[:n]
        compositing = types.ModuleType('comfy_extras.nodes_compositing')
        compositing.resize_mask = lambda mask, shape: F.interpolate(mask[:, None], size=shape, mode='bilinear', align_corners=False)[:, 0]
        self.context = module_entries({'comfy_api.latest': api, 'comfy.utils': utils,
                                       'comfy_extras.nodes_compositing': compositing})
        self.context.__enter__(); self.addCleanup(self.context.__exit__, None, None, None)
        package_context('rh_transparent_tests', 'transparent_canvas_split')
        self.nodes = importlib.import_module('rh_transparent_tests')
        # package_context creates only a namespace. Execute the module itself.
        spec = importlib.util.spec_from_file_location('rh_transparent_tests.impl', Path(__file__).resolve().parents[1] / 'node_families/transparent_canvas_split/__init__.py')
        self.nodes = importlib.util.module_from_spec(spec); spec.loader.exec_module(self.nodes)

    def image(self, batch=1):
        image = torch.zeros(batch, 32, 48, 4)
        image[:, 4:12, 4:12] = torch.tensor([.8, .2, .1, 1.])
        image[:, 20:28, 36:44] = torch.tensor([.1, .6, .8, 1.])
        return image

    def test_grid_exact_partition_and_batch_order(self):
        image = self.image(2)
        result = self.nodes.TransparentCanvasSplit.execute(image, {'mode': '网格型', 'rows': 2, 'columns': 2})
        self.assertEqual(len(result.result[0]), 8)
        self.assertEqual(result.result[1], '')
        self.assertTrue(torch.equal(result.result[0][0], image[0:1, :16, :24]))
        self.assertTrue(torch.equal(result.result[0][4], image[1:2, :16, :24]))

    def test_auto_grid_separates_transparent_gaps(self):
        result = self.nodes.TransparentCanvasSplit.execute(self.image(), {'mode': '网格型', 'rows': 0, 'columns': 0})
        self.assertGreater(len(result.result[0]), 1)
        self.assertEqual(sum(int(torch.count_nonzero(piece[..., 3])) for piece in result.result[0]), 128)

    def test_particle_layout_reconstructs_source_and_preserves_float_values(self):
        image = self.image()
        result = self.nodes.TransparentCanvasSplit.execute(image, {'mode': '粒子型', 'alpha_threshold': 193, 'padding': 2})
        pieces, layout = result.result
        self.assertEqual(len(pieces), 2)
        frame = json.loads(layout)['frames'][0]
        restored = torch.zeros_like(image)
        for piece, part in zip(pieces, frame['particles']):
            restored += self.nodes._place_piece(piece, 48, 32, part['x'], part['y'])
        self.assertTrue(torch.equal(restored, image))
        reordered = self.nodes.ParticleReorder.execute(pieces, [layout], [1.])
        self.assertEqual(len(reordered.result[0]), 2)
        self.assertTrue(torch.equal(reordered.result[0][0], pieces[0]))
        self.assertIsNotNone(reordered.ui)

    def test_full_canvas_batch_layout_has_same_original_positions(self):
        image = self.image(2)
        result = self.nodes.TransparentCanvasSplit.execute(image, {'mode': '粒子型', 'alpha_threshold': 193, 'padding': 0}, full_canvas=True)
        pieces, layout = result.result
        self.assertEqual(len(pieces), 4)
        self.assertEqual(len(json.loads(layout)['frames']), 2)
        self.assertTrue(all(piece.shape == (1, 32, 48, 4) for piece in pieces))
        self.assertTrue(torch.equal(pieces[0] + pieces[1], image[:1]))
        reordered = self.nodes.ParticleReorder.execute(pieces, [layout], [1.])
        self.assertTrue(torch.equal(reordered.result[0][0] + reordered.result[0][1], image[:1]))

    def test_load_image_mask_is_inverse_alpha_and_repeats_batch(self):
        image = self.image(2)[..., :3]
        mask = 1 - self.image()[..., 3]
        rgba = self.nodes._with_alpha(image, mask)
        self.assertTrue(torch.equal(rgba[..., :3], image))
        self.assertTrue(torch.equal(rgba[..., 3], (1 - mask).expand(2, -1, -1)))

    def test_invalid_empty_particle_and_grid_layout_fail_clearly(self):
        with self.assertRaisesRegex(ValueError, '前景'):
            self.nodes.TransparentCanvasSplit.execute(torch.zeros(1, 16, 16, 4), {'mode': '粒子型', 'alpha_threshold': 193, 'padding': 0})
        with self.assertRaisesRegex(ValueError, '布局'):
            self.nodes.ParticleReorder.execute([self.image()], [''], [1.])
        with self.assertRaisesRegex(ValueError, '像素'):
            self.nodes._equal_edges(2, 3)

    def test_registered_ids_and_category_match_rh(self):
        self.assertEqual(set(self.nodes.NODE_CLASS_MAPPINGS), {'TransparentCanvasSplit', 'TransparentCanvasParticleReorder'})
        source = ast.parse((Path(__file__).resolve().parents[1] / 'node_families/transparent_canvas_split/__init__.py').read_text(encoding='utf-8'))
        cats = [keyword.value.value for call in ast.walk(source) if isinstance(call, ast.Call)
                for keyword in call.keywords if keyword.arg == 'category']
        self.assertEqual(cats, ['RH-Nodes/matting', 'RH-Nodes/matting'])
