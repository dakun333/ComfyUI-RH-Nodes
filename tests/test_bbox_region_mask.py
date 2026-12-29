"""Geometric crop-region masks on working, un-stretched and unpadded canvases."""
import importlib.util
from pathlib import Path
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('bbox_region_mask_tests', ROOT / 'node_families/bbox_mask_reference/nodes.py')
bbox = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bbox)


def crop_info(canvas, rectangles):
    return {'version': 1, 'items': [
        {'canvas_size_wh': list(canvas), 'bbox_xywh': list(rect), 'crop_size_wh': list(rect[2:])}
        for rect in rectangles
    ]}


class BBoxRegionMaskTests(unittest.TestCase):
    def test_region_is_full_rectangle_independent_of_alpha_and_background(self):
        crop = torch.zeros((1, 16, 32, 4))
        crop[..., :3] = .7
        crop[:, :, 16:, 3] = .25
        info = crop_info((96, 64), [(16, 32, 32, 16)])
        expected = torch.zeros((1, 64, 96))
        expected[:, 32:48, 16:48] = 1
        for background in ('alpha', 'black', 'white', 'custom'):
            with self.subTest(background=background):
                restored, alpha, working, working_alpha, mask = bbox.BBoxRestoreCropToCanvas().restore(
                    crop, info, background=background, custom_color='#336699')
                self.assertTrue(torch.equal(mask, expected))
                self.assertTrue(torch.equal(working[:, 32:48, 16:48], crop))
                self.assertTrue(torch.equal(restored, working))
                self.assertTrue(torch.equal(alpha, working_alpha))
                self.assertEqual(mask.dtype, restored.dtype)
                self.assertEqual(mask.device, restored.device)
                self.assertFalse(torch.equal(mask, alpha))

    def test_batch_rectangles_at_different_positions_and_canvas_edges(self):
        crop = torch.ones((2, 16, 32, 3))
        info = crop_info((96, 64), [(0, 0, 32, 16), (64, 48, 32, 16)])
        outputs = bbox.BBoxRestoreCropToCanvas().restore(crop, info)
        expected = torch.zeros((2, 64, 96))
        expected[0, :16, :32] = 1
        expected[1, 48:, 64:] = 1
        self.assertTrue(torch.equal(outputs[4], expected))
        self.assertEqual(bbox.BBoxRestoreCropToCanvas.RETURN_NAMES,
                         ('restored_image', 'alpha_mask', 'working_image_16', 'working_alpha_mask', 'crop_region_mask'))

    def test_inverse_stretch_keeps_binary_pixel_center_position(self):
        crop = torch.ones((1, 16, 16, 3))
        info = crop_info((64, 48), [(16, 16, 16, 16)])
        stretch = {'version': 1, 'working_size_wh': [64, 48], 'logical_size_wh': [61, 45],
                   'alignment_mode': 'stretch'}
        restored, _, working, _, mask = bbox.BBoxRestoreCropToCanvas().restore(crop, info, stretch_info=stretch)
        source_x = torch.floor((torch.arange(61) + .5) * 64 / 61).long()
        source_y = torch.floor((torch.arange(45) + .5) * 48 / 45).long()
        expected = ((source_y[:, None] >= 16) & (source_y[:, None] < 32)
                    & (source_x[None, :] >= 16) & (source_x[None, :] < 32)).float()[None]
        self.assertTrue(torch.equal(mask, expected))
        self.assertEqual(tuple(mask.shape), tuple(restored.shape[:3]))
        self.assertEqual(tuple(working.shape), (1, 48, 64, 4))
        self.assertTrue(torch.all((mask == 0) | (mask == 1)))

    def test_pad_gray_removes_padding_and_clips_region_at_logical_edge(self):
        crop = torch.ones((1, 16, 16, 3))
        info = crop_info((64, 48), [(48, 32, 16, 16)])
        stretch = {'version': 1, 'working_size_wh': [64, 48], 'logical_size_wh': [61, 45],
                   'alignment_mode': 'pad_gray'}
        outputs = bbox.BBoxRestoreCropToCanvas().restore(crop, info, stretch_info=stretch)
        expected = torch.zeros((1, 45, 61))
        expected[:, 32:, 48:] = 1
        self.assertTrue(torch.equal(outputs[4], expected))
        self.assertEqual(int(outputs[4].sum()), 13 * 13)
        self.assertEqual(tuple(outputs[4].shape), tuple(outputs[0].shape[:3]))

    def test_real_reference_metadata_roundtrip_in_both_alignment_modes(self):
        image = torch.ones((1, 95, 131, 3)) * .5
        mask = torch.zeros_like(image)
        mask[:, 43:84, 72:123] = 1
        for mode in ('stretch', 'pad_gray'):
            with self.subTest(mode=mode):
                _, crop, info, _, stretch = bbox.BBoxMaskToReferenceImage().make_reference(
                    image, mask, target_area=95 * 131, allow_upscale=False, alignment_mode=mode)
                outputs = bbox.BBoxRestoreCropToCanvas().restore(crop, info, background='white', stretch_info=stretch)
                self.assertEqual(tuple(outputs[4].shape), tuple(outputs[0].shape[:3]))
                self.assertGreater(int(torch.count_nonzero(outputs[4])), 0)
                self.assertTrue(torch.all((outputs[4] == 0) | (outputs[4] == 1)))
                self.assertTrue(torch.all(outputs[1] == 1))
                self.assertFalse(torch.equal(outputs[4], outputs[1]))


if __name__ == '__main__':
    unittest.main()
