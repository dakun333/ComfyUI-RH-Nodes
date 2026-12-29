"""V0.8 automatic evidence bypass and small foreground restoration."""
import importlib
from pathlib import Path
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = 'rh_reference_fallback_tests'
package = types.ModuleType(PACKAGE)
package.__path__ = [str(ROOT)]
sys.modules[PACKAGE] = package
nodes = importlib.import_module(PACKAGE + '.node_families.reference_color_restore.nodes')


class ReferenceFallbackTests(unittest.TestCase):
    def setUp(self):
        self.node_class = nodes.ReferenceColorRestoreOcclusionAdvancedV08
        self.ai = torch.zeros((1, 96, 96, 3), dtype=torch.float32)
        self.ai[:, 24:72, 24:72] = torch.tensor((.2, .5, .8))
        self.changed = self.ai.clone()
        self.changed[:, 24:72, 24:72] = torch.tensor((.8, .1, .2))
        self.options = {
            name: field[1]['default']
            for name, field in self.node_class.INPUT_TYPES()['required'].items()
            if name not in {'ai_image', 'reference_image'}
        }

    def run_node(self, reference, ai=None, **options):
        return self.node_class().restore(
            ai_image=self.ai if ai is None else ai,
            reference_image=reference,
            **(self.options | options),
        )

    def test_automatic_bypass_has_no_new_input_and_other_versions_still_raise(self):
        inputs = self.node_class.INPUT_TYPES()
        v1 = nodes.ReferenceColorRestoreOcclusionAdvancedV1
        self.assertEqual(inputs, v1.INPUT_TYPES())
        self.assertNotIn('fallback_on_low_similarity', inputs.get('optional', {}))
        with self.assertRaisesRegex(RuntimeError, 'confidently unchanged'):
            v1().restore(self.ai, self.changed, **self.options)

    def test_low_similarity_returns_original_and_diagnostic_outputs(self):
        outputs = self.run_node(self.changed)
        self.assertEqual(len(outputs), 8)
        self.assertTrue(torch.equal(outputs[0], self.ai))
        self.assertGreater(int(torch.count_nonzero(outputs[1])), 0)
        for mask in outputs[2:6]:
            self.assertEqual(tuple(mask.shape), (1, 96, 96))
            self.assertEqual(int(torch.count_nonzero(mask)), 0)
        self.assertEqual(int(torch.count_nonzero(outputs[7])), 0)
        self.assertEqual(tuple(outputs[7].shape), tuple(self.ai.shape))
        self.assertIn('status: skipped_low_similarity', outputs[6])
        self.assertIn('Only 0.0% of foreground', outputs[6])
        self.assertTrue(torch.equal(self.ai[:, 24:72, 24:72], torch.tensor((.2, .5, .8)).expand(1, 48, 48, 3)))

    def test_successful_output_matches_original_v08_algorithm(self):
        before = nodes._run_batch(
            self.ai, self.ai, resize_reference=False, return_seam_heatmap=True,
            include_component_handoff_report=True, trusted_fit=True,
            structural_unchanged_cleanup=False, continuous_seam_field=True,
            max_samples=300000, structural_rescue=True,
            hard_restore_high_confidence=True, seam_color_propagation=True,
            seam_max_distance=96., seam_decay=64., seam_residual_blur=12.,
            seam_color_sigma=20., seam_bridge_width=12.,
            occlusion_residual_blur=48., occlusion_bridge_width=48.,
        )
        after = self.run_node(self.ai)
        for old, new in zip(before, after):
            if isinstance(old, torch.Tensor):
                self.assertTrue(torch.equal(old, new))
            else:
                self.assertEqual(old, new)

    def test_mixed_batch_only_failed_item_is_bypassed(self):
        ai = self.ai.repeat(2, 1, 1, 1)
        reference = torch.cat([self.ai, self.changed])
        outputs = self.run_node(reference, ai=ai)
        normal = self.run_node(self.ai)
        self.assertTrue(torch.equal(outputs[0][0], normal[0][0]))
        self.assertTrue(torch.equal(outputs[0][1], ai[1]))
        self.assertGreater(int(torch.count_nonzero(outputs[2][0])), 0)
        self.assertEqual(int(torch.count_nonzero(outputs[2][1])), 0)
        self.assertIn('Batch item 1\nreference_resized: false\nstatus: skipped_low_similarity', outputs[6])
        self.assertEqual(outputs[6].count('skipped_low_similarity'), 1)

    def test_empty_interior_bypasses_after_large_boundary_guard(self):
        outputs = self.run_node(self.ai, boundary_guard=32)
        self.assertTrue(torch.equal(outputs[0], self.ai))
        self.assertIn('No foreground interior remains after boundary_guard', outputs[6])
        with self.assertRaisesRegex(RuntimeError, 'No foreground interior'):
            nodes.ReferenceColorRestoreOcclusionAdvancedV1().restore(self.ai, self.ai, **(self.options | {'boundary_guard': 32}))

    def test_dimension_and_batch_errors_are_not_suppressed(self):
        with self.assertRaisesRegex(ValueError, 'image shapes differ'):
            self.run_node(torch.zeros(1, 80, 96, 3))
        with self.assertRaisesRegex(ValueError, 'Aspect ratios differ'):
            self.run_node(torch.zeros(1, 80, 96, 3), resize_reference=True)
        with self.assertRaisesRegex(ValueError, 'Image batches must have equal sizes'):
            self.run_node(self.ai.repeat(3, 1, 1, 1), ai=self.ai.repeat(2, 1, 1, 1))

    def test_no_foreground_passes_through_with_zero_masks(self):
        blank = torch.zeros_like(self.ai)
        outputs = self.run_node(blank, ai=blank)
        self.assertTrue(torch.equal(outputs[0], blank))
        for mask in outputs[1:6]:
            self.assertEqual(int(torch.count_nonzero(mask)), 0)
        self.assertEqual(int(torch.count_nonzero(outputs[7])), 0)
        self.assertIn('status: skipped_low_foreground', outputs[6])
        with self.assertRaisesRegex(RuntimeError, 'foreground fraction'):
            nodes.ReferenceColorRestoreOcclusionAdvancedV1().restore(blank, blank, **self.options)

    def test_reported_point_one_percent_foreground_is_restored(self):
        ai = torch.zeros((1, 512, 512, 3))
        ai[:, 240:256, 240:256] = torch.tensor((.2, .5, .8))
        outputs = self.run_node(ai, ai=ai)
        fraction = float(outputs[1].mean())
        self.assertGreater(fraction, .0001)
        self.assertLess(fraction, .005)
        self.assertEqual(f'{100*fraction:.2f}', '0.10')
        self.assertTrue(torch.equal(outputs[0], ai))
        self.assertGreater(int(torch.count_nonzero(outputs[2])), 0)
        self.assertNotIn('skipped_', outputs[6])

    def test_component_between_point_zero_one_and_point_zero_five_percent_is_kept(self):
        ai = torch.zeros((1, 512, 512, 3))
        ai[:, 240:251, 240:251] = torch.tensor((.2, .5, .8))
        outputs = self.run_node(ai, ai=ai, boundary_guard=0)
        fraction = float(outputs[1].mean())
        self.assertGreater(fraction, .0001)
        self.assertLess(fraction, .0005)
        self.assertGreater(int(torch.count_nonzero(outputs[2])), 0)
        self.assertNotIn('skipped_', outputs[6])

    def test_foreground_below_point_zero_one_percent_passes_through(self):
        ai = torch.zeros((1, 1101, 1101, 3))
        ai[:, 500:505, 500:525] = torch.tensor((.2, .5, .8))
        outputs = self.run_node(ai, ai=ai)
        self.assertTrue(torch.equal(outputs[0], ai))
        self.assertGreater(int(torch.count_nonzero(outputs[1])), 0)
        self.assertLess(float(outputs[1].mean()), .0001)
        self.assertIn('status: skipped_low_foreground', outputs[6])

    def test_point_zero_one_percent_boundary_is_accepted(self):
        algorithm = importlib.import_module(PACKAGE + '.node_families.reference_color_restore.algorithm')
        ai = np.zeros((1000, 1000, 3))
        ai[500:508, 500:513] = (.2, .5, .8)
        foreground, _, _ = algorithm.segment_solid_background(
            ai, minimum_foreground_fraction=.0001, min_component_fraction=.0001)
        self.assertEqual(int(foreground.sum()), 100)
        self.assertEqual(float(foreground.mean()), .0001)

    def test_sub_100_pixel_noise_is_filtered_and_passes_through(self):
        ai = torch.zeros_like(self.ai)
        ai[:, 24:33, 24:33] = torch.tensor((.2, .5, .8))
        outputs = self.run_node(ai, ai=ai)
        self.assertTrue(torch.equal(outputs[0], ai))
        self.assertEqual(int(torch.count_nonzero(outputs[1])), 0)
        self.assertIn('skipped_low_foreground', outputs[6])

    def test_mixed_batch_keeps_success_and_both_bypass_conditions(self):
        blank = torch.zeros_like(self.ai)
        ai = torch.cat([self.ai, self.ai, blank])
        reference = torch.cat([self.ai, self.changed, blank])
        outputs = self.run_node(reference, ai=ai)
        self.assertEqual(tuple(outputs[0].shape), tuple(ai.shape))
        self.assertTrue(torch.equal(outputs[0][1:], ai[1:]))
        self.assertGreater(int(torch.count_nonzero(outputs[2][0])), 0)
        self.assertEqual(int(torch.count_nonzero(outputs[2][1:])), 0)
        self.assertEqual(outputs[6].count('skipped_low_similarity'), 1)
        self.assertEqual(outputs[6].count('skipped_low_foreground'), 1)

    def test_excess_foreground_is_not_suppressed(self):
        ai = torch.zeros_like(self.ai)
        ai[:, 4:92, 4:92] = torch.tensor((.2, .5, .8))
        with self.assertRaisesRegex(RuntimeError, 'Implausible solid-background foreground fraction'):
            self.run_node(ai, ai=ai)

    def test_numeric_and_unexpected_errors_are_not_suppressed(self):
        for error in (np.linalg.LinAlgError('Singular matrix'), RuntimeError('Robust fitting rejected every sample'), MemoryError('allocation failed')):
            with self.subTest(error=type(error).__name__):
                with patch.object(nodes, 'restore_reference_colors', side_effect=error):
                    with self.assertRaises(RuntimeError) as raised:
                        self.run_node(self.ai)
                self.assertIs(raised.exception.__cause__, error)


if __name__ == '__main__':
    unittest.main()
