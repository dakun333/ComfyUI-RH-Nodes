"""Managed placement, interruption cleanup and lossless frame exchange contracts."""
import ast
import importlib
import json
import gc
from pathlib import Path
import tempfile
import types
import unittest
import weakref
from unittest.mock import Mock, patch

import numpy as np
import torch

from test_native_matting import module_entries, package_context


class CorridorManagedTests(unittest.TestCase):
    def test_native_low_vram_defaults_off_and_examples_match(self):
        root = Path(__file__).resolve().parents[1] / 'node_families/corridorkey2_native'
        source = ast.parse((root / 'nodes.py').read_text(encoding='utf-8'))
        node = next(item for item in source.body if isinstance(item, ast.ClassDef) and item.name == 'CorridorKey2Native')
        execute = next(item for item in node.body if isinstance(item, ast.FunctionDef) and item.name == 'execute')
        defaults = dict(zip([arg.arg for arg in execute.args.args][-len(execute.args.defaults):], execute.args.defaults))
        self.assertIs(ast.literal_eval(defaults['low_vram']), False)
        widget = next(call for call in ast.walk(node) if isinstance(call, ast.Call) and call.args
                      and isinstance(call.args[0], ast.Constant) and call.args[0].value == 'low_vram')
        self.assertIs(ast.literal_eval(next(k.value for k in widget.keywords if k.arg == 'default')), False)
        for example in (root / 'api_examples').glob('*.json'):
            for value in json.loads(example.read_text(encoding='utf-8')).values():
                if isinstance(value, dict) and value.get('class_type') == 'CorridorKey2Native':
                    self.assertIs(value['inputs']['low_vram'], False, example.name)

    def setUp(self):
        self.mm = types.ModuleType('comfy.model_management')
        for name in ('throw_exception_if_processing_interrupted', 'load_models_gpu',
                     'unload_model_and_clones', 'soft_empty_cache'):
            setattr(self.mm, name, Mock())
        self.mm.get_torch_device = lambda: torch.device('cuda', 0)
        comfy = types.ModuleType('comfy'); comfy.model_management = self.mm
        patchers = types.ModuleType('comfy.model_patcher')
        class Patcher:
            def __init__(self, model, load_device, offload_device):
                self.model, self.load_device, self.offload_device = model, load_device, offload_device
                self.detach = Mock()
            def model_size(self):
                return sum(p.numel() * p.element_size() for p in self.model.parameters())
        patchers.ModelPatcher = Patcher
        self.context = module_entries({'comfy': comfy, 'comfy.model_management': self.mm,
                                      'comfy.model_patcher': patchers})
        self.context.__enter__(); self.addCleanup(self.context.__exit__, None, None, None)
        package_context('rh_corridor_managed_tests', 'corridorkey2_native')
        self.host = importlib.import_module('rh_corridor_managed_tests.host_inference')
        self.host.mm = self.mm; self.host.ModelPatcher = Patcher
        self.ck = self.host.prepare_runtime(self.host.ROOT / 'runtime')
        self.video = importlib.import_module(self.ck.__package__ + '.video_io')

    def model(self):
        model = torch.nn.Module()
        for name in ('foundations', 'stage1', 'stage2'):
            setattr(model, name, torch.nn.Linear(2, 2))
        return model

    def test_stage_switch_uses_manager_and_preserves_checkpoint_parameter_objects(self):
        model = self.model()
        managed = self.host.ManagedCorridorModel(model, torch.device('cuda', 0), 1024, offload_inactive=True)
        managed.set_active('foundations', 'stage1')
        selected = [managed.patchers[name] for name in ('foundations', 'stage1')]
        self.mm.load_models_gpu.assert_called_once_with(selected, memory_required=976, force_full_load=True)
        self.mm.unload_model_and_clones.assert_called_once_with(managed.patchers['stage2'], unload_additional_models=False)
        self.assertIs(managed.patchers['foundations'].model.net.weight, model.foundations.weight)
        self.mm.load_models_gpu.reset_mock(); self.mm.unload_model_and_clones.reset_mock()
        managed.set_active('stage2')
        self.assertEqual(self.mm.unload_model_and_clones.call_count, 2)
        self.mm.load_models_gpu.assert_called_once_with([managed.patchers['stage2']], memory_required=1000, force_full_load=True)
        managed.offload()
        for patcher in managed.patchers.values():
            patcher.detach.assert_called_once()

    def test_normal_stage_switch_does_not_force_unload_hot_models(self):
        managed = self.host.ManagedCorridorModel(self.model(), torch.device('cuda', 0), 1024)
        managed.set_active('foundations', 'stage1')
        managed.set_active('foundations', 'stage1', 'stage2')
        managed.set_active('stage2')
        self.mm.unload_model_and_clones.assert_not_called()
        self.assertEqual(self.mm.load_models_gpu.call_count, 3)

    def test_low_vram_settings_reset_before_reusing_model(self):
        model = self.model()
        model.stage1.low_vram_enc_frame_chunk = 5
        managed = self.host.ManagedCorridorModel(model, torch.device('cuda', 0))
        model.stage1.low_vram_enc_frame_chunk = 1
        model.stage2.inference_query_chunk_tokens = 99
        managed.prepare_run(2048, False)
        self.assertEqual(model.stage1.low_vram_enc_frame_chunk, 5)
        self.assertFalse(hasattr(model.stage2, 'inference_query_chunk_tokens'))
        self.assertEqual(managed.memory_required, 2048)
        self.assertFalse(managed.offload_inactive)

    def test_cache_reuses_after_offload_and_invalidates_changed_checkpoint(self):
        cache = self.host.ModelCache()
        with tempfile.TemporaryDirectory() as temp, patch.object(self.host, 'load_checkpoint', side_effect=lambda *a, **k: self.model()) as load:
            path = Path(temp) / 'model.safetensors'; path.write_bytes(b'first')
            first, reused = self.host.get_managed_model(cache, path, torch.device('cuda', 0))
            self.assertFalse(reused)
            first.offload()
            second, reused = self.host.get_managed_model(cache, path, torch.device('cuda', 0))
            self.assertTrue(reused); self.assertIs(second, first)
            self.assertEqual(load.call_count, 1)
            path.write_bytes(b'second version')
            third, reused = self.host.get_managed_model(cache, path, torch.device('cuda', 0))
            self.assertFalse(reused); self.assertIsNot(third, first)
            self.assertEqual(load.call_count, 2)
            cache.clear()

    def test_last_node_object_eviction_releases_cache_without_forcing_gpu_offload(self):
        class Owner: pass
        cache = self.host.ModelCache()
        first = Owner(); second = Owner()
        cache.attach(first); cache.attach(second)
        cache.entry = self.host.ManagedCorridorModel(self.model(), torch.device('cuda', 0))
        entry = weakref.ref(cache.entry)
        del first; gc.collect()
        self.assertIsNotNone(entry())
        del second; gc.collect()
        self.assertIsNone(entry())
        self.mm.unload_model_and_clones.assert_not_called()

    def test_cancelled_stage_switch_never_loads_more_weights(self):
        managed = self.host.ManagedCorridorModel(self.model(), torch.device('cuda', 0), 1024)
        self.mm.throw_exception_if_processing_interrupted.side_effect = RuntimeError('cancelled')
        with self.assertRaisesRegex(RuntimeError, 'cancelled'):
            managed.set_active('stage1')
        self.mm.load_models_gpu.assert_not_called()
        managed.offload()
        self.assertEqual(self.mm.unload_model_and_clones.call_count, 3)

    def test_lossless_numpy_frames_preserve_hdr_and_hint_values_without_exr(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp); frames = root / '非ASCII'; frames.mkdir()
            bgra = np.array([[[[-.125, .18, 2., .4], [1.2, 0., .02, .75]]]], dtype=np.float32)
            writer = self.video.ExrSequenceWriter(str(frames), 24, (2, 1), channels=4,
                                                  dtype='float', file_format='npy')
            with patch.object(self.video.cv2, 'imencode', side_effect=AssertionError('EXR used')):
                writer.write_many(bgra); writer.release()
            np.testing.assert_array_equal(np.load(frames / 'frame_000000.npy'), bgra[0])
            np.testing.assert_array_equal(self.video.read_image_rgb(frames / 'frame_000000.npy'), bgra[0, ..., [2, 1, 0]].transpose(1, 2, 0))
            hint = np.array([[.125, .75]], np.float32)
            np.save(root / 'hint.npy', hint)
            np.testing.assert_array_equal(self.video.read_hint_image(root / 'hint.npy'), hint)

    def test_failed_sequence_writer_does_not_deadlock_release(self):
        with tempfile.TemporaryDirectory() as temp:
            writer = self.video.ExrSequenceWriter(temp, 24, (2, 2), channels=4,
                                                  dtype='float', file_format='npy')
            with patch.object(self.video.np, 'save', side_effect=OSError('disk full')):
                writer.write_many(np.zeros((1, 2, 2, 4), np.float32))
                writer.thread.join(timeout=2)
                self.assertFalse(writer.thread.is_alive())
                with self.assertRaisesRegex(OSError, 'disk full'):
                    writer.release()

    def test_inference_failure_offloads_models_and_restores_host_rng(self):
        settings = {'hann_chunk': 4, 'hann_stride': 2, 'carry_hint': True, 'hint_quality': .95,
                    'low_vram': True, 'model_scale': 1., 'seed': 71, 'fps': 24.,
                    'despill_strength': 0., 'invert_hint_mask': True}
        image = torch.full((2, 4, 6, 3), .5)
        hint = torch.full((1, 4, 6), .25)
        managed = Mock()
        seen = {}
        def fail(model, source, output, cfg, writer, **kwargs):
            seen['hint'] = np.load(kwargs['initial_hint_path'])
            activation = torch.ones(1024)
            seen['activation'] = weakref.ref(activation)
            raise RuntimeError('injected inference failure')
        model = self.model()
        managed.model = model
        numpy_state = np.random.get_state()
        torch_state = torch.get_rng_state().clone()
        fork_rng = torch.random.fork_rng
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(self.host, 'dependencies', return_value={}), \
             patch.object(self.host, 'ensure_checkpoint', return_value=[]), \
             patch.object(self.host, 'load_checkpoint', return_value=model), \
             patch.object(self.host, 'ManagedCorridorModel', return_value=managed), \
             patch.object(self.host.torch.cuda, 'is_available', return_value=True), \
             patch.object(self.host.torch.cuda, 'device'), \
             patch.object(self.host.torch.cuda, 'manual_seed'), \
             patch.object(self.host.torch.cuda, 'reset_peak_memory_stats'), \
             patch.object(self.host.torch.random, 'fork_rng', side_effect=lambda **kwargs: fork_rng(devices=[])), \
             patch.object(self.ck, 'run_inference', side_effect=fail):
            (Path(temp) / 'combined.safetensors').touch()
            with self.assertRaisesRegex(RuntimeError, 'injected inference failure') as error:
                self.host.run_in_process(Path(temp), image, hint, settings, Mock(), Path(temp) / 'run.log',
                                          checkpoint_path=Path(temp) / 'combined.safetensors')
            self.assertIn('injected inference failure', (Path(temp) / 'run.log').read_text())
            self.assertIsInstance(error.exception, RuntimeError)
            gc.collect()
            self.assertIsNone(seen['activation']())
        np.testing.assert_array_equal(seen['hint'], .75)
        self.assertGreaterEqual(managed.offload.call_count, 1)
        after = np.random.get_state()
        self.assertEqual(numpy_state[0], after[0]); np.testing.assert_array_equal(numpy_state[1], after[1])
        self.assertEqual(numpy_state[2:], after[2:])
        self.assertTrue(torch.equal(torch_state, torch.get_rng_state()))

    def test_successful_inference_keeps_cached_model_and_does_not_empty_cuda_cache(self):
        settings = {'hann_chunk': 4, 'hann_stride': 2, 'carry_hint': True, 'hint_quality': .95,
                    'low_vram': False, 'model_scale': 1., 'seed': 71, 'fps': 24.,
                    'despill_strength': 0., 'invert_hint_mask': False}
        image = torch.full((2, 4, 6, 3), .5)
        def render(model, source, output, cfg, writer, **kwargs):
            frames = Path(output) / 'clip_cutout_npy'; frames.mkdir(parents=True)
            for i in range(2):
                np.save(frames / f'cutout_{i:06d}.npy', np.ones((4, 6, 4), np.float32))
        cache = self.host.ModelCache()
        fork_rng = torch.random.fork_rng
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(self.host, 'dependencies', return_value={}), \
             patch.object(self.host, 'ensure_checkpoint', return_value=[]), \
             patch.object(self.host, 'load_checkpoint', side_effect=lambda *a, **k: self.model()) as load, \
             patch.object(self.host.torch.cuda, 'is_available', return_value=True), \
             patch.object(self.host.torch.cuda, 'device'), \
             patch.object(self.host.torch.cuda, 'manual_seed'), \
             patch.object(self.host.torch.cuda, 'reset_peak_memory_stats'), \
             patch.object(self.host.torch.cuda, 'max_memory_allocated', return_value=0), \
             patch.object(self.host.torch.random, 'fork_rng', side_effect=lambda **kwargs: fork_rng(devices=[])), \
             patch.object(self.ck, 'run_inference', side_effect=render):
            checkpoint = Path(temp) / 'combined.safetensors'; checkpoint.touch()
            for i in range(2):
                run = Path(temp) / str(i); run.mkdir()
                report = self.host.run_in_process(run, image, None, settings, Mock(), run / 'run.log',
                                                 checkpoint_path=checkpoint, model_cache=cache)
                self.assertEqual(report['model_reused'], bool(i))
            self.assertEqual(load.call_count, 1)
            self.assertIsNotNone(cache.entry)
        self.mm.unload_model_and_clones.assert_not_called()
        self.mm.soft_empty_cache.assert_not_called()

    def test_cancelled_prepasses_close_memmaps_before_temp_cleanup(self):
        def cancel():
            raise RuntimeError('cancelled prepass')
        model = types.SimpleNamespace(
            foundations=types.SimpleNamespace(rvm=torch.nn.Linear(2, 2),
                rvm_mean=torch.zeros(2), rvm_std=torch.ones(2)),
            stage1=types.SimpleNamespace(cradio_dim=2, moge_dim=2))
        model.foundations.rvm.embed_dim = 2
        model.foundations.parameters = lambda: iter(model.foundations.rvm.parameters())
        meta = {'num_frames': 2, 'shape_hw': (128, 128)}
        def empty_frames(*args, **kwargs):
            yield from ()
        with tempfile.TemporaryDirectory() as temp, \
             patch.object(self.ck, 'iter_frame_dir_chunks', side_effect=empty_frames):
            root = Path(temp)
            with self.assertRaisesRegex(RuntimeError, 'cancelled prepass'):
                self.ck.precompute_rvm_to_memmap(model, temp, meta, root / 'rvm.f16',
                    chunk=1, reader_kind='frame_dir', check_interrupt=cancel)
            (root / 'rvm.f16').unlink()
            with self.assertRaisesRegex(RuntimeError, 'cancelled prepass'):
                self.ck.precompute_foundations_to_memmap(model, temp, meta, root / 'foundation',
                    chunk=1, reader_kind='frame_dir', check_interrupt=cancel)
            for file in root.iterdir():
                file.unlink()


if __name__ == '__main__':
    unittest.main()
