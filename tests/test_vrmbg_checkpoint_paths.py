"""VRMBG3 checkpoint discovery across external roots, legacy paths and subfolders."""
import math
import unittest

import test_native_matting as native_tests


class VRMBGCheckpointPathTests(unittest.TestCase):
    def setUp(self):
        native_tests.VRMBGWrapperTests.setUp(self)
        self.paths = self.nodes.folder_paths
        self.roots = {'checkpoints': [self.work / 'models/checkpoints'],
                      'vrmbg3_v6': [self.work / 'models/VRMBG3']}
        self.paths.get_folder_paths.side_effect = lambda category: [str(p) for p in self.roots[category]]
        self.paths.get_filename_list.side_effect = self.names
        self.paths.get_full_path.side_effect = self.full_path

    def names(self, category):
        return sorted({str(p.relative_to(root)) for root in self.roots[category]
                       for p in root.rglob('*.safetensors') if p.is_file()})

    def full_path(self, category, name):
        for root in self.roots[category]:
            path = root / name
            if path.is_file():
                return str(path)
        return None

    def file(self, root, name, content=b'path test only, not weights'):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        return path

    def test_external_root_added_after_import_is_listed_and_loadable(self):
        self.nodes.VRMBG3V6Loader.INPUT_TYPES()
        external = self.work / 'external-model-drive'
        self.roots['checkpoints'].append(external)
        path = self.file(external, self.nodes.DEFAULT_MODEL_NAME)
        fields = self.nodes.VRMBG3V6Loader.INPUT_TYPES()['required']['model_name']
        self.assertIn(path.name, fields[0])
        handle, = self.nodes.VRMBG3V6Loader().load()
        self.assertEqual(handle.path, path.resolve())
        self.paths.get_full_path.assert_any_call('checkpoints', path.name)

    def test_unique_subfolder_resolves_old_bare_filename(self):
        path = self.file(self.roots['checkpoints'][0], 'matting/' + self.nodes.DEFAULT_MODEL_NAME)
        fields = self.nodes.VRMBG3V6Loader.INPUT_TYPES()['required']['model_name']
        self.assertEqual(fields[1]['default'], 'matting/' + path.name)
        handle, = self.nodes.VRMBG3V6Loader().load()
        self.assertEqual(handle.path, path.resolve())
        self.assertEqual(self.nodes.VRMBG3V6Loader.IS_CHANGED(path.name),
                         (path.stat().st_size, path.stat().st_mtime_ns))

    def test_ambiguous_basename_requires_explicit_subfolder(self):
        name = self.nodes.DEFAULT_MODEL_NAME
        self.file(self.roots['checkpoints'][0], 'a/' + name)
        chosen = self.file(self.roots['checkpoints'][0], 'b/' + name)
        with self.assertRaisesRegex(ValueError, 'full subfolder'):
            self.nodes.VRMBG3V6Loader().load(name)
        with self.assertRaisesRegex(ValueError, 'full subfolder'):
            self.nodes.VRMBG3V6Loader.IS_CHANGED(name)
        fields = self.nodes.VRMBG3V6Loader.INPUT_TYPES()['required']['model_name']
        self.assertEqual(fields[1]['default'], name)
        handle, = self.nodes.VRMBG3V6Loader().load('b/' + name)
        self.assertEqual(handle.path, chosen.resolve())

    def test_same_relative_name_uses_native_root_precedence(self):
        name = self.nodes.DEFAULT_MODEL_NAME
        extra = self.work / 'shared'
        self.roots['checkpoints'].insert(0, extra)
        selected = self.file(extra, name)
        self.file(self.roots['checkpoints'][1], name)
        self.file(self.roots['vrmbg3_v6'][0], name)
        handle, = self.nodes.VRMBG3V6Loader().load()
        self.assertEqual(handle.path, selected.resolve())

    def test_legacy_ep2_still_works(self):
        name = 'V6_ep2/v6_epoch002_s000037440.safetensors'
        selected = self.file(self.roots['vrmbg3_v6'][0], name)
        handle, = self.nodes.VRMBG3V6Loader().load(name)
        self.assertEqual(handle.path, selected.resolve())
        self.assertIn(name, self.nodes.VRMBG3V6Loader.INPUT_TYPES()['required']['model_name'][0])

    def test_windows_subfolder_separator_is_normalized(self):
        selected = self.file(self.roots['checkpoints'][0], 'matting/model.safetensors')
        handle, = self.nodes.VRMBG3V6Loader().load('matting\\model.safetensors')
        self.assertEqual(handle.path, selected.resolve())

    def test_renamed_file_is_listed_but_missing_default_not_substituted(self):
        path = self.file(self.roots['checkpoints'][0], 'renamed_ep4.safetensors')
        fields = self.nodes.VRMBG3V6Loader.INPUT_TYPES()['required']['model_name']
        self.assertIn(path.name, fields[0])
        self.assertEqual(fields[1]['default'], self.nodes.DEFAULT_MODEL_NAME)
        with self.assertRaisesRegex(FileNotFoundError, 'Searched:') as error:
            self.nodes.VRMBG3V6Loader().load()
        for category in self.roots.values():
            for root in category:
                self.assertIn(repr(str(root)), str(error.exception))
        self.assertTrue(math.isnan(self.nodes.VRMBG3V6Loader.IS_CHANGED(self.nodes.DEFAULT_MODEL_NAME)))
        handle, = self.nodes.VRMBG3V6Loader().load(path.name)
        self.assertEqual(handle.path, path.resolve())

    def test_no_untrusted_absolute_or_traversal_lookup(self):
        for name in ('', '../outside.safetensors', 'a/../../outside.safetensors',
                     '..\\outside.safetensors', str(self.work / 'outside.safetensors'),
                     '/outside.safetensors', 'C:/outside.safetensors',
                     'C:outside.safetensors', '\\\\server\\share\\outside.safetensors'):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    self.nodes.VRMBG3V6Loader().load(name)
                with self.assertRaises(ValueError):
                    self.nodes.VRMBG3V6Loader.IS_CHANGED(name)
        self.paths.get_full_path.assert_not_called()

    def test_stat_and_model_loading_share_same_resolver(self):
        external = self.work / 'shared'
        self.roots['checkpoints'].append(external)
        path = self.file(external, self.nodes.DEFAULT_MODEL_NAME)
        before = self.nodes.VRMBG3V6Loader.IS_CHANGED(path.name)
        path.write_bytes(b'changed-size')
        self.assertNotEqual(before, self.nodes.VRMBG3V6Loader.IS_CHANGED(path.name))
        self.assertEqual(self.nodes.VRMBG3V6Loader().load(path.name)[0].path, path.resolve())

    def test_symlink_in_registered_root_uses_native_resolver(self):
        target = self.file(self.work / 'model-storage', 'actual.safetensors')
        link = self.roots['checkpoints'][0] / self.nodes.DEFAULT_MODEL_NAME
        link.parent.mkdir(parents=True, exist_ok=True)
        try:
            link.symlink_to(target)
        except OSError as error:
            self.skipTest(f'Host does not allow symlinks: {error}')
        self.assertIn(link.name, self.nodes.VRMBG3V6Loader.INPUT_TYPES()['required']['model_name'][0])
        handle, = self.nodes.VRMBG3V6Loader().load()
        self.assertEqual(handle.path, target.resolve())

    def test_non_safetensors_not_advertised(self):
        self.paths.get_filename_list.side_effect = lambda category: ['model.ckpt', 'folder/test.SAFETENSORS']
        fields = self.nodes.VRMBG3V6Loader.INPUT_TYPES()['required']['model_name'][0]
        self.assertNotIn('model.ckpt', fields)
        self.assertIn('folder/test.SAFETENSORS', fields)

    def test_wrong_weight_is_still_rejected_by_sha(self):
        path = self.file(self.roots['checkpoints'][0], self.nodes.DEFAULT_MODEL_NAME)
        handle, = self.nodes.VRMBG3V6Loader().load(path.name)
        with self.assertRaisesRegex(ValueError, 'SHA256 mismatch'):
            handle.ensure_loaded()
