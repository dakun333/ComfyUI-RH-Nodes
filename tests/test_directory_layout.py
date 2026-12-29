"""Structural contracts for the node-family-only source relocation."""
from pathlib import Path
import tomllib
import unittest

ROOT = Path(__file__).resolve().parents[1]
FAMILIES = {
    'reference_color_restore', 'comic_outline', 'bbox_mask_reference', 'unmult',
    'original_pixel_restore', 'robust_masked_color_match', 'seedream_color_reuse',
    'shared_color_destripe', 'y367_destripe', 'corridorkey2', 'corridorkey2_native',
    'pure_light_matting', 'vrmbg3_v6', 'transparent_canvas_split',
}


class DirectoryLayoutTests(unittest.TestCase):
    def test_root_python_files_are_only_entry_and_registration(self):
        self.assertEqual({p.name for p in ROOT.glob('*.py')}, {'__init__.py', 'registration.py'})

    def test_each_family_has_a_package_and_no_old_root_copy(self):
        for family in FAMILIES:
            with self.subTest(family=family):
                self.assertTrue((ROOT / 'node_families' / family / '__init__.py').is_file())
                self.assertFalse((ROOT / family).exists())

    def test_packaging_lists_all_families_and_existing_license_files(self):
        config = tomllib.loads((ROOT / 'pyproject.toml').read_text(encoding='utf-8'))
        setuptools = config['tool']['setuptools']
        for family in FAMILIES:
            package = 'comfyui_rh_nodes.node_families.' + family
            self.assertIn(package, setuptools['packages'])
            self.assertEqual(setuptools['package-dir'][package], 'node_families/' + family)
        for relative in setuptools['license-files']:
            self.assertTrue((ROOT / relative).is_file(), relative)

    def test_worker_runtime_vendor_and_small_authored_model_stay_with_family(self):
        for relative in (
            'corridorkey2/worker.py', 'corridorkey2/runtime/corridorkey/runtime.py',
            'corridorkey2_native/host_inference.py', 'corridorkey2_native/model_cache.py',
            'corridorkey2_native/vendor/UTILS3D_LICENSE', 'vrmbg3_v6/vendor/bria_vrmbg3/model.py',
            'y367_destripe/guarded_runtime/model.npz',
            'transparent_canvas_split/example_workflows/transparent_split_demo.png',
        ):
            self.assertTrue((ROOT / 'node_families' / relative).is_file(), relative)
        self.assertFalse((ROOT / 'node_families/corridorkey2_native/worker.py').exists())

    def test_powershell_installer_accounts_for_the_extra_directory(self):
        source = (ROOT / 'node_families/corridorkey2/install.ps1').read_text(encoding='utf-8')
        root_assignment = next(line for line in source.splitlines() if '$comfyRoot =' in line)
        self.assertEqual(root_assignment.count('Split-Path'), 4)
