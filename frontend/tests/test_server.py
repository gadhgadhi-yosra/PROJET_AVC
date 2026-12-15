"""Vérifie que chaque section du frontend lit les vrais rapports du dépôt."""
import gzip
import io
from pathlib import Path
import sys
import unittest

import nibabel as nib
import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from server import app  # noqa: E402

client = TestClient(app)


def nifti(data):
    buffer = io.BytesIO()
    image = nib.Nifti1Image(data.astype(np.float32), np.eye(4))
    buffer.write(gzip.compress(image.to_bytes()))
    return buffer.getvalue()


def fake_predict(path):
    """Adaptateur de test : prédit le cube central, dans la grille de l'IRM reçue."""
    image = nib.load(path)
    mask = np.zeros(image.shape, np.uint8); mask[8:12, 8:12, 8:14] = 1
    target = Path(path).with_name('masque_test.nii.gz')
    nib.save(nib.Nifti1Image(mask, image.affine), target)
    return {'mask_path': str(target)}


class FrontendTest(unittest.TestCase):
    def test_sections(self):
        for path in ('overview', 'qc', 'preprocessing', 'shift', 'models', 'adaptation', 'figures'):
            response = client.get(f'/api/{path}')
            self.assertEqual(response.status_code, 200, path)
        overview = client.get('/api/overview').json()
        self.assertEqual(overview['counts']['retained'], 1415)
        self.assertEqual(overview['split']['ood_test'], 268)

    def test_centers_and_conclusions(self):
        centers = client.get('/api/centers').json()['centers']
        r008 = next(c for c in centers if c['site'] == 'R008')
        self.assertEqual(r008['role'], 'OOD')
        self.assertEqual(next(c for c in centers if c['site'] == 'R032')['role'], 'Exclu')
        conclusions = client.get('/api/conclusions').json()
        self.assertEqual(conclusions['counts']['retained'], 1415)

    def test_technique_results_from_contract_file(self):
        import json, tempfile
        from server import technique_results, ROOT
        splits = json.loads((ROOT / 'splits.json').read_text(encoding='utf-8'))
        id_case, ood_case = splits['id_test'][0], splits['ood_test'][0]
        with tempfile.TemporaryDirectory(dir=ROOT / 'frontend' / 'tests') as folder:
            path = Path(folder) / 'results.csv'
            path.write_text('model,technique,fold,case_id,site,dice\n'
                            f'm,baseline,0,{id_case},R001,0.6\nm,baseline,0,{ood_case},R008,0.4\n'
                            f'm,dann,0,{ood_case},R008,0.5\nm,dann,0,inconnu,R001,0.9\n')
            result = technique_results(str(path.relative_to(ROOT)))
        self.assertEqual(result['status'], 'ready')
        self.assertEqual(result['techniques'], ['baseline', 'dann'])
        self.assertEqual(result['ignored'], 1)
        dann_ood = next(x for x in result['summary'] if x['technique'] == 'dann' and x['role'] == 'OOD')
        self.assertAlmostEqual(dann_ood['mean_dice'], 0.5)

    def test_contribution_reads_weekly_plan(self):
        data = client.get('/api/contribution').json()
        self.assertEqual(data['weeks'][0]['weeks'], 'S1–S2')
        self.assertEqual(data['weeks'][-1]['weeks'], 'S13–S14')
        from server import ROOT
        import json
        expected = json.loads((ROOT / 'integration/reports/verification.json').read_text(encoding='utf-8'))['pipeline_tests']['passed']
        self.assertEqual(data['tests'], expected)

    def test_pages_and_files(self):
        self.assertIn('Projet AVC', client.get('/').text)
        figure = client.get('/api/figures').json()[0]['path']
        self.assertEqual(client.get(f'/files/{figure}').status_code, 200)
        self.assertEqual(client.get('/files/splits.json').status_code, 404)
        self.assertEqual(client.get('/files/../README.md').status_code, 404)

    def test_analyze_with_supplied_mask(self):
        t1 = np.random.default_rng(0).random((20, 20, 20))
        mask = np.zeros((20, 20, 20)); mask[8:12, 8:12, 8:12] = 1
        response = client.post('/api/analyze', files={
            't1': ('t1.nii.gz', nifti(t1)), 'mask': ('mask.nii.gz', nifti(mask))})
        self.assertEqual(response.status_code, 200, response.text)
        report = response.json()
        self.assertAlmostEqual(report['lesion_volume_ml'], 64 / 1000)
        self.assertTrue(report['slices_png'])

    def test_analyze_rejects_misaligned_mask(self):
        response = client.post('/api/analyze', files={
            't1': ('t1.nii.gz', nifti(np.ones((10, 10, 10)))), 'mask': ('m.nii.gz', nifti(np.zeros((8, 8, 8))))})
        self.assertEqual(response.status_code, 400)

    def test_model_tests_read_rq3_per_subject(self):
        data = client.get('/api/model-tests').json()
        self.assertEqual(data['techniques'][0]['key'], 'intensity')
        r031 = next(c for c in data['cases'] if c['case_id'] == 'R031_sub-r031s006_ses-1')
        self.assertEqual(r031['split'], 'ood_test')
        self.assertAlmostEqual(r031['dice']['intensity'], 0.744, places=3)
        self.assertTrue(r031['featured'])
        self.assertEqual(client.get('/api/model-tests/file/inconnu_sub-x_ses-1/t1').status_code, 404)
        self.assertEqual(client.post('/api/model-tests/run?case_id=inconnu_sub-x_ses-1').status_code, 404)

    def test_failures_read_echecs(self):
        data = client.get('/api/failures').json()
        r008 = next(c for c in data['centres'] if c['site'] == 'R008')
        self.assertLess(r008['intensity'], 0.01)
        self.assertEqual(len(data['zoom']), 12)
        self.assertTrue(all(c['split'] == 'ood_test' for c in data['worst']))

    def test_dice_score(self):
        from server import dice_score
        a = np.zeros((4, 4, 4), bool); a[:2] = True
        b = np.zeros((4, 4, 4), bool); b[1:3] = True
        self.assertAlmostEqual(dice_score(a, b), 0.5)
        self.assertIsNone(dice_score(a, np.zeros_like(a)))

    def test_upload_own_mri(self):
        import os
        from unittest import mock
        t1 = np.random.default_rng(1).random((20, 20, 20))
        mask = np.zeros((20, 20, 20)); mask[8:12, 8:12, 8:12] = 1
        with mock.patch.dict(os.environ, {'AVC_PREDICT_ADAPTER': 'test_server:fake_predict'}):
            alone = client.post('/api/model-tests/upload', files={'t1': ('irm.nii.gz', nifti(t1))})
            both = client.post('/api/model-tests/upload', files={
                't1': ('irm.nii.gz', nifti(t1)), 'mask': ('m.nii.gz', nifti(mask))})
        self.assertEqual(alone.status_code, 200, alone.text)
        self.assertIsNone(alone.json()['dice'])
        self.assertAlmostEqual(alone.json()['pred_ml'], 96 / 1000)
        self.assertNotIn('slices_gt', alone.json())
        self.assertEqual(both.status_code, 200, both.text)
        self.assertAlmostEqual(both.json()['dice'], 2 * 64 / (64 + 96))
        self.assertTrue(both.json()['slices_gt'] and both.json()['prediction_nii'])


if __name__ == '__main__':
    unittest.main()
