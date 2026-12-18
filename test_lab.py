import unittest
import numpy as np
from fastapi.testclient import TestClient
from api import app, model
from engine import scan
from evaluate import caught, benchmark

client = TestClient(app)


class LabTests(unittest.TestCase):
    def test_partition(self):
        ids = np.concatenate(model.parts)
        np.testing.assert_array_equal(np.sort(ids), np.arange(len(model.x)))

    def test_translation(self):
        x = model.x[:4]
        np.testing.assert_allclose(scan(x, 0), x)
        np.testing.assert_allclose(scan(x, 1)[:, :, 1:], x[:, :, :-1])
        self.assertFalse(scan(x, 1)[:, :, 0].any())

    def test_tie(self):
        self.assertEqual(caught(np.array([False, True]), np.ones(2), 1), 0)

    def test_paired(self):
        p = np.array([.1, .4, .9])
        result = benchmark(np.array([True, False, True]), p, 1-p, 1, 40)
        self.assertEqual(result["extra_interval"], [0, 0])

    def test_bad_input(self):
        for images in [[], [[0]*63], [[256]*64], [[-1]*64]]:
            response = client.post('/triage', json=dict(images=images, review_fraction=.1))
            self.assertEqual(response.status_code, 422)

    def test_routing(self):
        images = (model.x[model.test[:11]]*255).astype(int).reshape(-1, 64).tolist()
        for policy in ['support', 'conf', 'hybrid']:
            for fraction in [0, .2, 1]:
                result = client.post('/triage', json=dict(images=images, policy=policy,
                                     review_fraction=fraction)).json()['ranked']
                self.assertEqual(sorted(r['index'] for r in result), list(range(11)))
                self.assertEqual(sum(r['review'] for r in result), int(11*fraction))
                self.assertEqual(result, sorted(result, key=lambda r: -r['priority']))

    def test_page(self):
        self.assertIn('Review queue', client.get('/').text)
