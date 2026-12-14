"""Cohérence des fichiers de dépendances de la démo et des baselines."""
import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIN = re.compile(r'^([A-Za-z0-9_.\-]+)==([^\s#]+)')


def pins(path):
    """Paquets épinglés (nom en minuscules -> version) d'un fichier requirements."""
    found = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        m = PIN.match(line.strip())
        if m:
            found[m.group(1).lower().replace('_', '-')] = m.group(2)
    return found


class DemoRequirementsTest(unittest.TestCase):
    def setUp(self):
        self.req = pins(ROOT / 'demo' / 'requirements.txt')
        self.lock = pins(ROOT / 'demo' / 'requirements.lock.txt')

    def test_every_dependency_is_pinned(self):
        for line in (ROOT / 'demo' / 'requirements.txt').read_text(encoding='utf-8').splitlines():
            line = line.split('#')[0].strip()
            if line:
                self.assertRegex(line, PIN, f'dépendance non épinglée : {line}')

    def test_pins_match_lock(self):
        for name, version in self.req.items():
            self.assertIn(name, self.lock, f'{name} absent de requirements.lock.txt')
            self.assertEqual(version, self.lock[name], f'{name} : {version} au lieu de {self.lock[name]}')

    def test_frontend_dependencies(self):
        for name in ('fastapi', 'uvicorn', 'python-multipart', 'httpx'):
            self.assertIn(name, self.req, f'{name} manque pour le frontend et ses tests')


class BaselinesRequirementsTest(unittest.TestCase):
    def test_nnunet_pin_matches_kaggle_kernels(self):
        req = pins(ROOT / 'baselines' / 'requirements.txt')
        self.assertIn('nnunetv2', req)
        for kernel in ('kernel_train.py', 'kernel_preprocess.py'):
            text = (ROOT / 'baselines' / 'kaggle' / kernel).read_text(encoding='utf-8')
            self.assertIn(f'nnunetv2=={req["nnunetv2"]}', text, kernel)


if __name__ == '__main__':
    unittest.main()
