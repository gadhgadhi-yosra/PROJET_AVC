"""Graine fixe de l'entraînement nnU-Net sur Kaggle : run.py -> CONFIG -> NNK_SEED -> trainer."""
import argparse
import importlib.util
import json
import os
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

KAGGLE = Path(__file__).resolve().parents[1] / 'baselines' / 'kaggle'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_nnunetv2(torch):
    """Modules nnunetv2 minimaux : le trainer de base note un tirage aléatoire fait pendant son __init__."""
    class nnUNetTrainer:
        def __init__(self, plans, configuration, fold, dataset_json, device):
            self.draw = torch.rand(4)  # comme l'initialisation des poids : dépend de la graine
            self.oversample_foreground_percent = 0.33
            self.num_val_iterations_per_epoch = 50

    names = ['nnunetv2', 'nnunetv2.training', 'nnunetv2.training.nnUNetTrainer',
             'nnunetv2.training.nnUNetTrainer.nnUNetTrainer']
    modules = {name: types.ModuleType(name) for name in names}
    modules[names[-1]].nnUNetTrainer = nnUNetTrainer
    return modules


try:
    import torch
except ImportError:  # environnement sans PyTorch (.venv-spark) : seul le test du trainer est ignoré
    torch = None


@unittest.skipIf(torch is None, 'PyTorch absent : lancer avec .venv-dl')
class TrainerSeedTest(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(sys.modules, fake_nnunetv2(torch))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.module = load('nnUNetTrainer_Kaggle', KAGGLE / 'nnUNetTrainer_Kaggle.py')

    def trainer(self, seed=None):
        env = {k: v for k, v in os.environ.items() if k != 'NNK_SEED'}
        if seed is not None:
            env['NNK_SEED'] = str(seed)
        with mock.patch.dict(os.environ, env, clear=True):
            return self.module.nnUNetTrainer_Kaggle({}, '3d_fullres', 0, {}, device=torch.device('cpu'))

    def test_same_seed_same_draws(self):
        a, b = self.trainer(7), self.trainer(7)
        self.assertTrue(torch.equal(a.draw, b.draw))
        self.assertEqual(a.seed, 7)

    def test_other_seed_other_draws(self):
        self.assertFalse(torch.equal(self.trainer(7).draw, self.trainer(8).draw))

    def test_default_seed(self):
        trainer = self.trainer()
        self.assertEqual(trainer.seed, 2026)
        self.assertTrue(torch.equal(trainer.draw, self.trainer(2026).draw))


class KernelEnvTest(unittest.TestCase):
    def test_seed_reaches_the_trainer_environment(self):
        kernel = load('kernel_train', KAGGLE / 'kernel_train.py')
        kernel.CONFIG = {'seed': 7, 'epochs': 1000}
        self.assertEqual(kernel.env()['NNK_SEED'], '7')
        kernel.CONFIG = {'epochs': 1000}
        without = {k: v for k, v in os.environ.items() if k != 'NNK_SEED'}
        with mock.patch.dict(os.environ, without, clear=True):
            self.assertNotIn('NNK_SEED', kernel.env())


class RunConfigTest(unittest.TestCase):
    def test_train_writes_the_seed_in_the_kernel_config(self):
        run = load('run_kaggle', KAGGLE / 'run.py')
        pushed = {}
        args = argparse.Namespace(name='essai', epochs=1000, hours=9.0, lr=None, iters=None, tta=0, ood_limit=None,
                                  val_limit=None, model='unet', resume_from=None, gpu_memory_target=None,
                                  batch_size=None, compile=False, save_every=None, restart=False, warmup=None,
                                  oversample=None, val_iters=None, seed=2026)
        with mock.patch.object(run, 'with_extras', lambda code: code), \
                mock.patch.object(run, 'username', lambda: 'compte-test'), \
                mock.patch.object(run, 'write_json', lambda path, obj: pushed.setdefault('config', obj)), \
                mock.patch.object(run, 'push_kernel', lambda slug, code, **kw: pushed.setdefault('code', code)):
            run.train(args)
        self.assertEqual(pushed['config']['seed'], 2026)
        line = next(l for l in pushed['code'].splitlines() if l.startswith('CONFIG = json.loads('))
        self.assertEqual(json.loads(eval(line[len('CONFIG = json.loads('):-1]))['seed'], 2026)


if __name__ == '__main__':
    unittest.main()
