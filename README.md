# Projet AVC — segmentation des lésions et décalage inter-centres

Segmentation des lésions d'AVC sur IRM T1 (ATLAS v3, plusieurs dizaines de centres) et étude de la
généralisation à des centres absents de l'entraînement : mesurer le décalage, comparer les modèles,
tester des techniques de généralisation et d'adaptation.

**Rapport de référence : [`docs/Rapport_Projet_AVC.pdf`](docs/Rapport_Projet_AVC.pdf).**
La répartition des tâches est décrite dans [`docs/Repartition_Taches_Equipe.pdf`](docs/Repartition_Taches_Equipe.pdf).

## Les trois parties

| Partie | Contenu | Dossiers | Point d'entrée |
|---|---|---|---|
| Données, décalage et démonstration (Yosra) | Exploration, pipeline Spark (S4), QC, `splits.json` v2, distances entre centres (C6), empreinte du centre (S6), analyses S7–S10, démo Gradio et frontend web | `exploration/`, `preprocessing/`, `analysis/`, `integration/`, `demo/`, `frontend/` | [Suivi des 14 semaines](docs/pipeline/SUIVI_SEMAINES.md) |
| Modèles de segmentation (Anas) | CNN 2.5D (ResNet-34) et modèles ML, puis nnU-Net 3D (U-Net et ResEnc U-Net) entraîné sur Kaggle | `baselines/` | [`baselines/README.md`](baselines/README.md), [`baselines/kaggle/README.md`](baselines/kaggle/README.md) |
| Généralisation et adaptation (Fayfa) | Augmentations (intensité, BigAug, FDA, histogram matching), DANN, TENT, tableau d'ablation RQ3, analyse des échecs, adaptation continue contrôlée, modèle final C8 | `generalization/`, `adaptation/` | [`generalization/README.md`](generalization/README.md), [`adaptation/README.md`](adaptation/README.md) |

## Résultats principaux

Valeurs reprises des fichiers versionnés ; le détail et les tests statistiques sont dans le rapport.

| Résultat | Dice ID | Dice OOD | Source |
|---|---|---|---|
| CNN 2.5D ResNet-34 (découpage historique, 225 ID / 287 OOD) | 0,474 | 0,526 | `baselines/kaggle/report_opt/overall.csv` |
| nnU-Net 3D U-Net, 8 h + optimisation (même découpage) | 0,618 | 0,683 | `baselines/kaggle/report_opt/overall.csv` |
| U-Net 3D baseline, `splits.json` v2, pli 0 (185 ID / 265 OOD) | 0,646 | 0,553 | `adaptation/outputs/rq3/tableau_rq3.csv` |
| U-Net 3D + augmentation d'intensité (modèle C8), même pli | 0,656 | 0,577 | `adaptation/outputs/rq3/tableau_rq3.csv` |

## Environnements

Quatre environnements séparés, pour ne pas mélanger Spark, PyTorch GPU et la démo.
Les commandes ci-dessous sont pour Windows (PowerShell), depuis la racine du dépôt ;
sous macOS/Linux, remplacer `Scripts\python.exe` par `bin/python`.

| Environnement | Python | Dépendances | Sert à |
|---|---|---|---|
| `.venv-spark` | 3.12, Java 17 | [`requirements.txt`](requirements.txt) | Pipeline de prétraitement, QC, analyses S5–S10, atlas de la démo, tests de `tests/` |
| `.venv-dl` | 3.11, GPU NVIDIA (CUDA 12.6) | [`generalization/requirements-dl.txt`](generalization/requirements-dl.txt) | Généralisation, DANN, TENT, boucle RQ3, agrégation RQ3, modèle C8 appelé par la démo |
| `.venv-demo` | 3.12 | [`demo/requirements.lock.txt`](demo/requirements.lock.txt) | Démo Gradio, frontend FastAPI et leurs tests |
| nnU-Net / baselines | 3.11 (contrôleur Kaggle) | [`baselines/requirements.txt`](baselines/requirements.txt), CLI `kaggle` ≥ 2 | CNN 2.5D, modèles ML, pilotage de l'entraînement nnU-Net sur Kaggle |

```powershell
py -3.12 -m venv .venv-spark ; .venv-spark\Scripts\python.exe -m pip install -r requirements.txt
py -3.11 -m venv .venv-dl    ; .venv-dl\Scripts\python.exe -m pip install -r generalization\requirements-dl.txt
py -3.12 -m venv .venv-demo  ; .venv-demo\Scripts\python.exe -m pip install -r demo\requirements.lock.txt
```

L'environnement des baselines est décrit dans [`baselines/README.md`](baselines/README.md) et
[`baselines/kaggle/README.md`](baselines/kaggle/README.md). Sur Mac sans GPU, l'environnement CPU
`.venv-integration` remplace `.venv-dl` ([`integration/README.md`](integration/README.md)).

## Données

Les IRM ATLAS ne sont pas redistribuées : elles restent sous `data/`, ignoré par Git, et sont soumises à
l'accord d'utilisation ATLAS. Le dépôt ne contient que des rapports, des métriques et des figures.
`splits.json` (v2) fixe pour toute l'équipe l'entraînement, la validation, le test ID et le test OOD
(six centres OOD : R008, R028, R031, R034, R053, SOOP).
Livraison actuelle : 1 415 cas validés et exportés, 38 exclusions documentées
([synthèse QC par centre](analysis/reports/qc_by_center/README.md)).

Prétraitement (Spark) et contrôles : voir [`preprocessing/SEMAINE4.md`](preprocessing/SEMAINE4.md).
État de la livraison : `preprocessing/reports/delivery_audit.json`.

## Reproduire les résultats

### RQ1 et RQ3 (U-Net 3D, pli 0 de `splits.json` v2)

Les runs complètes se font sur GPU Kaggle ou Colab, une par technique, avec les notebooks de
`adaptation/kaggle/` (graine 2026, 40 000 itérations) ; le détail est dans
[`adaptation/README.md`](adaptation/README.md#kaggle--tableau-dablation-rq3).

```powershell
.venv-dl\Scripts\python.exe -m adaptation.train --technique baseline --fold 0 --smoke   # essai local rapide
.venv-dl\Scripts\python.exe adaptation\kaggle\make_notebooks.py --kernels-dir data\kaggle_kernels
# après les runs : sorties Kaggle téléchargées dans data\kaggle_sorties\<slug>\
$K = "data\kaggle_sorties"
.venv-dl\Scripts\python.exe -m adaptation.aggregate_rq3 `
    $K\rq3-baseline-fp32-pli0 $K\rq3-intensity-pli0 $K\rq3-bigaug-pli0 $K\rq3-fda-pli0 `
    $K\rq3-histogram-matching-pli0 $K\rq3-dann-v2-reprise-pli0 --output adaptation\outputs\rq3
.venv-dl\Scripts\python.exe -m adaptation.analyse_echecs $K\rq3-baseline-fp32-pli0 $K\rq3-fda-pli0 `
    $K\rq3-intensity-pli0 $K\rq3-adaptation-continue-pli0
```

`aggregate_rq3` produit le tableau d'ablation (`tableau_rq3.csv`, `tableau_rq3.md`), les comparaisons
appariées, les résultats par centre et par taille de lésion, et les figures de `figures/rq3/`. Avec ces six
runs, il redonne à l'identique les CSV versionnés dans `adaptation/outputs/rq3/`. Il faut nommer les runs :
le dossier `rq3-baseline-pli0`, une première baseline abandonnée et remplacée par la run fp32, ne doit pas
être agrégé. RQ1 correspond à la ligne « Baseline » de ce tableau (écart ID − OOD).

### nnU-Net 3D (Kaggle)

Depuis `baselines/`, avec un jeton Kaggle configuré : envoi des données, prétraitement, entraînement des
deux modèles, session d'optimisation, récupération des métriques et des graphiques.

```powershell
py -3.11 kaggle\run.py upload-data
py -3.11 kaggle\run.py preprocess
py -3.11 kaggle\run.py train final-unet --hours 8 --gpu-memory-target 8
py -3.11 kaggle\run.py train final-resenc --model resenc --hours 8 --gpu-memory-target 8
py -3.11 kaggle\launch_opt.py
py -3.11 kaggle\run.py fetch opt-unet
py -3.10 kaggle\report_opt_analysis.py
```

Les métriques par run sont versionnées dans `baselines/kaggle/runs/` ; les chiffres et graphiques du
rapport dans `baselines/kaggle/report_opt/`.

### Démo et frontend sous Windows

Le checkpoint du modèle C8 (`data/modeles/unet3d_intensity_pli0_best.pt`) est partagé par l'équipe et
n'est pas versionné. Le pont `demo/c8_bridge.py` exécute le modèle dans `.venv-dl` (ou dans
l'interpréteur indiqué par `AVC_C8_PYTHON`) et la démo reste dans `.venv-demo`.

```powershell
.venv-demo\Scripts\python.exe demo\setup_viewer.py          # une fois : visualiseur 3D local
$env:MPLCONFIGDIR = "$env:TEMP\avc-mpl"; $env:GRADIO_ANALYTICS_ENABLED = "False"
$env:AVC_PREDICT_ADAPTER = "c8_bridge:predict"               # facultatif : segmentation par le modèle C8
.venv-demo\Scripts\python.exe demo\app.py                    # démo : http://127.0.0.1:7860
.venv-demo\Scripts\python.exe frontend\server.py             # frontend : http://127.0.0.1:8000
```

Détails (atlas, alerte d'atypie, Docker, vidéo de secours) : [`demo/README.md`](demo/README.md) et
[`frontend/README.md`](frontend/README.md).

Les commandes nnU-Net et `analyse_echecs` ci-dessus n'ont pas été relancées sur cette machine : elles
demandent les données ATLAS prétraitées et, pour nnU-Net, un GPU Kaggle. Elles sont reprises telles quelles
de [`baselines/kaggle/README.md`](baselines/kaggle/README.md) et de la documentation de `adaptation/analyse_echecs.py`.

## Tests

```powershell
.venv-spark\Scripts\python.exe -m unittest discover -s tests
.venv-dl\Scripts\python.exe -m pytest generalization\tests adaptation\tests -q
$env:MPLCONFIGDIR = "$env:TEMP\avc-mpl"; .venv-demo\Scripts\python.exe -m unittest discover -s frontend\tests
.venv-demo\Scripts\python.exe -m unittest tests.test_c8_bridge
```

Les tests qui demandent des données réelles ou le checkpoint C8 sont ignorés quand ils sont absents.

## Documentation

| Sujet | Document |
|---|---|
| Rapport final | [`docs/Rapport_Projet_AVC.pdf`](docs/Rapport_Projet_AVC.pdf) |
| Suivi des 14 semaines | [`docs/pipeline/SUIVI_SEMAINES.md`](docs/pipeline/SUIVI_SEMAINES.md) |
| Exploration (S1–S2) | [`exploration/README.md`](exploration/README.md) |
| Pipeline, QC, découpages et export (S3–S4) | [`preprocessing/SEMAINE4.md`](preprocessing/SEMAINE4.md) |
| Statistiques et empreinte du centre (S5–S6) | [`analysis/README.md`](analysis/README.md) |
| Analyses Dice, temps et représentations (S7–S10) | [`analysis/ANALYSES_S7_S10.md`](analysis/ANALYSES_S7_S10.md) |
| Analyse S8 sur les scores historiques du CNN | [`analysis/reports/s8_historical/README.md`](analysis/reports/s8_historical/README.md) |
| Intégration des branches et des modèles | [`integration/README.md`](integration/README.md) |
| Remise technique entre membres | [`docs/pipeline/REMISE_EQUIPE.md`](docs/pipeline/REMISE_EQUIPE.md) |
| Soutenance | [`docs/pipeline/SOUTENANCE.md`](docs/pipeline/SOUTENANCE.md), [`docs/pipeline/Soutenance_Projet_AVC.pptx`](docs/pipeline/Soutenance_Projet_AVC.pptx) |
