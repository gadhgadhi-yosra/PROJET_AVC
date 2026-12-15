# Frontend web — Projet AVC

Application web unique qui présente tout le projet : exploration et QC, prétraitement Spark,
domain shift, modèles et Dice, adaptation (DANN / TENT), démo IRM avec vue 3D, et galerie des figures.

## Lancement

```sh
# environnement de la démo (FastAPI, nibabel, matplotlib déjà installés)
.venv-demo/bin/python demo/setup_viewer.py        # une fois : NiiVue local pour la vue 3D
GRADIO_ANALYTICS_ENABLED=False .venv-demo/bin/python frontend/server.py
```

Ouvrir http://127.0.0.1:8000. L'API JSON est documentée sur `/api/docs`.
Variables facultatives : `AVC_PORT`, `AVC_HOST`, `AVC_PREDICT_ADAPTER` (modèle de l'équipe).

Pour segmenter une IRM sans masque avec le modèle final C8 (checkpoint dans `data/modeles/`,
voir `demo/README.md`) :

```sh
AVC_PREDICT_ADAPTER=c8_bridge:predict GRADIO_ANALYTICS_ENABLED=False .venv-demo/bin/python frontend/server.py
```

## Tester les modèles et cas d'échec

- **Tester les modèles** (`#tests`) : choisir un sujet de test ID ou OOD présent dans `data/ATLAS3_Training_Raw`
  (non versionné), lancer le modèle branché (`AVC_PREDICT_ADAPTER=c8_bridge:predict`) et comparer sa prédiction au
  masque annoté : Dice en direct, volumes, coupes annotation / prédiction et vue 3D NiiVue (rouge : annotation,
  vert : prédiction). Le tableau rappelle le Dice de chaque technique RQ3 pour ce sujet
  (`adaptation/outputs/rq3/par_sujet`). Deux cas sont mis en avant : `sub-r031s006` (bon cas OOD, Dice ≈ 0,745)
  et `sub-r008s001` (lésion aiguë à J1, Dice ≈ 0).
- **Cas d'échec** (`#echecs`) : Dice par centre OOD et par technique, par volume de lésion, zoom R008 / R053 et
  pires sujets OOD du C8, lus dans `adaptation/outputs/rq3/echecs`.
- Le bouton **Gradio** du menu ouvre la démo Gradio (port 7860), qui garde les régions de l'atlas, l'alerte OOD
  et le visualiseur `/viewer/`.

## Principes

- Les chiffres viennent **uniquement** des rapports versionnés (`analysis/reports`,
  `preprocessing/reports`, `baselines/outputs`, `integration/reports`, `generalization/calibration.json`).
  Rien n'est simulé : quand une expérience manque (plis C1 v2, DANN/TENT entraînés), la page le dit.
- La démo réutilise `demo/core.py` ; les fichiers envoyés sont supprimés après l'analyse.
- Aucune étape de build et aucun CDN : HTML/CSS/JS et graphiques SVG faits maison, utilisables hors ligne.
- Seules les figures PNG des dossiers de résultats sont servies (`/files/...`), jamais les données brutes.

## Structure

| Fichier | Rôle |
|---|---|
| `server.py` | API FastAPI : `/api/overview`, `/qc`, `/preprocessing`, `/shift`, `/models`, `/adaptation`, `/figures`, `/model-tests`, `/failures`, `POST /api/analyze`, `POST /api/model-tests/run`, `POST /api/model-tests/upload` |
| `static/index.html` | Squelette, navigation latérale |
| `static/app.js` | Une fonction de rendu par page (routage par `#ancre`) |
| `static/charts.js` | Barres, barres empilées, intervalles, nuage de points, courbe (SVG) |
| `static/styles.css` | Thème clair / sombre, mise en page responsive |

## Tests

```sh
MPLCONFIGDIR=/tmp/avc-mpl .venv-demo/bin/python -m unittest discover -s frontend/tests -v
```
