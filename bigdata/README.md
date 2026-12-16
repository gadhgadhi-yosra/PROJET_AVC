# Segmentation des lésions d'AVC avec PySpark (ATLAS v3)

Projet Big Data : à partir des IRM T1 (NIfTI 3D) et des masques de lésion du jeu ATLAS v3, nous
construisons une table de voxels avec Spark, l'explorons avec Spark SQL, calculons des features de
voisinage, entraînons des modèles Spark ML, puis segmentons en continu des IRM qui arrivent dans un
dossier (Structured Streaming), avec monitoring et mesures d'optimisation.

## Prérequis

| Outil | Version testée | Remarque |
|---|---|---|
| Python | 3.12 | |
| Java (JDK) | 17 | `JAVA_HOME` doit pointer vers le JDK |
| Windows uniquement | `winutils.exe` et `hadoop.dll` (Hadoop 3.3.x) | dans `<HADOOP_HOME>\bin` |
| RAM | 8 Go minimum | le driver Spark utilise 2 Go |
| Disque | 8 Go libres | seuil vérifié au démarrage de chaque script |

Les données ATLAS v3 (`ATLAS3_Training_Raw`, dossiers `R001/`, `R002/`, ...) ne sont pas copiées :
elles sont lues sur place.

## Installation

```bash
cd bigdata
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate
pip install -r requirements.txt
# noyau Jupyter du venv, utilisé par notebooks/demonstration.ipynb
python -m ipykernel install --sys-prefix --name avc-bigdata --display-name "Python (avc-bigdata)"
```

Le notebook se lance après `run_all.py` (il relit les résultats et le modèle) :
`jupyter nbconvert --to notebook --execute --inplace notebooks/demonstration.ipynb`.

## Configuration

Tous les paramètres sont dans `src/config.py`. Les chemins et réglages principaux peuvent être
changés par variables d'environnement, sans toucher au code :

| Variable | Défaut | Rôle |
|---|---|---|
| `AVC_ATLAS_DIR` | `../data/ATLAS3_Training_Raw` | dossier des données ATLAS v3 |
| `HADOOP_HOME` | `../.tools/hadoop` | dossier contenant `bin\winutils.exe` (Windows) |
| `JAVA_HOME` | (système) | JDK 17 |
| `AVC_N_PATIENTS` | 40 | taille du sous-ensemble de patients |
| `AVC_SEED` | 42 | graine utilisée partout |
| `AVC_DRIVER_MEMORY` | 2g | mémoire du driver Spark |
| `AVC_PARALLELISME_NIFTI` | 2 | lectures NIfTI simultanées (RAM) |
| `AVC_MIN_DISQUE_GO`, `AVC_MIN_RAM_GO` | 8, 1 | seuils de la surveillance des ressources |
| `AVC_GRILLE_MODELES` | complete | `reduite` pour un essai rapide de l'étape 6 |

Exemple (PowerShell) :

```powershell
$env:AVC_ATLAS_DIR = "D:\donnees\ATLAS3_Training_Raw"
$env:HADOOP_HOME = "C:\hadoop"
$env:JAVA_HOME = "C:\Program Files\Java\jdk-17"
```

`PYSPARK_PYTHON` est fixé automatiquement sur l'interpréteur du venv.

## Exécution

Tout le projet, puis les tests :

```bash
python run_all.py                 # 40 patients, grille complète (environ 2 h)
python run_all.py --rapide        # 3 patients, grille réduite : vérification en quelques minutes
python run_all.py --depuis modelisation
python run_all.py --seulement streaming
python run_all.py --relances 30     # relance une étape arrêtée par la surveillance, après retour de la RAM
```

Attention : `--rapide` réécrit les tables (`data/voxels`, `data/features`, le modèle) avec 3 patients.
Relancer `python run_all.py` pour revenir aux 40 patients.

Étape par étape :

| Étape | Commande | Sorties principales |
|---|---|---|
| 2. Données | `python -m src.donnees` | `data/manifeste_patients.csv` |
| 3. Ingestion | `python -m src.ingestion` | `data/voxels/` (Parquet partitionné par patient), `data/patients/`, `reports/controle_lesions_ingestion.csv` |
| 4. Exploration | `python -m src.exploration` | `reports/figures/01` à `05`, `reports/exploration_*.csv` |
| 5. Features | `python -m src.features` | `data/features/{complet,train,test}`, `data/split_patients.csv` |
| 5. Comparaison du voisinage | `python -m src.features --comparer-voisinage --comparaison-seule --limite 10` | `reports/comparaison_voisinage.csv`, `reports/plans/` |
| 6. Spark ML | `python -m src.modelisation` | `models/meilleur_modele/`, `reports/resultats_modeles.csv`, figures 06-07 |
| 7. Spark avancé | `python -m src.avance` | `reports/spark_avance.md` |
| 8-9. Streaming et monitoring | `python -m src.streaming` | `reports/streaming_*.csv`, `reports/monitoring.md`, `logs/*.jsonl`, figure 08 |
| 10. Optimisation | `python -m src.optimisation` | `reports/benchmark.md`, figure 09 |

Le simulateur seul (dépôt d'IRM dans `data/incoming`) : `python -m src.simulateur`.

## Tests

```bash
python -m pytest                  # tous les tests
python -m pytest -m "not spark"   # tests rapides, sans session Spark
```

## Surveillance des ressources

Chaque script vérifie au démarrage l'espace disque et la RAM libres, puis les contrôle toutes les
5 secondes. Sous les seuils, les jobs Spark sont annulés, la session est arrêtée et le script sort
avec le code 2 (message dans `logs/projet.log`). Le dossier temporaire `data/spark_tmp` est vidé à la
fin de chaque exécution.

## Interface Spark

Pendant l'exécution d'un script, l'interface Spark est sur <http://localhost:4040> (le port exact
est écrit dans le journal au démarrage) :

- **Jobs** et **Stages** : durée, nombre de tâches, volume de shuffle de chaque étape ;
- **Storage** : DataFrames en cache et leur taille en mémoire / sur disque ;
- **SQL / DataFrame** : plan physique exécuté (après AQE), avec les métriques par opérateur ;
- **Structured Streaming** : débit, durée des lots et watermark de chaque requête (pendant `src.streaming`).

## Structure

```
bigdata/
  src/            un module par étape, config.py central
  tests/          tests pytest
  notebooks/      notebook de démonstration
  data/           tables produites (non versionnées)
  models/         meilleur modèle sauvegardé
  reports/        résultats, figures, notes pour le rapport
  logs/           journaux d'exécution
  run_all.py      exécution complète
```
