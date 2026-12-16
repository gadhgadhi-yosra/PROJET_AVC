# Dossier de soutenance : Fayfa

Projet : segmentation des lésions d'AVC avec Spark (jeu ATLAS v3). Groupe : Fayfa, Yosra, Anas.  
Ma partie : configuration, choix des patients, ingestion, exploration (et leurs tests). Ordre de passage : **Fayfa**, puis Yosra, puis Anas. Temps : **environ 4 min**.

<div class="pitch">

**Mon fil en 4 minutes**

1. `config.py` : une seule SparkSession, réglée pour notre machine (2 Go, 16 partitions + AQE), avec des garde-fous RAM/disque.
2. `donnees.py` : 40 patients tirés parmi 1 453 (graine 42), 22 centres.
3. `ingestion.py` (**le cœur**) : les IRM NIfTI deviennent une table Spark de blocs de 2 mm, avec `mapInPandas`, en Parquet par patient. 7 931 189 blocs, aucune lésion perdue.
4. `exploration.py` : 2 % de lésion et intensité ×58 entre patients. D'où le sous-échantillonnage et le z-score par patient chez Yosra.

</div>

## 1. Résumé commun : architecture et chiffres clés

<div class="resume">

**Le projet.** À partir des IRM T1 3D et des masques de lésion du jeu ATLAS v3, on construit avec Spark une table de blocs d'environ 2 mm. On calcule des features de voisinage et de symétrie, puis des modèles Spark ML disent, bloc par bloc, « lésion ou pas ». Le meilleur modèle segmente ensuite en continu des IRM qui arrivent (Structured Streaming), avec monitoring et mesures d'optimisation.

```
ATLAS v3 : 1 453 sujets, 55 centres (NIfTI .nii.gz, lus sur place)
  │
  ├─ [Fayfa] donnees.py      tirage de 40 patients (graine 42)          → manifeste_patients.csv
  ├─ [Fayfa] ingestion.py    mapInPandas + nibabel, blocs ~2 mm         → data/voxels (Parquet, partitionBy patient_id)
  ├─ [Fayfa] exploration.py  Spark SQL : déséquilibre, intensités       → figures 01-05
  ├─ [Yosra] features.py     z-score, fenêtres, symétrie (cache), découpage par patient, sous-échantillonnage
  ├─ [Yosra] modelisation.py Ecreteur → VectorAssembler → StandardScaler → LR / RF / GBT, CV par patient
  ├─ [Yosra] avance.py       broadcast, AQE, élagage, UDF                → spark_avance.md
  ├─ [Anas]  streaming.py    requête 1 : segmentation (foreachBatch, écriture idempotente)
  │                          requête 2 : stream-statique + watermark 5 min + fenêtres 10 min
  ├─ [Anas]  monitoring.py   StreamingQueryListener, alertes ≥ 50 mL     → monitoring.md
  └─ [Anas]  optimisation.py cache, partitions de shuffle, repartition  → benchmark.md
Transversal [Fayfa] : config.py (SparkSession unique, surveillance RAM/disque), run_all.py, tests (50)
```

| Étape | Chiffres clés |
|---|---|
| Données | 40 patients de 22 centres ; 123,4 M voxels de cerveau → **7 931 189 blocs** (24 Mo de Parquet) ; **2,01 %** de lésion (49 sains pour 1) ; aucune lésion perdue à l'agrégation |
| Exploration | intensité médiane ×58 entre patients → z-score par patient (rapport de dispersion entre patients / dans un patient : 1,75 → 0,06) |
| Features | 13 features ; train 27 patients (**471 152 blocs**, 3 sains : 1 lésion) ; test 13 patients (2 701 404 blocs, 1,55 % de lésion, non modifié) ; cache du voisinage 45,6 → 36,6 s |
| Modèles (test) | **RF retenu** sur l'AUC PR de CV (0,785) : **Dice 0,402**, Dice moyen par patient 0,233, AUC ROC 0,907 ; Dice LR 0,313, GBT 0,406 ; feature n° 1 : `asym_moy6` (0,30) ; limite : petites lésions |
| Spark avancé | broadcast 1,14 s contre sort-merge 2,99 s ; AQE 27 tâches contre 408 ; élagage 3 tâches contre 17 ; native 0,34 s < Pandas UDF 9,64 s < UDF Python 12,42 s |
| Streaming | 6 IRM jamais vues (une toutes les 8 s) en 144 s ; Dice moyen 0,46 ; 4 alertes ; IRM en retard écartée par le watermark ; un lot rejoué n'écrit rien en double |
| Optimisation | cache ×1,92 ; 200 partitions sans AQE 53,8 s contre 4,7 s (16 + AQE) ; `repartition` : 10 fichiers au lieu de 80, ×2,5 |
| Environnement | Spark 4.2 `local[*]` (8 cœurs), driver 2 Go, 16 partitions de shuffle + AQE, Python 3.12, Windows 11 |

**Principes** : une seule SparkSession ; rien de gros ne revient sur le driver (`collect`/`toPandas` sur des agrégats seulement) ; pas de fuite (découpage, plis et seuil par patient, sans le test) ; chaque choix est mesuré (médiane de 3, plans dans `reports/plans/`).

</div>

## 2. Mes fichiers

### `src/ingestion.py` : des IRM à la table de blocs (fichier central)

**Ce que fait le fichier.** Spark distribue la liste des patients à 2 workers Python. Chaque worker lit l'IRM et le masque avec nibabel, tranche par tranche, et les découpe en blocs d'environ 2 mm (moyenne d'intensité, part de cerveau, part de lésion, label). La table est écrite en Parquet, partitionnée par `patient_id`, puis une requête SQL vérifie qu'aucune lésion n'est perdue.

| Fonction | Rôle |
|---|---|
| `taille_bloc` | nombre de voxels par bloc sur chaque axe pour faire ~2 mm (1 mm → 2×2×2, SOOP 0,5 mm → 4×4×4) |
| `agreger_volume` / `_blocs` | moyenne par blocs avec numpy (`pad` + `reshape`), garde les blocs ≥ 50 % cerveau ou avec lésion, label au vote majoritaire |
| `_udf_voxels` | fonction des workers via `mapInPandas` : 1 patient en entrée → ses milliers de blocs en sortie |
| `manifeste_spark` | exactement 2 partitions, patients en alternance : au plus 2 NIfTI lus en même temps |
| `ingerer` | `mapInPandas` puis `write.partitionBy("patient_id").parquet` (45,3 s pour 40 patients) |
| `controler_lesions` | requête Spark SQL (CTE + `LEFT JOIN`) : lésion reconstituée = lésion d'origine, pour chaque patient |
| `orientation`, `ecrire_table_patients` | orientation des axes (pour la symétrie de Yosra) et petite table de 40 patients |

**Questions probables**
- *Pourquoi des blocs et pas les voxels ?* 123 M voxels de tailles différentes selon le centre. Les blocs donnent une grille commune et 7,9 M lignes.
- *Pourquoi `mapInPandas` et pas une UDF ?* Une ligne (un patient) devient des milliers de lignes ; une UDF rend une seule valeur. Spark ne sait pas lire le NIfTI, nibabel si.
- *Pourquoi seulement 2 partitions ?* Une partition = un worker qui lit un NIfTI. Avec 8, un worker a été tué faute de mémoire ; avec 2, aucun incident.
- *Pourquoi tranche par tranche ?* Un volume SOOP fait ~780 Mo en mémoire, avec ~3 Go libres.
- *Pourquoi partitionner par patient ?* Les étapes suivantes travaillent par patient : un filtre sur un patient lit 1 dossier (3 tâches au lieu de 17).
- *Pourquoi Parquet ?* Colonnes, compressé, typé : 24 Mo pour 7,9 M blocs.
- *Comment prouver qu'on ne perd rien ?* Somme des fractions de lésion × voxels par bloc = voxels de lésion d'origine : écart nul pour les 40 patients.

### `src/config.py` : la configuration commune

**Ce que fait le fichier.** Tous les chemins et réglages au même endroit, et une seule SparkSession pour tout le projet, protégée par des garde-fous mémoire et disque.

- `get_spark` / `stop_spark` : crée (une seule fois) puis arrête la session : `local[*]`, driver 2 Go, 16 partitions de shuffle, AQE, Arrow, fuseau UTC.
- `verifier_ressources` + classe `Surveillance` : avant et pendant les calculs, vérifie disque ≥ 8 Go et RAM ≥ 1 Go (fil de fond, toutes les 5 s).
- `lancer` / `_arret_urgence` : en cas d'alerte, annule les jobs, arrête Spark, sort avec le code 2 (« relançable »).
- Constantes : `SEED = 42`, `N_PATIENTS = 40`, `TAILLE_BLOC_MM = 2`, `SEUIL_LESION = 0.5`, `PARALLELISME_NIFTI = 2`.

**Questions probables**
- *Pourquoi 2 Go sur une machine de 16 Go ?* ~3 Go libres au repos ; avec 4-6 Go, la RAM tombait à 0 et le fichier d'échange remplissait le disque.
- *Pourquoi 16 partitions et pas 200 ?* 8 cœurs et quelques millions de lignes : 200 sans AQE = 53,8 s, 16 avec AQE = 4,7 s (mesuré par Anas).
- *Spark ne gère pas déjà la mémoire ?* Seulement son tas Java, pas la RAM des autres programmes. La surveillance a déjà arrêté proprement des jobs.

### Fichiers secondaires (en une phrase)

- **`src/donnees.py`** : trouve les 1 453 sujets ATLAS qui ont un masque (`decouvrir_patients`), en tire 40 avec la graine 42 après un tri (`selectionner`), vérifie que l'IRM et le masque ont les mêmes dimensions en lisant seulement l'en-tête (`verifier_entetes`), et écrit le manifeste CSV de 40 lignes.
- **`src/exploration.py`** : requêtes Spark SQL sur des vues (`enregistrer_vues`) pour mesurer le déséquilibre (`desequilibre` : 2,01 %, 49 sains pour 1), les classes de taille de lésion (`classes_taille`), l'intensité par patient (`intensite_par_patient`, `percentile_approx` : ×58) et l'effet du z-score (`rapport_inter_intra` : 1,75 → 0,06). Seuls de petits agrégats reviennent au driver pour les 5 figures.
- **`run_all.py`** : lance les 8 étapes dans l'ordre, chacune dans son processus ; relance une étape arrêtée par la surveillance (code 2) quand la RAM remonte ; options `--depuis` et `--rapide`.
- **`src/outils.py`** : `vers_markdown`, tableau pandas → markdown pour les rapports.
- **Notebook, cellules 0 à 7** : démarre Spark avec `config.get_spark()`, relit la table de blocs (SQL : 40 patients, 7 931 189 blocs, 2,01 %), le contrôle (40 « ok ») et les figures avant/après z-score.
- **Tests** (`conftest`, `test_config`, `test_donnees`, `test_ingestion`, `test_exploration`) : une session Spark partagée ; garde-fous avec des mesures simulées ; données ATLAS factices ; moyenne et label calculés à la main ; ingestion Spark de bout en bout.

**Questions probables sur ces fichiers**
- *Pourquoi trier avant de tirer ?* L'ordre de `glob` dépend du système de fichiers : après le tri, seule la graine décide.
- *Pourquoi l'exploration ?* Elle justifie deux choix de la suite : z-score par patient (×58) et gestion du déséquilibre (2 %).
- *Le `toPandas` est-il dangereux ?* Non : il ne ramène que des agrégats (2 ou 40 lignes, des comptes d'histogramme).

## 3. Nettoyage des données (en bref)

| Règle | Où | Chiffre |
|---|---|---|
| Sujets sans masque ignorés | `donnees.py` | 1 453 sujets complets, 55 centres |
| Tirage reproductible (tri + graine 42) | `donnees.py` | 40 patients, 22 centres |
| IRM et masque de tailles différentes exclus | `donnees.py` | 0 exclu |
| Blocs hors cerveau retirés (garde si ≥ 50 % cerveau ou lésion) | `ingestion.py` | 123,4 M voxels → 7 931 189 blocs |
| Label au vote majoritaire (seuil 0,5) | `ingestion.py` | 159 565 blocs de lésion (2,01 %) |
| Contrôle « aucune lésion perdue » | `ingestion.py` | écart nul pour les 40 patients |
| Vue `cerveau` pour les statistiques | `exploration.py` | 7 929 600 blocs |
| Z-scores extrêmes (> 5) retirés des seules figures | `exploration.py` | 19 blocs |

Limite connue : la règle de garde utilise le masque (1 589 blocs hors cerveau gardés pour leur lésion). Effet faible : importance de `frac_cerveau` 0,004.

<div class="saut"></div>

## 4. Questions de cours : fondamentaux du Big Data et de Spark

- **Les 5 V ?** Volume, Vitesse, Variété, Véracité, Valeur. *Chez nous :* 123 M voxels pour 40 patients ; une IRM toutes les 8 s en streaming ; NIfTI, CSV, JSON ; intensité ×58 entre centres ; alertes ≥ 50 mL.
- **Hadoop ?** Écosystème de stockage et calcul distribués : HDFS, MapReduce, YARN. *Chez nous :* pas de cluster, mais Spark écrit avec les bibliothèques Hadoop (d'où `winutils.exe` sous Windows).
- **HDFS ?** Fichiers découpés en blocs de 128 Mo, copiés 3 fois ; le NameNode sait où est chaque bloc ; on envoie le calcul vers les données. *Chez nous :* disque local ; sur un cluster, `data/voxels` irait sur HDFS.
- **MapReduce ou Spark ?** MapReduce écrit sur disque après chaque job ; Spark enchaîne les étapes en mémoire, optimise le plan, et offre SQL, ML, streaming. *Chez nous :* features en un seul plan, CV itérative (12 entraînements pour RF).
- **Driver, exécuteurs, cluster manager ?** Le driver planifie les tâches, les exécuteurs les exécutent et gardent cache et shuffle, le cluster manager attribue les ressources. *Chez nous :* `local[*]` = tout dans une JVM, 8 threads.
- **SparkSession ?** Point d'entrée unique : configuration, lecture/écriture, SQL. *Chez nous :* une seule, via `config.get_spark()`.
- **RDD ou DataFrame ?** RDD = objets sans schéma, non optimisables ; DataFrame = colonnes typées, optimisé par Catalyst et Tungsten. *Chez nous :* un seul RDD (`manifeste_spark`) pour contrôler le nombre de partitions.
- **Transformation ou action ?** Une transformation décrit (`filter`, `join`), une action calcule (`count`, `write`). *Chez nous :* `mapInPandas` ne lit rien ; c'est l'écriture Parquet qui lance la lecture des 40 NIfTI.
- **Évaluation paresseuse ?** Rien ne s'exécute avant une action ; Spark optimise le plan entier. *Chez nous :* Catalyst supprime les fenêtres quand une action ne les lit pas.
- **DAG ?** Graphe des opérations, coupé en stages aux shuffles ; sert aussi à recalculer une partition perdue.
- **Job, stage, tâche ?** Une action = un job ; coupé en stages aux shuffles ; une tâche par partition. *Chez nous :* 408 tâches sans AQE contre 27 avec.
- **Partitions : combien ?** Quelques tâches par cœur. *Chez nous :* 16 + AQE ; 2 partitions à l'ingestion.
- **Parquet ou CSV ?** Parquet : colonnes, compressé, typé, filtres poussés, élagage de partitions. *Chez nous :* 24 Mo pour 7,9 M blocs.
- **Spark SQL ?** SQL et DataFrames passent par le même optimiseur. *Chez nous :* `controler_lesions` (CTE + `LEFT JOIN`), vues de l'exploration.
- **mapInPandas ?** Envoie des lots de lignes à Python en DataFrames pandas (Arrow), N lignes en sortie, schéma déclaré, sans shuffle. *Chez nous :* `_udf_voxels`.
