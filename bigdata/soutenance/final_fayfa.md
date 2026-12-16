# Dossier de soutenance : Fayfa

Projet : segmentation des lésions d'AVC avec Spark (jeu ATLAS v3). Groupe : Fayfa, Yosra, Anas.  
Ma partie : configuration, choix des patients, ingestion, exploration (et leurs tests). Ordre de passage : Fayfa, puis Yosra, puis Anas.

<a id="sommaire"></a>

## Table des matières

<div class="toc">

- [1. Résumé commun : architecture et chiffres clés](#resume)
- [2. Cellule par cellule, dans l'ordre du pipeline (54 cellules)](#cellules)
    - [Étape 1 : la configuration commune (`src/config.py`)](#g1)
        - [2.1. Bloc « Chemins »](#c1)
        - [2.2. Bloc « Paramètres des expériences »](#c2)
        - [2.3. Bloc « Paramètres Spark »](#c3)
        - [2.4. Fonction `get_logger`](#c4)
        - [2.5. Fonction `configurer_environnement`](#c5)
        - [2.6. Bloc « Contrôle des ressources »](#c6)
        - [2.7. Classe `Surveillance`](#c7)
        - [2.8. Fonctions `_arret_urgence` et `lancer`](#c8)
        - [2.9. Fonction `nettoyer_spark_tmp`](#c9)
        - [2.10. Fonction `get_spark`](#c10)
        - [2.11. Fonction `stop_spark`](#c11)
        - [2.12. Notebook, cellules 0 et 1 : présentation et démarrage](#c12)
    - [Étape 2 : choisir les patients (`src/donnees.py`)](#g2)
        - [2.13. Classe `Patient`](#c13)
        - [2.14. Fonctions `lire_metadonnees` et `_vers_float`](#c14)
        - [2.15. Fonction `decouvrir_patients`](#c15)
        - [2.16. Fonction `selectionner`](#c16)
        - [2.17. Fonction `verifier_entetes`](#c17)
        - [2.18. Fonctions `ecrire_manifeste`, `lire_manifeste`, `preparer_sous_ensemble` et `main`](#c18)
    - [Étape 3 : des IRM à la table de blocs (`src/ingestion.py`)](#g3)
        - [2.19. Schémas `SCHEMA_VOXELS` et `SCHEMA_CONTROLE`](#c19)
        - [2.20. Fonction `taille_bloc`](#c20)
        - [2.21. Fonction `_blocs`](#c21)
        - [2.22. Fonction `agreger_volume`](#c22)
        - [2.23. Fonction `lire_patient`](#c23)
        - [2.24. Fonction `_udf_voxels`](#c24)
        - [2.25. Fonction `_udf_controle`](#c25)
        - [2.26. Fonction `manifeste_spark`](#c26)
        - [2.27. Fonction `ingerer`](#c27)
        - [2.28. Fonction `controler_lesions`](#c28)
        - [2.29. Fonction `orientation`](#c29)
        - [2.30. Fonction `ecrire_table_patients`](#c30)
        - [2.31. Fonction `main` de l'ingestion](#c31)
        - [2.32. Notebook, cellules 2 et 3 : la table de voxels](#c32)
        - [2.33. Notebook, cellules 4 et 5 : le contrôle de l'ingestion](#c33)
    - [Étape 4 : comprendre les données (`src/exploration.py`)](#g4)
        - [2.34. Constantes et fonction `style_axes`](#c34)
        - [2.35. Fonction `enregistrer_vues`](#c35)
        - [2.36. Fonction `desequilibre`](#c36)
        - [2.37. Fonction `classes_taille`](#c37)
        - [2.38. Fonction `intensite_par_patient`](#c38)
        - [2.39. Fonctions `cerveau_zscore` et `zscore_par_patient`](#c39)
        - [2.40. Fonctions `resume_centres` et `centres_principaux`](#c40)
        - [2.41. Fonction `histogramme`](#c41)
        - [2.42. Fonction `rapport_inter_intra`](#c42)
        - [2.43. Fonctions de figures (`fig_desequilibre` à `fig_lesion_vs_sain`)](#c43)
        - [2.44. Fonction `main` de l'exploration](#c44)
        - [2.45. Notebook, cellules 6 et 7 : les différences entre centres](#c45)
    - [Outils et enchaînement](#g5)
        - [2.46. Fonction `vers_markdown`](#c46)
        - [2.47. `run_all.py` : liste `ETAPES` et fonction `executer`](#c47)
        - [2.48. `run_all.py` : fonctions `attendre_ram` et `executer_avec_relances`](#c48)
        - [2.49. `run_all.py` : fonction `main`](#c49)
    - [Tests de ma partie](#g6)
        - [2.50. `tests/conftest.py`](#c50)
        - [2.51. `tests/test_config.py`](#c51)
        - [2.52. `tests/test_donnees.py`](#c52)
        - [2.53. `tests/test_ingestion.py`](#c53)
        - [2.54. `tests/test_exploration.py`](#c54)
- [3. Nettoyage des données de ma partie](#nettoyage)
- [4. Questions de cours : fondamentaux du Big Data et de Spark (15 questions)](#cours)
    - [4.1. Quels sont les 5 V du Big Data ?](#q1)
    - [4.2. Qu'est-ce que Hadoop ?](#q2)
    - [4.3. Qu'est-ce que HDFS ?](#q3)
    - [4.4. MapReduce ou Spark : quelle différence ?](#q4)
    - [4.5. Décrivez l'architecture de Spark : driver, exécuteurs, cluster manager.](#q5)
    - [4.6. Qu'est-ce que la SparkSession ?](#q6)
    - [4.7. RDD ou DataFrame ?](#q7)
    - [4.8. Transformation ou action ?](#q8)
    - [4.9. Qu'est-ce que l'évaluation paresseuse ?](#q9)
    - [4.10. Qu'est-ce que le DAG ?](#q10)
    - [4.11. Job, stage, tâche : quelle différence ?](#q11)
    - [4.12. Qu'est-ce qu'une partition, et combien en faut-il ?](#q12)
    - [4.13. Pourquoi Parquet plutôt que CSV ?](#q13)
    - [4.14. Qu'est-ce que Spark SQL ?](#q14)
    - [4.15. Qu'est-ce que mapInPandas ?](#q15)

</div>

<div class="saut"></div>

<a id="resume"></a>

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

<div class="saut"></div>

<a id="cellules"></a>

## 2. Cellule par cellule, dans l'ordre du pipeline

Une « cellule » est une cellule du notebook ou un bloc (fonction, classe, groupe de constantes) de mes fichiers `.py`. Pour chacune : ce qu'elle fait, ce qui le fait dans le code, et les questions que la prof peut poser, avec une réponse courte.

<a id="g1"></a>

### Étape 1 : la configuration commune (`src/config.py`)

<a id="c1"></a>

#### 2.1. Bloc « Chemins »
- **Ce qu'elle fait :** donne à chaque étape l'endroit où lire et écrire ses données. Les IRM ATLAS sont lues sur place, sans copie.
- **Ce qui le fait :** les constantes `PROJET_DIR`, `ATLAS_DIR`, `VOXELS_DIR`, `FEATURES_DIR`, `CHECKPOINT_DIR`, `SPARK_TMP_DIR`… et la fonction `_chemin_env`, dans `src/config.py` (lignes 16-46).
- **Questions possibles :**
  - *Pourquoi ne pas écrire les chemins en dur ?* Le dossier du projet est retrouvé à partir du fichier lui-même : le code marche d'où qu'on le lance. Une variable d'environnement (`AVC_ATLAS_DIR`) permet de déplacer les données sans toucher au code.
  - *Pourquoi les fichiers temporaires de Spark dans le projet ?* `SPARK_TMP_DIR` (`data/spark_tmp`) reçoit les fichiers de shuffle et de débordement. On peut ainsi les mesurer et les vider nous-mêmes, au lieu de remplir `%TEMP%`.

<a id="c2"></a>

#### 2.2. Bloc « Paramètres des expériences »
- **Ce qu'elle fait :** regroupe tous les réglages du projet : graine, taille des blocs, seuils, nombre de patients, réglages du streaming.
- **Ce qui le fait :** les constantes `SEED = 42`, `N_PATIENTS = 40`, `TAILLE_BLOC_MM = 2.0`, `SEUIL_LESION = 0.5`, `SEUIL_CERVEAU = 0.5`, `PARALLELISME_NIFTI = 2`, `MIN_DISQUE_GO = 8`, `MIN_RAM_GO = 1`, `PART_TEST`, `N_FOLDS`, `RATIO_SAIN_LESION`…, dans `src/config.py` (lignes 48-92).
- **Questions possibles :**
  - *Pourquoi une graine fixe ?* Pour la reproductibilité : même tirage de patients, même découpage, mêmes modèles à chaque exécution.
  - *Pourquoi seulement 2 lectures de NIfTI en même temps ?* Mesuré : avec 8, un worker Python a été tué faute de mémoire ; avec 4, la RAM libre est tombée à 0,94 Go. Avec 2, l'ingestion des 40 patients prend 45,3 s sans incident.
  - *Pourquoi tout dans un seul fichier ?* Une seule source de vérité : chaque étape lit la même valeur, et on peut tout changer sans chercher dans le code.

<a id="c3"></a>

#### 2.3. Bloc « Paramètres Spark »
- **Ce qu'elle fait :** fixe les réglages de la session Spark : mode local, mémoire, partitions de shuffle, AQE, Arrow, fuseau horaire.
- **Ce qui le fait :** `SPARK_MASTER = local[*]`, `SPARK_DRIVER_MEMORY = 2g`, `SPARK_SHUFFLE_PARTITIONS = 16` et le dictionnaire `SPARK_CONF` (AQE, Arrow, `sessionTimeZone = UTC`, `faulthandler`…), dans `src/config.py` (lignes 94-115).
- **Questions possibles :**
  - *Pourquoi 2 Go seulement sur une machine de 16 Go ?* Environ 3 Go seulement sont libres au repos. Avec 6 Go puis 4 Go, la RAM libre est tombée à 0,03 Go et le fichier d'échange de Windows a rempli le disque. Avec 2 Go, Spark déborde sur disque au lieu de mettre le système en danger.
  - *Pourquoi 16 partitions de shuffle et pas 200 ?* 8 cœurs et quelques millions de lignes : 200 crée beaucoup de tâches presque vides. Mesuré par Anas : 53,84 s avec 200 sans AQE, 4,67 s avec 16 et AQE.
  - *Pourquoi le fuseau UTC ?* Il a corrigé un vrai bug du streaming : une heure locale relue comme UTC donnait une heure de décalage.

<a id="c4"></a>

#### 2.4. Fonction `get_logger`
- **Ce qu'elle fait :** crée un journal qui écrit à la fois dans la console et dans `logs/projet.log`.
- **Ce qui le fait :** la fonction `get_logger`, avec le module `logging` de Python, dans `src/config.py` (lignes 119-134).
- **Questions possibles :**
  - *Pourquoi tester si le logger a déjà des sorties ?* Sinon, chaque appel ajouterait une sortie de plus, et chaque ligne serait écrite plusieurs fois.
  - *À quoi sert le fichier de journal ?* À garder une trace de chaque exécution : durées, chiffres, alertes. C'est là qu'on a retrouvé l'étape où le PC s'était arrêté.

<a id="c5"></a>

#### 2.5. Fonction `configurer_environnement`
- **Ce qu'elle fait :** prépare les variables d'environnement avant le démarrage de Spark.
- **Ce qui le fait :** la fonction `configurer_environnement` : `PYSPARK_PYTHON`, `SPARK_LOCAL_DIRS` et `HADOOP_HOME` (avec `winutils.exe`), dans `src/config.py` (lignes 138-153).
- **Questions possibles :**
  - *Pourquoi imposer le Python des workers ?* Pour qu'ils utilisent le même Python que le driver, celui du venv qui contient nibabel. Sinon un worker pourrait démarrer sans nibabel.
  - *Qu'est-ce que `winutils.exe` ?* Spark écrit ses fichiers avec les bibliothèques Hadoop, qui en ont besoin sous Windows. Sans lui, l'écriture Parquet échoue : le code s'arrête avec un message clair.

<a id="c6"></a>

#### 2.6. Bloc « Contrôle des ressources »
- **Ce qu'elle fait :** vérifie, avant de démarrer Spark, qu'il reste assez de disque et de RAM. Sinon, le script s'arrête proprement.
- **Ce qui le fait :** la classe `RessourcesInsuffisantes` et les fonctions `ressources_libres` (`shutil.disk_usage` et `psutil`) et `verifier_ressources`, dans `src/config.py` (lignes 156-182).
- **Questions possibles :**
  - *Pourquoi ces seuils (8 Go de disque, 1 Go de RAM) ?* Le shuffle et le cache débordent sur disque, et Windows agrandit son fichier d'échange quand la RAM manque. Sous ces seuils, on a déjà vu le disque se remplir.
  - *Pourquoi une exception qui hérite de `SystemExit` ?* C'est un arrêt volontaire, pas un plantage : le script sort avec un message clair au lieu d'une longue trace d'erreur.

<a id="c7"></a>

#### 2.7. Classe `Surveillance`
- **Ce qu'elle fait :** pendant les calculs, un fil de fond mesure le disque et la RAM toutes les 5 s, garde les minimums et déclenche un arrêt si un seuil est franchi.
- **Ce qui le fait :** la classe `Surveillance` (méthodes `demarrer`, `arreter`, `controler`, `_boucle`), avec `threading.Thread`, dans `src/config.py` (lignes 185-230).
- **Questions possibles :**
  - *Spark ne gère pas déjà la mémoire ?* Il gère son tas Java, pas la RAM des autres programmes ni le fichier d'échange. Cas réel : un autre programme a pris 4,9 Go pendant nos calculs ; la surveillance a arrêté les jobs proprement.
  - *Comment la tester sans remplir la machine ?* La mesure et l'action peuvent être remplacées : `test_config.py` lui donne des mesures simulées.

<a id="c8"></a>

#### 2.8. Fonctions `_arret_urgence` et `lancer`
- **Ce qu'elle fait :** en cas d'alerte, annule tous les jobs Spark, arrête la session et fait sortir le script avec le code 2. Les vraies erreurs passent sans être masquées.
- **Ce qui le fait :** `_arret_urgence` (avec `cancelAllJobs` puis `stop` de Spark) et `lancer`, qui enveloppe le `main` de chaque étape, dans `src/config.py` (lignes 236-262).
- **Questions possibles :**
  - *Pourquoi le code de sortie 2 ?* Pour distinguer « arrêté faute de ressources, on peut relancer » (2) d'un vrai bug (1). `run_all.py` ne relance que le code 2.
  - *Pourquoi ne pas interrompre directement le programme principal ?* Essayé : l'interruption tombait au milieu d'un échange entre Python et la JVM et donnait des erreurs confuses. Annuler les jobs est plus propre.

<a id="c9"></a>

#### 2.9. Fonction `nettoyer_spark_tmp`
- **Ce qu'elle fait :** vide le dossier des fichiers temporaires de Spark, restes d'une exécution interrompue.
- **Ce qui le fait :** la fonction `nettoyer_spark_tmp` (parcours du dossier, puis `shutil.rmtree`), dans `src/config.py` (lignes 265-281) ; le journal indique les Mo libérés.
- **Questions possibles :**
  - *Pourquoi ces fichiers restent-ils ?* Quand un script est tué ou que le PC s'éteint, Spark n'a pas le temps de supprimer ses fichiers de shuffle.
  - *N'est-ce pas dangereux ?* Le dossier ne contient que des fichiers temporaires de Spark, et une seule session du projet tourne à la fois.

<a id="c10"></a>

#### 2.10. Fonction `get_spark`
- **Ce qu'elle fait :** renvoie l'unique session Spark du projet, créée la première fois avec tous nos réglages.
- **Ce qui le fait :** la fonction `get_spark`, avec `SparkSession.builder…getOrCreate()`, `atexit.register(stop_spark)` et le démarrage de la `Surveillance`, dans `src/config.py` (lignes 288-312).
- **Questions possibles :**
  - *Pourquoi une seule session ?* Une session porte toute la mémoire de Spark en mode local. En créer plusieurs gaspillerait la RAM et mélangerait les réglages.
  - *Dans quel ordre se passe le démarrage ?* Vérifier les ressources, préparer l'environnement, vider `spark_tmp`, prévoir l'arrêt à la sortie, créer la session, réduire les messages, démarrer la surveillance.

<a id="c11"></a>

#### 2.11. Fonction `stop_spark`
- **Ce qu'elle fait :** arrête la surveillance, écrit les minimums de RAM et de disque dans le journal, arrête Spark et vide les fichiers temporaires.
- **Ce qui le fait :** la fonction `stop_spark`, dans `src/config.py` (lignes 315-330).
- **Questions possibles :**
  - *Pourquoi l'appeler à la main, alors qu'elle est aussi prévue à la sortie ?* Laisser l'arrêt à la sortie du programme donnait une erreur de connexion entre Python et la JVM. Un appel explicite à la fin l'évite.

<a id="c12"></a>

#### 2.12. Notebook, cellules 0 et 1 : présentation et démarrage
- **Ce qu'elle fait :** la cellule 0 présente le notebook. La cellule 1 importe le projet et démarre la session Spark avec nos réglages.
- **Ce qui le fait :** `config.get_spark()` dans `notebooks/demonstration.ipynb` ; le journal affiche Spark 4.2.0, `local[*]`, 2 Go.
- **Questions possibles :**
  - *Le notebook refait-il tous les calculs ?* Non : il relit les résultats écrits par les scripts et ne refait que des opérations courtes (requête SQL, segmentation de 4 patients).
  - *Pourquoi passer par `config.get_spark()` et pas une session à part ?* Pour avoir exactement les mêmes réglages et la même surveillance que les scripts.

<a id="g2"></a>

### Étape 2 : choisir les patients (`src/donnees.py`)

<a id="c13"></a>

#### 2.13. Classe `Patient`
- **Ce qu'elle fait :** décrit un sujet ATLAS : identifiant, centre, chemins de l'IRM et du masque, délai depuis l'AVC, dimensions.
- **Ce qui le fait :** la classe `@dataclass Patient`, dans `src/donnees.py` (lignes 24-32).
- **Questions possibles :**
  - *Pourquoi des chemins relatifs ?* Le manifeste reste valable si le dossier ATLAS change de place : il suffit de changer `ATLAS_DIR`.

<a id="c14"></a>

#### 2.14. Fonctions `lire_metadonnees` et `_vers_float`
- **Ce qu'elle fait :** lit le petit fichier CSV de métadonnées de chaque sujet et convertit les nombres, en acceptant les cases vides.
- **Ce qui le fait :** `lire_metadonnees` (avec `csv.DictReader`) et `_vers_float`, dans `src/donnees.py` (lignes 35-48).
- **Questions possibles :**
  - *Que se passe-t-il si une valeur manque ?* `_vers_float` renvoie une valeur vide au lieu de faire planter le script ; un fichier absent donne un dictionnaire vide.

<a id="c15"></a>

#### 2.15. Fonction `decouvrir_patients`
- **Ce qu'elle fait :** parcourt le dossier ATLAS, trouve chaque IRM T1 et son masque de lésion, et ignore les sujets sans masque.
- **Ce qui le fait :** la fonction `decouvrir_patients`, avec `glob` sur le motif `MOTIF_T1` (structure `<centre>/sub-*/ses-*/anat/`), dans `src/donnees.py` (lignes 51-69).
- **Questions possibles :**
  - *Pourquoi ignorer un sujet sans masque ?* Sans masque, pas de label : on ne peut ni entraîner ni évaluer. Sur nos données, les 1 453 sujets ont un masque.
  - *Combien de sujets et de centres ?* 1 453 sujets complets dans 55 centres.
  - *Pourquoi pas Spark ici ?* Il n'y a que des noms de fichiers et de petits CSV : Python suffit.

<a id="c16"></a>

#### 2.16. Fonction `selectionner`
- **Ce qu'elle fait :** tire 40 patients au hasard, toujours les mêmes pour une graine donnée.
- **Ce qui le fait :** la fonction `selectionner`, avec `sorted` puis `random.Random(seed).sample`, dans `src/donnees.py` (lignes 72-78).
- **Questions possibles :**
  - *Pourquoi trier avant de tirer ?* L'ordre renvoyé par `glob` dépend du système de fichiers. Après le tri, seule la graine décide (testé avec une liste inversée).
  - *Pourquoi 40 patients ?* C'est ce que notre machine traite en un temps raisonnable : 123,4 millions de voxels de cerveau, déjà 7,9 millions de blocs.

<a id="c17"></a>

#### 2.17. Fonction `verifier_entetes`
- **Ce qu'elle fait :** vérifie que l'IRM et son masque ont les mêmes dimensions, en lisant seulement l'en-tête des fichiers.
- **Ce qui le fait :** la fonction `verifier_entetes`, avec `nib.load` de nibabel (le volume n'est pas chargé), dans `src/donnees.py` (lignes 81-92).
- **Questions possibles :**
  - *Pourquoi seulement l'en-tête ?* C'est rapide et léger : nibabel ne lit le volume que si on accède aux données.
  - *Combien de patients exclus ?* Aucun sur nos 40. La règle est testée sur des données fabriquées.

<a id="c18"></a>

#### 2.18. Fonctions `ecrire_manifeste`, `lire_manifeste`, `preparer_sous_ensemble` et `main`
- **Ce qu'elle fait :** enchaîne découverte, tirage et vérification, puis écrit le manifeste : un CSV de 40 lignes qui sert à toutes les étapes suivantes.
- **Ce qui le fait :** `preparer_sous_ensemble`, `ecrire_manifeste` et `lire_manifeste` (module `csv`), et `main` avec les options `--n-patients` et `--seed`, dans `src/donnees.py` (lignes 95-130).
- **Questions possibles :**
  - *Pourquoi un manifeste et pas une copie des IRM ?* Les IRM font plusieurs Go : on les lit sur place. Le manifeste dit seulement lesquelles prendre.
  - *Résultat ?* 40 patients de 22 centres différents.

<a id="g3"></a>

### Étape 3 : des IRM à la table de blocs (`src/ingestion.py`)

<a id="c19"></a>

#### 2.19. Schémas `SCHEMA_VOXELS` et `SCHEMA_CONTROLE`
- **Ce qu'elle fait :** décrit à l'avance les colonnes et les types des tables produites par les workers Python.
- **Ce qui le fait :** les constantes `SCHEMA_VOXELS` (patient, x, y, z, intensité, fraction de cerveau, fraction de lésion, label) et `SCHEMA_CONTROLE`, dans `src/ingestion.py` (lignes 31-34).
- **Questions possibles :**
  - *Pourquoi donner le schéma ?* `mapInPandas` l'exige : Spark doit connaître les colonnes avant d'avoir vu les données.

<a id="c20"></a>

#### 2.20. Fonction `taille_bloc`
- **Ce qu'elle fait :** calcule combien de voxels mettre dans un bloc, sur chaque axe, pour obtenir environ 2 mm.
- **Ce qui le fait :** la fonction `taille_bloc` (arrondi de 2 mm divisé par la taille du voxel, au moins 1), dans `src/ingestion.py` (lignes 37-39).
- **Questions possibles :**
  - *Pourquoi des tailles différentes ?* Les centres n'ont pas la même résolution : 1 mm donne 2×2×2 voxels, SOOP (0,5 mm) donne 4×4×4, R032 donne 2×1×2.
  - *Pourquoi des blocs et pas les voxels ?* 123 millions de voxels pour 40 patients, avec des tailles différentes. Les blocs donnent une grille commune et 7,9 millions de lignes.

<a id="c21"></a>

#### 2.21. Fonction `_blocs`
- **Ce qu'elle fait :** fait la moyenne d'une tranche d'image par blocs, d'un seul coup, sans boucle sur les voxels.
- **Ce qui le fait :** la fonction `_blocs`, avec `np.pad` (complète par des zéros) puis `reshape` et `mean` de numpy, dans `src/ingestion.py` (lignes 42-48).
- **Questions possibles :**
  - *Pourquoi compléter avec des zéros ?* Pour que chaque dimension soit un multiple de la taille du bloc. Les zéros comptent comme « hors cerveau », donc ces blocs de bord sont retirés ensuite.
  - *Pourquoi numpy et pas une boucle ?* Le calcul vectorisé est des centaines de fois plus rapide qu'une boucle Python.

<a id="c22"></a>

#### 2.22. Fonction `agreger_volume`
- **Ce qu'elle fait :** lit un volume tranche par tranche, calcule pour chaque bloc l'intensité moyenne, la part de cerveau et la part de lésion, garde les blocs utiles et met le label.
- **Ce qui le fait :** la fonction `agreger_volume` (numpy), règle de garde sur `SEUIL_CERVEAU` et label sur `SEUIL_LESION`, dans `src/ingestion.py` (lignes 51-83).
- **Questions possibles :**
  - *Pourquoi tranche par tranche ?* Un volume SOOP fait environ 780 Mo en mémoire, avec 3 Go libres sur la machine. On ne charge que quelques coupes à la fois.
  - *Quels blocs garde-t-on ?* Ceux qui sont au moins à moitié dans le cerveau, plus ceux qui contiennent de la lésion, pour ne perdre aucun voxel de lésion.
  - *Pourquoi le seuil de lésion à 0,5 ?* C'est un vote majoritaire : un bloc est « lésion » si la moitié de ses voxels le sont. Une petite tolérance absorbe les erreurs d'arrondi.

<a id="c23"></a>

#### 2.23. Fonction `lire_patient`
- **Ce qu'elle fait :** ouvre l'IRM et le masque d'un patient avec nibabel et donne ses blocs agrégés.
- **Ce qui le fait :** la fonction `lire_patient`, avec `nib.load(…, keep_file_open=True)` et la lecture partielle `dataobj`, dans `src/ingestion.py` (lignes 86-96).
- **Questions possibles :**
  - *Pourquoi garder le fichier ouvert ?* Le fichier est compressé (gzip) : sans ça, chaque tranche relirait le fichier depuis le début.

<a id="c24"></a>

#### 2.24. Fonction `_udf_voxels`
- **Ce qu'elle fait :** c'est la fonction exécutée par les workers : pour chaque patient reçu, elle lit son IRM et renvoie ses blocs.
- **Ce qui le fait :** la fonction `_udf_voxels`, appelée par `mapInPandas` (itérateur de DataFrames pandas, `yield` d'un DataFrame par patient), dans `src/ingestion.py` (lignes 99-106).
- **Questions possibles :**
  - *Pourquoi un itérateur ?* Le worker traite un patient à la fois et libère sa mémoire avant le suivant.
  - *Pourquoi `mapInPandas` et pas une UDF ?* On transforme une ligne (un patient) en des milliers de lignes (ses blocs). Une UDF renvoie une seule valeur par ligne.

<a id="c25"></a>

#### 2.25. Fonction `_udf_controle`
- **Ce qu'elle fait :** compte, dans le volume d'origine, les voxels de lésion et de cerveau de chaque patient, et lit son orientation.
- **Ce qui le fait :** la fonction `_udf_controle` (via `mapInPandas`, lecture par 32 coupes, `aff2axcodes` de nibabel), dans `src/ingestion.py` (lignes 109-124).
- **Questions possibles :**
  - *À quoi servent ces comptes ?* Ils sont la référence du contrôle « aucune lésion perdue ».
  - *Qu'est-ce que l'orientation ?* L'ordre et le sens des axes dans le fichier, par exemple « LAS ». Elle varie selon le centre.

<a id="c26"></a>

#### 2.26. Fonction `manifeste_spark`
- **Ce qu'elle fait :** transforme la liste des patients en DataFrame Spark, réparti en exactement 2 partitions, avec les patients distribués en alternance.
- **Ce qui le fait :** la fonction `manifeste_spark`, avec `sparkContext.parallelize(…, numSlices=n).flatMap(…)` puis `createDataFrame`, dans `src/ingestion.py` (lignes 127-139).
- **Questions possibles :**
  - *Pourquoi contrôler le nombre de partitions ?* Une partition = une tâche = un worker qui lit des NIfTI. 2 partitions = au plus 2 lectures en même temps.
  - *Pourquoi en alternance ?* Les gros volumes d'un même centre se suivent dans le manifeste. En alternance, ils sont répartis entre les partitions (testé : 10 patients, 4 partitions → p0, p4, p8 ensemble…).
  - *Pourquoi pas `repartition(n)` ?* Ça ajoute un shuffle, et le hachage ne garantit pas l'équilibre.

<a id="c27"></a>

#### 2.27. Fonction `ingerer`
- **Ce qu'elle fait :** lance la lecture parallèle des NIfTI et écrit la table de blocs en Parquet, un dossier par patient.
- **Ce qui le fait :** la fonction `ingerer`, avec `mapInPandas(_udf_voxels, SCHEMA_VOXELS)` et `write.mode("overwrite").partitionBy("patient_id").parquet`, dans `src/ingestion.py` (lignes 142-149).
- **Questions possibles :**
  - *Pourquoi partitionner par patient ?* Presque toutes les étapes suivantes travaillent par patient. Un filtre sur un patient ne lit qu'un dossier : 3 tâches au lieu de 17 (mesuré).
  - *Pourquoi Parquet et pas CSV ?* Format en colonnes, compressé, typé, qui garde le schéma. Résultat : 24 Mo pour 7,9 millions de blocs.
  - *Pourquoi pas `binaryFiles` ?* Il charge chaque fichier entier en mémoire : impossible avec un volume SOOP de 780 Mo décompressé.

<a id="c28"></a>

#### 2.28. Fonction `controler_lesions`
- **Ce qu'elle fait :** vérifie, pour chaque patient, que la lésion reconstituée à partir des blocs est exactement celle d'origine.
- **Ce qui le fait :** la fonction `controler_lesions` : vues temporaires (`createOrReplaceTempView`) et une requête Spark SQL avec une CTE, un `LEFT JOIN` et des `COALESCE`, dans `src/ingestion.py` (lignes 152-189).
- **Questions possibles :**
  - *Comment prouvez-vous qu'on ne perd rien ?* Somme des fractions de lésion × nombre de voxels par bloc = voxels de lésion d'origine. Écart nul pour les 40 patients.
  - *Et une lésion qui deviendrait trop petite ?* Le statut « DISPARUE au seuil » le signale. Aucun cas : la plus petite lésion (28 voxels) garde 3 blocs.
  - *Pourquoi un `LEFT JOIN` ?* Pour qu'un patient absent de la table de blocs apparaisse quand même dans le contrôle, avec 0.

<a id="c29"></a>

#### 2.29. Fonction `orientation`
- **Ce qu'elle fait :** à partir du code d'orientation (« LAS », « RAS »…), donne l'axe et le sens de chaque direction : gauche-droite, avant-arrière, bas-haut.
- **Ce qui le fait :** la fonction `orientation`, dans `src/ingestion.py` (lignes 192-204).
- **Questions possibles :**
  - *À quoi ça sert ?* Yosra en a besoin pour trouver le bloc symétrique (gauche-droite) et les positions dans le cerveau, quel que soit le centre.

<a id="c30"></a>

#### 2.30. Fonction `ecrire_table_patients`
- **Ce qu'elle fait :** écrit une petite table de 40 lignes : centre, délai depuis l'AVC, orientation, taille des blocs, volume de lésion.
- **Ce qui le fait :** la fonction `ecrire_table_patients` (pandas puis `createDataFrame` et `coalesce(1)`), dans `src/ingestion.py` (lignes 207-217).
- **Questions possibles :**
  - *Pourquoi `coalesce(1)` ?* Pour un seul petit fichier, sans shuffle : `coalesce` fusionne des partitions sans redistribuer les lignes.

<a id="c31"></a>

#### 2.31. Fonction `main` de l'ingestion
- **Ce qu'elle fait :** lit le manifeste, lance l'ingestion, compte les blocs et les patients, fait le contrôle des lésions, écrit la table patients et s'arrête en erreur en cas de perte.
- **Ce qui le fait :** la fonction `main`, avec les actions `count()` et `distinct().count()`, dans `src/ingestion.py` (lignes 220-259).
- **Questions possibles :**
  - *Combien de temps ?* 45,3 s pour les 40 patients, 7 931 189 blocs.
  - *Pourquoi compter les patients ?* Pour vérifier que les 40 sont bien dans la table.

<a id="c32"></a>

#### 2.32. Notebook, cellules 2 et 3 : la table de voxels
- **Ce qu'elle fait :** relit la table de blocs, affiche son schéma et compte patients, blocs et part de lésion avec une requête SQL.
- **Ce qui le fait :** `spark.read.parquet`, `printSchema`, `createOrReplaceTempView` et `spark.sql` (COUNT DISTINCT, COUNT, AVG), dans `notebooks/demonstration.ipynb`.
- **Questions possibles :**
  - *Que montre le résultat ?* 40 patients, 7 931 189 blocs, 2,01 % de lésion.
  - *Pourquoi `patient_id` est-il à la fin du schéma ?* C'est la colonne de partition : elle vient des noms de dossiers, pas des fichiers, et Spark l'ajoute en dernier.

<a id="c33"></a>

#### 2.33. Notebook, cellules 4 et 5 : le contrôle de l'ingestion
- **Ce qu'elle fait :** relit le contrôle des lésions et compte les statuts.
- **Ce qui le fait :** `pd.read_csv` sur `reports/controle_lesions_ingestion.csv` et `value_counts`, dans `notebooks/demonstration.ipynb`.
- **Questions possibles :**
  - *Résultat ?* 40 patients au statut « ok » : aucune perte, aucune lésion disparue.

<a id="g4"></a>

### Étape 4 : comprendre les données (`src/exploration.py`)

<a id="c34"></a>

#### 2.34. Constantes et fonction `style_axes`
- **Ce qu'elle fait :** fixe les réglages des figures (centres affichés, largeur des classes d'histogramme) et un style commun pour tous les graphiques.
- **Ce qui le fait :** `CENTRES_HISTO`, `LARGEUR_BIN_LOG`, `LARGEUR_BIN_Z`, `Z_MAX`, les couleurs, et la fonction `style_axes` (matplotlib), dans `src/exploration.py` (lignes 32-46).
- **Questions possibles :**
  - *Pourquoi `matplotlib.use("Agg")` ?* Pas de fenêtre à l'écran : on écrit seulement des fichiers PNG, ce qui marche aussi sans affichage.

<a id="c35"></a>

#### 2.35. Fonction `enregistrer_vues`
- **Ce qu'elle fait :** déclare les tables `voxels` et `patients` pour Spark SQL, et une vue `cerveau` avec les seuls blocs de cerveau et leur centre.
- **Ce qui le fait :** la fonction `enregistrer_vues`, avec `createOrReplaceTempView` et `CREATE OR REPLACE TEMP VIEW … JOIN … WHERE`, dans `src/exploration.py` (lignes 49-57).
- **Questions possibles :**
  - *Une vue calcule-t-elle quelque chose ?* Non : c'est un nom donné à une requête. Elle est calculée seulement quand une action l'utilise.
  - *Pourquoi une vue « cerveau » ?* Les statistiques d'intensité ne doivent pas être faussées par les blocs de bord. Elle garde 7 929 600 blocs.

<a id="c36"></a>

#### 2.36. Fonction `desequilibre`
- **Ce qu'elle fait :** compte les blocs sains et les blocs de lésion, au total et par patient.
- **Ce qui le fait :** la fonction `desequilibre` : deux requêtes Spark SQL avec `GROUP BY`, `SUM` et `AVG(label)`, puis `toPandas`, dans `src/exploration.py` (lignes 61-73).
- **Questions possibles :**
  - *Quel déséquilibre ?* 2,01 % de lésion, soit 49 blocs sains pour 1. De 0,001 % à 23,35 % selon le patient.
  - *Quelle conséquence ?* Sous-échantillonnage du train et AUC PR plutôt qu'exactitude, chez Yosra.
  - *Le `toPandas` est-il dangereux ?* Non : il ne ramène que 2 lignes et 40 lignes, jamais la grande table.

<a id="c37"></a>

#### 2.37. Fonction `classes_taille`
- **Ce qu'elle fait :** range les patients en 4 classes selon le volume de leur lésion.
- **Ce qui le fait :** la fonction `classes_taille`, avec `CASE WHEN` et `GROUP BY` en Spark SQL, dans `src/exploration.py` (lignes 76-87).
- **Questions possibles :**
  - *Quelles classes ?* Moins de 1 mL : 9 patients ; 1 à 10 mL : 12 ; 10 à 50 mL : 14 ; 50 mL et plus : 5.
  - *À quoi servent-elles ?* Yosra les utilise pour stratifier le découpage train / test.

<a id="c38"></a>

#### 2.38. Fonction `intensite_par_patient`
- **Ce qu'elle fait :** calcule, pour chaque patient, les quantiles de l'intensité brute du cerveau (5 %, 25 %, médiane, 75 %, 95 %).
- **Ce qui le fait :** la fonction `intensite_par_patient`, avec `percentile_approx(…, 2000)`, `AVG` et `STDDEV` en Spark SQL, dans `src/exploration.py` (lignes 90-99).
- **Questions possibles :**
  - *Pourquoi des quantiles approchés ?* Un quantile exact demande de trier toutes les valeurs. L'approximation se calcule en une passe, avec une précision réglable.
  - *Qu'a-t-on trouvé ?* L'intensité médiane va de 43,8 à 2 540 selon le patient : un facteur 58.

<a id="c39"></a>

#### 2.39. Fonctions `cerveau_zscore` et `zscore_par_patient`
- **Ce qu'elle fait :** calcule un aperçu du z-score par patient, puis ses quantiles, pour vérifier que la normalisation rend les patients comparables.
- **Ce qui le fait :** `groupBy("patient_id").agg(avg, stddev)`, jointure `F.broadcast(stats)` et `percentile_approx`, dans `src/exploration.py` (lignes 102-114).
- **Questions possibles :**
  - *Pourquoi un broadcast ?* La table des statistiques n'a que 40 lignes : elle est copiée dans chaque tâche, et la grande table n'est pas déplacée.
  - *Pourquoi un « aperçu » ?* La vraie normalisation est faite par Yosra dans `features.py`. Ici, on vérifie seulement qu'elle sera utile.

<a id="c40"></a>

#### 2.40. Fonctions `resume_centres` et `centres_principaux`
- **Ce qu'elle fait :** résume l'intensité par centre, et choisit les 3 centres qui ont le plus de patients pour les histogrammes.
- **Ce qui le fait :** `resume_centres` (`percentile_approx`, `COUNT DISTINCT`) et `centres_principaux` (`GROUP BY … ORDER BY COUNT(*) DESC LIMIT 3`, `collect`), dans `src/exploration.py` (lignes 117-134).
- **Questions possibles :**
  - *Quels centres ?* R009, SOOP et R003.
  - *Pourquoi seulement 3 ?* Au-delà, les courbes superposées deviennent illisibles.

<a id="c41"></a>

#### 2.41. Fonction `histogramme`
- **Ce qu'elle fait :** calcule un histogramme dans Spark : chaque valeur est rangée dans une classe, et on compte les blocs par classe.
- **Ce qui le fait :** la fonction `histogramme`, avec `F.floor`, `groupBy(groupe, "bin").count()` puis `toPandas` ; la densité est calculée ensuite en pandas, dans `src/exploration.py` (lignes 137-143).
- **Questions possibles :**
  - *Pourquoi ne pas tracer directement les 7,9 millions de valeurs ?* Il faudrait les ramener sur le driver. Ici, seuls les comptes reviennent : quelques centaines de lignes.

<a id="c42"></a>

#### 2.42. Fonction `rapport_inter_intra`
- **Ce qu'elle fait :** mesure si les patients diffèrent plus entre eux qu'à l'intérieur d'eux-mêmes.
- **Ce qui le fait :** la fonction `rapport_inter_intra` (écart-type des médianes divisé par la largeur moyenne entre 25 % et 75 %), en pandas, dans `src/exploration.py` (lignes 146-151).
- **Questions possibles :**
  - *Quel résultat ?* 1,75 sur l'intensité brute, 0,06 après z-score : les écarts entre patients deviennent négligeables.
  - *Pourquoi un rapport sans unité ?* Pour comparer l'intensité brute et le z-score, qui n'ont pas la même échelle.

<a id="c43"></a>

#### 2.43. Fonctions de figures (`fig_desequilibre` à `fig_lesion_vs_sain`)
- **Ce qu'elle fait :** dessine les 5 figures de l'exploration : déséquilibre, taille des lésions, intensité par patient, histogrammes par centre, lésion contre sain.
- **Ce qui le fait :** `fig_desequilibre`, `fig_taille_lesions`, `_panneau_quantiles`, `fig_intensite_patients`, `fig_histo_centres`, `fig_lesion_vs_sain` (matplotlib, sur de petits tableaux pandas), dans `src/exploration.py` (lignes 155-270).
- **Questions possibles :**
  - *Que montre la figure lésion contre sain ?* Après z-score, la lésion est plus sombre : z moyen −0,51 contre +0,01 pour le sain, ce qu'on attend en T1.
  - *Pourquoi une échelle logarithmique pour l'intensité brute ?* Les médianes vont de 43,8 à 2 540 : en échelle normale, les petits patients seraient écrasés.

<a id="c44"></a>

#### 2.44. Fonction `main` de l'exploration
- **Ce qu'elle fait :** enchaîne toutes les requêtes, écrit les chiffres dans le journal, les 5 figures et les tableaux de résultats.
- **Ce qui le fait :** la fonction `main`, avec `exploration_patients.csv`, `exploration_centres.csv` et `exploration_resume.json`, dans `src/exploration.py` (lignes 274-343).
- **Questions possibles :**
  - *Combien de temps ?* Environ 39 s.
  - *À quoi sert l'exploration dans le projet ?* Elle justifie deux choix de la suite : le z-score par patient (facteur 58) et la gestion du déséquilibre (2 % de lésion).

<a id="c45"></a>

#### 2.45. Notebook, cellules 6 et 7 : les différences entre centres
- **Ce qu'elle fait :** affiche les figures 03 (intensité par patient) et 04 (histogrammes par centre), avant et après z-score.
- **Ce qui le fait :** `display(Image(…))` d'IPython, dans `notebooks/demonstration.ipynb`.
- **Questions possibles :**
  - *Que doit-on y voir ?* Avant le z-score, les patients et les centres sont décalés ; après, les courbes se superposent.

<a id="g5"></a>

### Outils et enchaînement

<a id="c46"></a>

#### 2.46. Fonction `vers_markdown`
- **Ce qu'elle fait :** transforme un petit tableau pandas en tableau markdown pour les rapports.
- **Ce qui le fait :** la fonction `vers_markdown`, dans `src/outils.py` (lignes 8-23).
- **Questions possibles :**
  - *Pourquoi ne pas utiliser `to_markdown` de pandas ?* Il demande une bibliothèque de plus (`tabulate`). Notre fonction suffit : booléens en oui/non, nombres arrondis, `|` protégé.

<a id="c47"></a>

#### 2.47. `run_all.py` : liste `ETAPES` et fonction `executer`
- **Ce qu'elle fait :** liste les 8 étapes du projet dans l'ordre, et lance chacune dans son propre processus Python.
- **Ce qui le fait :** la liste `ETAPES` et la fonction `executer`, avec `subprocess.call([python, "-m", module])`, dans `run_all.py` (lignes 26-41).
- **Questions possibles :**
  - *Pourquoi un processus par étape ?* Une session Spark à la fois, et la mémoire de la JVM est rendue au système entre deux étapes.
  - *Quel ordre ?* donnees, ingestion, exploration, features, modelisation, avance, streaming, optimisation, puis les tests.

<a id="c48"></a>

#### 2.48. `run_all.py` : fonctions `attendre_ram` et `executer_avec_relances`
- **Ce qu'elle fait :** si la surveillance arrête une étape (code 2), attend 60 s puis que la RAM remonte à 2,5 Go, et relance l'étape.
- **Ce qui le fait :** `attendre_ram` (avec `psutil`) et `executer_avec_relances`, dans `run_all.py` (lignes 44-64).
- **Questions possibles :**
  - *Une étape relancée recommence-t-elle de zéro ?* Non pour les étapes longues : la modélisation et l'optimisation reprennent à leur point de reprise.
  - *Ça a servi ?* Oui : pendant la nuit, la modélisation a été arrêtée et relancée plus de 30 fois à cause d'autres programmes.

<a id="c49"></a>

#### 2.49. `run_all.py` : fonction `main`
- **Ce qu'elle fait :** lit les options, lance les étapes choisies, s'arrête à la première en échec, lance les tests et affiche un résumé des durées.
- **Ce qui le fait :** la fonction `main`, avec `argparse` (`--depuis`, `--seulement`, `--rapide`, `--sans-tests`, `--relances`), dans `run_all.py` (lignes 67-114).
- **Questions possibles :**
  - *À quoi sert `--depuis` ?* À reprendre après une panne sans refaire les étapes finies. On l'a utilisé après l'arrêt brutal du PC.
  - *Et `--rapide` ?* 3 patients et une grille de modèles réduite : on vérifie toute la chaîne en quelques minutes.

<a id="g6"></a>

### Tests de ma partie

<a id="c50"></a>

#### 2.50. `tests/conftest.py`
- **Ce qu'elle fait :** prépare une seule session Spark pour tous les tests, marque les tests qui l'utilisent, et sort avec le code 2 si la surveillance a arrêté Spark.
- **Ce qui le fait :** la fixture `spark` (portée session, 2 partitions de shuffle), `pytest_collection_modifyitems` et `pytest_sessionfinish`, dans `tests/conftest.py`.
- **Questions possibles :**
  - *Pourquoi une seule session ?* Démarrer Spark prend plusieurs secondes : une session pour tous les tests est bien plus rapide.
  - *Comment lancer seulement les tests rapides ?* `pytest -m "not spark"`.

<a id="c51"></a>

#### 2.51. `tests/test_config.py`
- **Ce qu'elle fait :** teste les garde-fous sans Spark : arrêt sous les seuils, surveillance avec des mesures simulées, arrêt d'urgence, code 2, et vraies erreurs non masquées.
- **Ce qui le fait :** les tests `test_verification_arrete_le_script_sous_les_seuils`, `test_surveillance_…`, `test_arret_urgence_annule_puis_arrete` (avec une fausse session `_SessionFactice`), `test_lancer_…`, dans `tests/test_config.py`.
- **Questions possibles :**
  - *Pourquoi une fausse session ?* Pour vérifier l'ordre des appels (annuler les jobs, puis arrêter) sans démarrer Spark.

<a id="c52"></a>

#### 2.52. `tests/test_donnees.py`
- **Ce qu'elle fait :** crée une petite arborescence ATLAS factice et vérifie la découverte, le tirage et l'exclusion.
- **Ce qui le fait :** la fixture `atlas` et les tests `test_decouverte_ignore_sujets_sans_masque`, `test_selection_reproductible_et_independante_de_l_ordre`, `test_verification_exclut_dimensions_incoherentes`, `test_manifeste_aller_retour`, dans `tests/test_donnees.py`.
- **Questions possibles :**
  - *Pourquoi des données factices ?* Les vraies données n'ont aucun sujet sans masque : sans données fabriquées, ces règles ne seraient jamais vérifiées.

<a id="c53"></a>

#### 2.53. `tests/test_ingestion.py`
- **Ce qu'elle fait :** vérifie la taille des blocs, une moyenne et un label calculés à la main, la conservation de la lésion, le seuil, la répartition en alternance et l'ingestion Spark de bout en bout.
- **Ce qui le fait :** `test_taille_bloc`, `test_moyenne_et_label_par_bloc`, `test_conservation_de_la_lesion_et_bloc_lesion_hors_cerveau_garde`, `test_seuil_lesion`, `test_manifeste_reparti_en_alternance`, `test_ingestion_spark_bout_en_bout`, dans `tests/test_ingestion.py`.
- **Questions possibles :**
  - *Que teste le test de bout en bout ?* Une vraie ingestion Spark sur de petits volumes, avec un cas « DISPARUE au seuil » construit exprès pour voir que le contrôle le détecte.

<a id="c54"></a>

#### 2.54. `tests/test_exploration.py`
- **Ce qu'elle fait :** vérifie que l'histogramme Spark donne une densité correcte et que le z-score rend comparables deux patients d'échelles très différentes.
- **Ce qui le fait :** `test_histogramme_densite_normalisee` (aire égale à 1), `test_zscore_par_patient` (deux patients à ×100 d'écart), `test_rapport_inter_intra`, dans `tests/test_exploration.py`.
- **Questions possibles :**
  - *Pourquoi tester l'aire de l'histogramme ?* Une densité doit avoir une aire de 1 : c'est la preuve que la normalisation faite sur le driver est juste.

<div class="saut"></div>

<a id="nettoyage"></a>

## 3. Nettoyage des données de ma partie

Dans ma partie, le nettoyage se fait au moment où les IRM brutes deviennent une table Spark. On garde les bons sujets, on retire ce qui n'est pas du cerveau, et on vérifie qu'on ne perd aucune lésion. Les chiffres viennent des exécutions du 16 décembre, ou d'un comptage en lecture seule sur nos tables.

**1. Sujets sans masque ignorés** : `src/donnees.py`, lignes 54-58
- Ce qu'on fait : pour chaque IRM T1, on cherche le masque de lésion qui va avec. S'il n'existe pas, le sujet est ignoré, avec un avertissement dans le journal.
- Pourquoi : sans masque, pas de label, donc ni entraînement ni évaluation possibles.
- Chiffre : **1 453 sujets complets** trouvés dans 55 centres. Aucun sujet ignoré sur les vraies données ATLAS (la règle est testée sur des données fabriquées).

**2. Tirage reproductible** : `src/donnees.py`, lignes 76-78
- Ce qu'on fait : on trie les sujets par identifiant, puis on tire 40 patients avec la graine 42.
- Pourquoi : l'ordre de `glob` dépend du système de fichiers. Après le tri, seule la graine décide.
- Chiffre : **40 patients de 22 centres**. Le test avec une liste inversée donne le même tirage.

**3. IRM et masque de tailles différentes exclus** : `src/donnees.py`, lignes 86-88
- Ce qu'on fait : on lit seulement l'en-tête des deux fichiers. Si les dimensions diffèrent, le patient est exclu.
- Pourquoi : le masque doit se superposer voxel par voxel à l'IRM, sinon les labels sont faux.
- Chiffre : **0 patient exclu** sur les 40.

**4. Bords complétés par des zéros** : `src/ingestion.py`, lignes 46-47
- Ce qu'on fait : `np.pad` complète chaque tranche avec des zéros jusqu'à un multiple de la taille du bloc.
- Pourquoi : la moyenne par blocs se fait d'un coup avec `reshape`. Les zéros comptent comme « hors cerveau », donc ces blocs de bord seront retirés à l'étape suivante.

**5. Blocs hors cerveau retirés** : `src/ingestion.py`, lignes 66-68
- Ce qu'on fait : la règle de garde de `agreger_volume`. Un bloc est gardé s'il est au moins à moitié dans le cerveau (`SEUIL_CERVEAU`), ou s'il contient de la lésion.
- Pourquoi : l'IRM fournie a déjà le crâne retiré, donc un voxel à 0 est hors du cerveau. Le fond de l'image n'apporte rien au modèle, et ce filtre divise énormément la taille de la table.
- Chiffres : **123,4 millions de voxels de cerveau → 7 931 189 blocs**. Parmi eux, **1 589 blocs** hors cerveau sont gardés seulement à cause de leur lésion, dont **638** à label 1 (0,4 % des blocs de lésion).
- Limite connue : cette règle utilise le masque. L'effet sur le modèle est faible (importance de `frac_cerveau` : 0,004).

**6. Label au vote majoritaire** : `src/ingestion.py`, ligne 82
- Ce qu'on fait : le label de `agreger_volume`, avec `SEUIL_LESION`. Le bloc est « lésion » si au moins la moitié de ses voxels le sont. La petite tolérance absorbe les erreurs d'arrondi (4 voxels sur 8 doivent donner exactement 0,5).
- Chiffres : **159 565 blocs de lésion** (2,01 %). **28 690 blocs** touchés par la lésion, mais sous le seuil, restent à label 0.

**7. Contrôle « aucune lésion perdue »** : `src/ingestion.py`, lignes 152-189 (requête Spark SQL) et 250-258 (arrêt)
- Ce qu'on fait : pour chaque patient, la somme des fractions de lésion multipliée par le nombre de voxels par bloc doit redonner le nombre de voxels de lésion d'origine. Si un écart apparaît, le script s'arrête avec une erreur.
- Chiffres : **écart nul pour les 40 patients**, aucune lésion disparue. La plus petite (28 voxels, sub-r009s035) garde 3 blocs.

**8. Vue « cerveau » pour les statistiques** : `src/exploration.py`, lignes 52-57
- Ce qu'on fait : la vue SQL `cerveau` ne garde que les blocs au moins à moitié dans le cerveau et d'intensité positive.
- Pourquoi : les statistiques d'intensité ne doivent pas être faussées par les blocs de bord gardés pour leur lésion.
- Chiffre : **7 929 600 blocs** dans la vue, soit 1 589 blocs écartés des statistiques.

**9. Valeurs extrêmes retirées des histogrammes** : `src/exploration.py`, ligne 308
- Ce qu'on fait : pour la figure des z-scores, on écarte les blocs dont le z-score dépasse 5 en valeur absolue (`Z_MAX`).
- Pourquoi : quelques valeurs extrêmes écraseraient l'axe des histogrammes. Ce filtre ne sert qu'à la figure, la table n'est pas modifiée.
- Chiffre : **19 blocs** écartés sur 7 929 600.

**10. Constat qui impose un nettoyage chez Yosra** : `src/exploration.py`
- L'intensité médiane varie d'un **facteur 58** entre patients (43,8 à 2 540). D'où la normalisation par patient (z-score) dans `features.py`, qui ramène le rapport de dispersion de **1,75 à 0,06**.

<div class="saut"></div>

<a id="cours"></a>

## 4. Questions de cours : fondamentaux du Big Data et de Spark

Pour chaque question : une réponse courte, puis un exemple tiré de notre code.

<a id="q1"></a>

#### 4.1. Quels sont les 5 V du Big Data ?

**Réponse :** Volume (beaucoup de données), Vitesse (elles arrivent vite, parfois en continu), Variété (formats différents), Véracité (qualité et fiabilité incertaines), Valeur (ce qu'on en tire d'utile).

**Dans notre code :** Volume : 1 453 sujets ATLAS, 123,4 millions de voxels de cerveau rien que pour 40 patients, un volume SOOP fait environ 780 Mo en mémoire. Vitesse : une IRM toutes les 8 s dans le streaming. Variété : NIfTI binaires, CSV de métadonnées, messages JSON. Véracité : tailles de voxel différentes selon le centre, intensité ×58 entre patients, d'où le contrôle des lésions et le z-score. Valeur : la segmentation et les alertes pour les lésions ≥ 50 mL.

<a id="q2"></a>

#### 4.2. Qu'est-ce que Hadoop ?

**Réponse :** Un écosystème libre pour stocker et traiter de gros volumes sur un cluster de machines ordinaires. Il comprend HDFS (stockage distribué), MapReduce (calcul) et YARN (gestion des ressources du cluster).

**Dans notre code :** Nous n'avons pas de cluster Hadoop, mais Spark écrit ses fichiers avec les bibliothèques Hadoop. Sous Windows, elles ont besoin de `winutils.exe` : `config.py` vérifie sa présence (lignes 146-148) et s'arrête avec un message clair sinon.

<a id="q3"></a>

#### 4.3. Qu'est-ce que HDFS ?

**Réponse :** Le système de fichiers distribué de Hadoop. Un fichier est découpé en gros blocs (128 Mo par défaut), chaque bloc est copié sur 3 machines (DataNodes), et le NameNode sait où est chaque bloc. On envoie le calcul là où sont les données.

**Dans notre code :** Nos données sont sur le disque local (mode local). Sur un cluster, `data/voxels` irait sur HDFS en changeant les chemins de `config.py`. La lecture des NIfTI par nibabel demanderait en plus un dossier visible de tous les workers, car nibabel ne lit pas HDFS.

<a id="q4"></a>

#### 4.4. MapReduce ou Spark : quelle différence ?

**Réponse :** MapReduce enchaîne map → shuffle → reduce, et écrit le résultat sur disque après chaque job. Spark construit un graphe de plusieurs étapes, garde les données en mémoire entre elles (et déborde sur disque si besoin), optimise le plan, et offre SQL, ML et streaming dans un seul outil. Il est bien plus rapide pour les calculs itératifs.

**Dans notre code :** L'étape features enchaîne normalisation, 3 fenêtres, repères et jointure de symétrie dans un seul plan. En MapReduce, ce serait une suite de jobs avec écriture sur disque entre chacun. La validation croisée (12 entraînements pour RF) est itérative : le cas typique où Spark gagne.

<a id="q5"></a>

#### 4.5. Décrivez l'architecture de Spark : driver, exécuteurs, cluster manager.

**Réponse :** Le driver exécute notre programme : il crée la SparkSession, construit le plan, le découpe en tâches et les planifie. Les exécuteurs (des JVM sur les machines du cluster) exécutent les tâches et gardent le cache et les fichiers de shuffle. Le cluster manager (Standalone, YARN, Kubernetes) attribue les machines et la mémoire.

**Dans notre code :** En `local[*]`, driver et exécuteur sont dans une seule JVM, avec 8 threads (un par cœur), sans cluster manager externe. C'est pourquoi `spark.driver.memory = 2g` (`config.py`, lignes 100-103) porte toute la mémoire. Pour `mapInPandas`, des workers Python s'ajoutent à côté de la JVM.

<a id="q6"></a>

#### 4.6. Qu'est-ce que la SparkSession ?

**Réponse :** Le point d'entrée unique de Spark : elle porte la configuration, lit et écrit les données, crée les DataFrames, exécute le SQL, et donne accès au SparkContext.

**Dans notre code :** Une seule session pour tout le projet, créée par `config.get_spark()` (ligne 288, `getOrCreate` ligne 304) avec tous les réglages au même endroit : 16 partitions de shuffle, AQE, Arrow, fuseau UTC.

<a id="q7"></a>

#### 4.7. RDD ou DataFrame ?

**Réponse :** Un RDD est une collection distribuée d'objets, sans schéma, manipulée par des fonctions (`map`, `filter`). Spark ne voit pas à l'intérieur, donc il ne peut pas l'optimiser. Un DataFrame est une table avec des colonnes typées : Catalyst l'optimise et Tungsten l'exécute en binaire compact. En Python, il est bien plus rapide, car le calcul reste dans la JVM.

**Dans notre code :** Un seul RDD dans le projet : `manifeste_spark` (`ingestion.py`, ligne 138), `parallelize(range(n), numSlices=n)`, pour contrôler exactement le nombre de partitions (n = 2 NIfTI lus en même temps). Tout le reste est en DataFrame.

<a id="q8"></a>

#### 4.8. Transformation ou action ?

**Réponse :** Une transformation décrit un nouveau DataFrame (`filter`, `select`, `join`, `groupBy`) sans rien calculer. Une action demande un résultat (`count`, `collect`, `toPandas`, `write`) et déclenche le calcul.

**Dans notre code :** Dans `ingestion.py`, `mapInPandas` est une transformation : rien n'est lu. C'est `write.partitionBy("patient_id").parquet(...)` qui lance la lecture des 40 NIfTI (45 s).

<a id="q9"></a>

#### 4.9. Qu'est-ce que l'évaluation paresseuse ?

**Réponse :** Spark n'exécute rien tant qu'aucune action n'est demandée. Il accumule les transformations dans un plan, puis optimise le plan entier : il supprime les colonnes inutiles, pousse les filtres vers la lecture, choisit les jointures.

**Dans notre code :** `construire_features` ne calcule rien ; l'écriture Parquet (`features.py`, ligne 411) lance tout (92,8 s). Effet mesuré dans `optimisation.py` : quand une action ne lisait pas les fenêtres, Catalyst les supprimait, et le cache, qui force tout le calcul, devenait plus lent (8,46 s contre 6,17 s).

<a id="q10"></a>

#### 4.10. Qu'est-ce que le DAG ?

**Réponse :** Le graphe orienté sans cycle des opérations à faire (la lignée). Spark le découpe en stages aux frontières de shuffle. La lignée sert aussi à recalculer une partition perdue, au lieu de tout recopier.

**Dans notre code :** L'onglet SQL de l'interface Spark (http://PC-NA:4040) dessine le plan des features. Nos plans formatés sont enregistrés dans `reports/plans/` (par exemple `features_complet.txt`).

<a id="q11"></a>

#### 4.11. Job, stage, tâche : quelle différence ?

**Réponse :** Chaque action lance un job. Un job est coupé en stages aux frontières de shuffle. Un stage contient une tâche par partition : le même code appliqué à des morceaux différents, en parallèle sur les cœurs.

**Dans notre code :** Expérience AQE (`avance.py`, ligne 131) : avec 200 partitions de shuffle et AQE désactivé, l'agrégation lance 408 tâches (200 par stage de shuffle), contre 27 avec AQE. Sur cette machine, chaque job coûte environ 1 s fixe.

<a id="q12"></a>

#### 4.12. Qu'est-ce qu'une partition, et combien en faut-il ?

**Réponse :** Un morceau d'un DataFrame, traité par une tâche. Avec trop peu de partitions, des cœurs restent inoccupés et chaque tâche demande beaucoup de mémoire. Avec trop, le coût fixe de chaque tâche domine. `spark.sql.shuffle.partitions` (200 par défaut) fixe le nombre de partitions après un shuffle.

**Dans notre code :** Nous avons 16 partitions de shuffle et AQE (`config.py`, lignes 101 et 104). Mesure : 200 partitions sans AQE donnent 53,84 s, contre 4,67 s avec notre réglage. À l'ingestion, exactement 2 partitions (`PARALLELISME_NIFTI`, ligne 57), pour ne lire que 2 NIfTI à la fois.

<a id="q13"></a>

#### 4.13. Pourquoi Parquet plutôt que CSV ?

**Réponse :** Parquet stocke par colonnes, compressé, avec les types et des statistiques min/max. Spark ne lit que les colonnes utiles, saute des blocs grâce aux filtres poussés, et ignore les dossiers de partition inutiles. Un CSV est du texte ligne par ligne, sans types : il faut tout relire et tout reconvertir.

**Dans notre code :** Les 7,9 M blocs tiennent dans 24 Mo de Parquet, partitionnés par `patient_id`. Un filtre sur un patient lit 3 tâches au lieu de 17 (élagage mesuré). Le CSV ne sert qu'aux petits fichiers : manifeste de 40 lignes, rapports.

<a id="q14"></a>

#### 4.14. Qu'est-ce que Spark SQL ?

**Réponse :** Le module de Spark pour les données structurées. On écrit du SQL ou on utilise l'API DataFrame : les deux passent par le même optimiseur (Catalyst) et le même moteur. Les vues temporaires donnent un nom SQL à un DataFrame.

**Dans notre code :** `controler_lesions` (`ingestion.py`, lignes 152-189) : vues temporaires, requête SQL avec une CTE (`WITH`) et un `LEFT JOIN`. Dans `exploration.py` (lignes 49-57) : vues `voxels`, `patients` et `cerveau`, `percentile_approx` pour les quantiles.

<a id="q15"></a>

#### 4.15. Qu'est-ce que mapInPandas ?

**Réponse :** Une transformation qui envoie des lots de lignes à une fonction Python, sous forme de DataFrames pandas (via Arrow), et récupère les DataFrames qu'elle produit. Le nombre de lignes en sortie est libre (1 ligne → N lignes). Le schéma de sortie est déclaré à l'avance. C'est une transformation étroite, sans shuffle.

**Dans notre code :** `_udf_voxels` (`ingestion.py`, lignes 99-106) : une ligne du manifeste (un patient) devient des centaines de milliers de blocs. nibabel lit le NIfTI, ce que Spark ne sait pas faire. Le schéma est `SCHEMA_VOXELS`. Ingestion des 40 patients : 45 s.
