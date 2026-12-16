# Dossier de soutenance : Anas

Projet : segmentation des lésions d'AVC avec Spark (jeu ATLAS v3). Groupe : Fayfa, Yosra, Anas.  
Ma partie : streaming, monitoring, optimisation (et leurs tests). Ordre de passage : Fayfa, puis Yosra, puis Anas.

<a id="sommaire"></a>

## Table des matières

<div class="toc">

- [1. Résumé commun : architecture et chiffres clés](#resume)
- [2. Cellule par cellule, dans l'ordre du pipeline (32 cellules)](#cellules)
    - [Étape 8 : faire arriver des IRM (`src/simulateur.py`)](#g1)
        - [2.1. Constantes `T0` et `MAX_VOXELS`, fonction `volume_lesion_ml`](#c1)
        - [2.2. Fonction `choisir_irm`](#c2)
        - [2.3. Fonction `horodatages`](#c3)
        - [2.4. Fonction `deposer`](#c4)
        - [2.5. Fonctions `simuler` et `main` du simulateur](#c5)
    - [Étape 8 : la segmentation en continu (`src/streaming.py`)](#g2)
        - [2.6. Schémas et dossiers](#c6)
        - [2.7. Fonctions `fichier_lot` et `ecrire_lot` : l'écriture idempotente](#c7)
        - [2.8. Fonction `infos_entete`](#c8)
        - [2.9. Fonction `bilan_segmentation`](#c9)
        - [2.10. Classe `Segmenteur` : lot déjà écrit et lecture des messages](#c10)
        - [2.11. Classe `Segmenteur` : ingestion, features et prédiction](#c11)
        - [2.12. Classe `Segmenteur` : résultats et alertes](#c12)
        - [2.13. Fonction `ecrire_infos_patients`](#c13)
        - [2.14. Fonction `ecrire_agregats`](#c14)
        - [2.15. Fonction `requete_agregats`](#c15)
        - [2.16. Fonctions `reinitialiser` et `etat_final`](#c16)
        - [2.17. Fonction `main` du streaming : démarrage des requêtes](#c17)
        - [2.18. Fonction `main` du streaming : attente et arrêt](#c18)
    - [Étape 9 : le monitoring (`src/monitoring.py`)](#g3)
        - [2.19. Classe `JournalProgression`](#c19)
        - [2.20. Fonctions `deja_alerte` et `alerter`](#c20)
        - [2.21. Fonction `lire_progression`](#c21)
        - [2.22. Fonctions `fig_progression` et `rapport_monitoring`](#c22)
        - [2.23. Notebook, cellules 17 et 18 : streaming et monitoring](#c23)
    - [Étape 10 : l'optimisation (`src/optimisation.py`)](#g4)
        - [2.24. Fonctions `actions_repetees` et `taille_cache`](#c24)
        - [2.25. Fonction `exp_cache`](#c25)
        - [2.26. Fonction `exp_partitions`](#c26)
        - [2.27. Fonctions `compter_fichiers` et `exp_ecriture`](#c27)
        - [2.28. Fonctions `fig_benchmark`, `ecrire_markdown` et `main` de l'optimisation](#c28)
        - [2.29. Notebook, cellules 19 et 20 : l'optimisation](#c29)
        - [2.30. Notebook, cellule 21 : arrêt](#c30)
    - [Tests de ma partie](#g5)
        - [2.31. `tests/test_streaming.py` : simulateur, monitoring et mesures](#c31)
        - [2.32. `tests/test_streaming.py` : écriture idempotente](#c32)
- [3. Nettoyage des données de ma partie](#nettoyage)
- [4. Questions de cours : optimiseur, streaming, monitoring et optimisation (15 questions)](#cours)
    - [4.1. Qu'est-ce que Catalyst ?](#q1)
    - [4.2. Qu'est-ce que Tungsten ?](#q2)
    - [4.3. Qu'est-ce qu'une variable broadcast ?](#q3)
    - [4.4. Qu'est-ce qu'un accumulateur ?](#q4)
    - [4.5. Comment fonctionne Structured Streaming (micro-lots) ?](#q5)
    - [4.6. À quoi sert le trigger ?](#q6)
    - [4.7. Qu'est-ce que le checkpoint ?](#q7)
    - [4.8. Qu'est-ce que le watermark ?](#q8)
    - [4.9. Quels sont les modes de sortie ?](#q9)
    - [4.10. À quoi sert foreachBatch ?](#q10)
    - [4.11. Qu'est-ce que l'exactly-once ?](#q11)
    - [4.12. Comment surveiller une application Spark ?](#q12)
    - [4.13. Comment régler le nombre de partitions ?](#q13)
    - [4.14. Le cache accélère-t-il toujours ?](#q14)
    - [4.15. repartition ou coalesce ?](#q15)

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

### Étape 8 : faire arriver des IRM (`src/simulateur.py`)

<a id="c1"></a>

#### 2.1. Constantes `T0` et `MAX_VOXELS`, fonction `volume_lesion_ml`
- **Ce qu'elle fait :** fixe l'heure de départ fictive (5 janvier 2026, 08:00 UTC), la taille maximale d'un volume, et calcule le volume de lésion d'un masque.
- **Ce qui le fait :** `T0`, `MAX_VOXELS = 16 000 000` et `volume_lesion_ml` (nibabel, lecture par 32 coupes), dans `src/simulateur.py` (lignes 33-41).
- **Questions possibles :**
  - *Pourquoi une limite de taille ?* Les volumes SOOP prennent environ 800 Mo en mémoire : trop pour la démonstration sur notre machine.

<a id="c2"></a>

#### 2.2. Fonction `choisir_irm`
- **Ce qu'elle fait :** choisit 6 IRM jamais vues par le modèle, au hasard mais avec une graine fixe, dont au moins une grosse lésion placée en 2e position.
- **Ce qui le fait :** la fonction `choisir_irm`, avec `lire_manifeste`, `decouvrir_patients` et `random.Random(seed).shuffle`, dans `src/simulateur.py` (lignes 44-69).
- **Questions possibles :**
  - *Pourquoi exclure les 40 patients ?* Le modèle ne doit jamais avoir vu ces IRM : 1 413 candidats sur 1 453.
  - *Pourquoi une grosse lésion ?* Pour montrer l'alerte à 50 mL. Ici sub-soop0381 (64 mL).
  - *Pourquoi écarter les sujets sans lésion ?* Pour pouvoir calculer un Dice.

<a id="c3"></a>

#### 2.3. Fonction `horodatages`
- **Ce qu'elle fait :** donne une heure d'acquisition à chaque IRM, toutes les 4 minutes, sauf la dernière qui est datée de 08:01 : elle arrive en dernier, mais en retard.
- **Ce qui le fait :** la fonction `horodatages` (`timedelta`), dans `src/simulateur.py` (lignes 72-77).
- **Questions possibles :**
  - *Pourquoi une IRM en retard ?* Pour montrer le watermark : une donnée trop en retard est écartée de l'agrégation.
  - *Heure d'événement ou d'arrivée ?* L'heure d'acquisition est le temps de l'événement ; l'arrivée dans le dossier se fait toutes les 8 s en temps réel.

<a id="c4"></a>

#### 2.4. Fonction `deposer`
- **Ce qu'elle fait :** écrit le message JSON d'une IRM dans un dossier provisoire, puis le déplace d'un coup dans le dossier surveillé.
- **Ce qui le fait :** la fonction `deposer`, avec `write_text` puis `os.replace`, dans `src/simulateur.py` (lignes 80-88).
- **Questions possibles :**
  - *Pourquoi ne pas écrire directement dans le dossier surveillé ?* Spark pourrait lire un fichier à moitié écrit. Le déplacement est atomique : le fichier apparaît en entier (testé).

<a id="c5"></a>

#### 2.5. Fonctions `simuler` et `main` du simulateur
- **Ce qu'elle fait :** dépose les IRM une par une, toutes les 8 s, et s'arrête si on le lui demande.
- **Ce qui le fait :** `simuler` (`time.sleep`, un `threading.Event` pour l'arrêt) et `main` (`argparse`), dans `src/simulateur.py` (lignes 91-114).
- **Questions possibles :**
  - *Qui lance le simulateur ?* `streaming.py`, dans un fil séparé, une fois les deux requêtes démarrées.

<a id="g2"></a>

### Étape 8 : la segmentation en continu (`src/streaming.py`)

<a id="c6"></a>

#### 2.6. Schémas et dossiers
- **Ce qu'elle fait :** décrit les colonnes des messages reçus et des résultats, et les dossiers du streaming.
- **Ce qui le fait :** `SCHEMA_IRM`, `SCHEMA_RESULTAT`, `VOXELS_STREAMING_DIR` et `PROVISOIRE_STREAMING_DIR`, dans `src/streaming.py` (lignes 46-51).
- **Questions possibles :**
  - *Pourquoi un schéma obligatoire ?* Une source de fichiers en streaming ne devine pas le schéma. Un type fixe évite aussi qu'une heure soit lue comme du texte.

<a id="c7"></a>

#### 2.7. Fonctions `fichier_lot` et `ecrire_lot` : l'écriture idempotente
- **Ce qu'elle fait :** écrit chaque micro-lot dans un seul fichier au nom fixe, `lot_<batchId>.parquet`, qui remplace l'ancien s'il existe.
- **Ce qui le fait :** `fichier_lot` et `ecrire_lot`, avec `coalesce(1).write` dans un dossier provisoire puis `os.replace`, dans `src/streaming.py` (lignes 54-76).
- **Questions possibles :**
  - *Pourquoi un nom fixe ?* Après une panne, Spark rejoue le dernier lot non validé avec le même `batchId`. Le même lot donne le même fichier : rien en double.
  - *Pourquoi pas un dossier par lot, écrasé ?* Spark donne de nouveaux noms aux fichiers à chaque écriture. La requête 2 lit ce dossier et retient les chemins déjà lus : elle relirait le lot rejoué sous un nouveau nom.
  - *C'est testé ?* Oui, par une vraie reprise sur checkpoint : lot 0 traité deux fois, un seul fichier, 2 lignes.

<a id="c8"></a>

#### 2.8. Fonction `infos_entete`
- **Ce qu'elle fait :** lit l'orientation et la taille des blocs d'une IRM dans son seul en-tête.
- **Ce qui le fait :** la fonction `infos_entete` (nibabel, `taille_bloc` et `orientation` de Fayfa), dans `src/streaming.py` (lignes 79-85).
- **Questions possibles :**
  - *Pourquoi en a-t-on besoin ?* Les features de Yosra utilisent l'orientation (symétrie, positions) ; le volume d'un bloc sert à passer de blocs en millilitres.

<a id="c9"></a>

#### 2.9. Fonction `bilan_segmentation`
- **Ce qu'elle fait :** pour chaque IRM, compte les blocs réels, prédits et bien trouvés, puis calcule le Dice et les volumes.
- **Ce qui le fait :** la fonction `bilan_segmentation`, avec `groupBy("patient_id", "vol_bloc_mm3").agg(count, sum)` et `F.when`, dans `src/streaming.py` (lignes 88-99).
- **Questions possibles :**
  - *Que vaut le Dice si rien n'est à trouver et rien n'est prédit ?* 1 : le modèle a raison (testé).
  - *En vrai, on n'aurait pas le masque.* Exact : le Dice ne sert qu'à l'évaluation. En production, on garderait seulement le volume prédit.

<a id="c10"></a>

#### 2.10. Classe `Segmenteur` : lot déjà écrit et lecture des messages
- **Ce qu'elle fait :** à chaque micro-lot, saute un lot déjà écrit, puis récupère les quelques lignes de métadonnées des IRM reçues.
- **Ce qui le fait :** la méthode `__call__(lot, lot_id)` appelée par `foreachBatch`, avec `fichier_lot(…).exists()` et `collect()` après conversion de l'heure en secondes, dans `src/streaming.py` (lignes 102-130).
- **Questions possibles :**
  - *Le `collect` est-il dangereux ?* Non : il ramène seulement l'identifiant, les chemins et l'heure d'une IRM, jamais des voxels.
  - *Pourquoi convertir l'heure en secondes ?* Bug corrigé : `collect()` rendait une heure locale sans fuseau, relue comme UTC, soit une heure de décalage.

<a id="c11"></a>

#### 2.11. Classe `Segmenteur` : ingestion, features et prédiction
- **Ce qu'elle fait :** lit l'IRM avec le code de Fayfa, l'écrit en blocs puis la relit, calcule les features avec le code de Yosra et applique le modèle avec son seuil.
- **Ce qui le fait :** `manifeste_spark`, `mapInPandas(_udf_voxels)`, `write.mode("overwrite")` dans `voxels/lot_<id>`, `features_en_cache`, `modele.transform` et le seuil 0,701, dans `src/streaming.py` (lignes 132-146).
- **Questions possibles :**
  - *Pourquoi écrire les blocs puis les relire ?* Sinon chaque action suivante relirait le fichier NIfTI : Spark recalcule toute la lignée à chaque action.
  - *Pourquoi réutiliser le code batch ?* Mêmes features qu'à l'entraînement : aucun écart entre l'entraînement et la prédiction.
  - *Où est le goulot, environ 23 s par IRM ?* Lecture du NIfTI, features (fenêtres et jointure de symétrie), prédiction, plus environ 1 s de coût fixe par job Spark.

<a id="c12"></a>

#### 2.12. Classe `Segmenteur` : résultats et alertes
- **Ce qu'elle fait :** ajoute l'heure, le numéro de lot et la durée, déclenche l'alerte si le volume prédit dépasse 50 mL, et écrit le résultat du lot.
- **Ce qui le fait :** `monitoring.alerter`, `createDataFrame(…, SCHEMA_RESULTAT)` et `ecrire_lot`, dans `src/streaming.py` (lignes 148-162).
- **Questions possibles :**
  - *Quels résultats ?* 6 IRM en 144 s, Dice moyen 0,46, 4 alertes dont une fausse (51,6 mL prédits pour 43,8 réels).
  - *Le modèle est-il meilleur qu'au test ?* Non : 4 IRM sur 6 ont une grosse lésion, là où le modèle marche bien.

<a id="c13"></a>

#### 2.13. Fonction `ecrire_infos_patients`
- **Ce qu'elle fait :** écrit une fois la table fixe des 1 453 sujets ATLAS (centre, jours depuis l'AVC).
- **Ce qui le fait :** la fonction `ecrire_infos_patients`, avec `decouvrir_patients`, `createDataFrame` et `coalesce(1)`, dans `src/streaming.py` (lignes 165-173).
- **Questions possibles :**
  - *À quoi sert-elle ?* À la jointure stream-statique : chaque résultat qui arrive est complété par son centre et son délai.

<a id="c14"></a>

#### 2.14. Fonction `ecrire_agregats`
- **Ce qu'elle fait :** écrit chaque lot de la requête d'agrégation dans son fichier, avec le début et la fin de la fenêtre.
- **Ce qui le fait :** la fonction `ecrire_agregats`, appelée par `foreachBatch`, avec `ecrire_lot`, dans `src/streaming.py` (lignes 176-179).
- **Questions possibles :**
  - *Pourquoi `foreachBatch` ici aussi ?* Le sink fichier de Spark n'accepte que le mode append, et nous voulons le mode update.

<a id="c15"></a>

#### 2.15. Fonction `requete_agregats`
- **Ce qu'elle fait :** relit les résultats en continu, les joint à la table fixe, et compte par fenêtre de 10 minutes d'acquisition, avec un retard toléré de 5 minutes.
- **Ce qui le fait :** `readStream.parquet`, jointure `F.broadcast(infos)`, `withWatermark("horodatage", "5 minutes")`, `groupBy(F.window(…, "10 minutes"))`, `approx_count_distinct`, `outputMode("update")`, `checkpointLocation`, `trigger(processingTime="5 seconds")`, dans `src/streaming.py` (lignes 182-201).
- **Questions possibles :**
  - *Expliquez le watermark avec votre exemple.* Watermark = plus grande heure vue − 5 min. Après l'IRM de 08:16, il vaut 08:11 : la fenêtre 08:00-08:10 est fermée. L'IRM de 08:01 arrive ensuite : elle est écartée de l'agrégation, mais quand même segmentée.
  - *Pourquoi le mode update ?* On voit les fenêtres modifiées à chaque lot. En mode append, une fenêtre ne sortirait qu'une fois fermée.
  - *Pourquoi `approx_count_distinct` ?* Spark n'accepte pas le comptage distinct exact en streaming.

<a id="c16"></a>

#### 2.16. Fonctions `reinitialiser` et `etat_final`
- **Ce qu'elle fait :** au début, vide le dossier surveillé, les sorties et les checkpoints ; à la fin, relit les résultats et garde la dernière version de chaque fenêtre.
- **Ce qui le fait :** `reinitialiser` (`shutil.rmtree`) et `etat_final` (`spark.read.parquet`, `toPandas`, dernière ligne par fenêtre), dans `src/streaming.py` (lignes 204-223).
- **Questions possibles :**
  - *Pourquoi effacer les checkpoints ?* Pour une démonstration reproductible. En production, on les garderait pour reprendre après une panne.
  - *Pourquoi garder la dernière version ?* En mode update, une fenêtre est réécrite à chaque lot où elle change : 5 lignes écrites, 2 fenêtres finales.

<a id="c17"></a>

#### 2.17. Fonction `main` du streaming : démarrage des requêtes
- **Ce qu'elle fait :** lit le seuil, choisit les IRM, repart à vide, démarre Spark, branche le monitoring, recharge le modèle et démarre les deux requêtes.
- **Ce qui le fait :** `meilleur_modele.json`, `streams.addListener`, `PipelineModel.load`, puis `readStream.schema(SCHEMA_IRM).option("maxFilesPerTrigger", 1).json(…)` et `writeStream.foreachBatch(segmenteur)` avec checkpoint et trigger de 5 s, dans `src/streaming.py` (lignes 226-251).
- **Questions possibles :**
  - *Pourquoi `foreachBatch` pour la segmentation ?* Le traitement utilise des fenêtres sans notion de temps, un `mapInPandas`, un modèle et plusieurs écritures : Spark refuse ces fenêtres sur un DataFrame de streaming. Avec `foreachBatch`, chaque lot est un DataFrame ordinaire.
  - *Pourquoi une IRM par lot ?* `maxFilesPerTrigger = 1` : plus lisible pour la démonstration et une seule IRM en mémoire à la fois.
  - *Micro-lots ou continu ?* Micro-lots toutes les 5 s : le traitement prend environ 23 s par IRM, et le mode continu n'accepte ni `foreachBatch` ni les agrégations.

<a id="c18"></a>

#### 2.18. Fonction `main` du streaming : attente et arrêt
- **Ce qu'elle fait :** lance le simulateur dans un fil, attend que toutes les IRM soient traitées, surveille les erreurs et le délai maximal, puis arrête proprement et écrit les résultats.
- **Ce qui le fait :** `threading.Thread`, boucle sur `q.exception()`, `processAllAvailable()`, `stop()`, puis `etat_final` et `rapport_monitoring`, dans `src/streaming.py` (lignes 253-278).
- **Questions possibles :**
  - *Que se passe-t-il si une requête plante ?* `q.exception()` n'est plus vide : on arrête tout avec une erreur claire, au lieu d'attendre sans fin.
  - *Pourquoi `processAllAvailable` ?* Pour que la requête d'agrégation traite les derniers résultats avant l'arrêt.

<a id="g3"></a>

### Étape 9 : le monitoring (`src/monitoring.py`)

<a id="c19"></a>

#### 2.19. Classe `JournalProgression`
- **Ce qu'elle fait :** à chaque micro-lot de chaque requête, écrit sa progression complète dans un fichier : lignes reçues, débit, durées, watermark, état, lignes écartées.
- **Ce qui le fait :** la classe `JournalProgression` (`StreamingQueryListener`, méthodes `onQueryStarted`, `onQueryProgress`, `onQueryIdle`, `onQueryTerminated`), fichier `logs/streaming_progression.jsonl`, dans `src/monitoring.py` (lignes 31-58).
- **Questions possibles :**
  - *Pourquoi un listener alors que l'interface Spark montre tout ?* L'interface disparaît à l'arrêt de la session. Le fichier garde une trace qu'on analyse après coup.
  - *Que contient une ligne ?* Le `progress` de Spark en JSON : `numInputRows`, `durationMs`, `eventTime.watermark`, `stateOperators`…

<a id="c20"></a>

#### 2.20. Fonctions `deja_alerte` et `alerter`
- **Ce qu'elle fait :** si le volume prédit dépasse 50 mL, écrit une alerte dans le journal et dans `logs/alertes.jsonl`, sauf si cette IRM a déjà son alerte.
- **Ce qui le fait :** `deja_alerte` (même patient, même heure d'acquisition) et `alerter`, dans `src/monitoring.py` (lignes 61-89).
- **Questions possibles :**
  - *Pourquoi vérifier les doublons ?* Un lot rejoué après une panne déclencherait une deuxième alerte pour la même IRM. Résultat : 4 alertes, 0 doublon.
  - *Pourquoi 50 mL ?* C'est un seuil de démonstration. Le modèle surestime les grosses lésions, d'où une fausse alerte près du seuil.

<a id="c21"></a>

#### 2.21. Fonction `lire_progression`
- **Ce qu'elle fait :** relit le fichier de progression et en fait un tableau : une ligne par lot et par requête.
- **Ce qui le fait :** la fonction `lire_progression` (`json.loads`, lignes vides sautées), dans `src/monitoring.py` (lignes 92-111).
- **Questions possibles :**
  - *Combien de lots ?* 17 : 6 de segmentation et 11 d'agrégation, dont 5 sans donnée qui font seulement avancer le watermark.

<a id="c22"></a>

#### 2.22. Fonctions `fig_progression` et `rapport_monitoring`
- **Ce qu'elle fait :** dessine la durée de chaque lot (figure 08, avec la ligne écartée par le watermark) et écrit le rapport `monitoring.md`.
- **Ce qui le fait :** `fig_progression` (matplotlib) et `rapport_monitoring` (`groupby` pandas, `vers_markdown`), dans `src/monitoring.py` (lignes 114-163).
- **Questions possibles :**
  - *Durée médiane d'un lot ?* 22,9 s pour la segmentation, 9,6 s pour l'agrégation.
  - *Pourquoi 10 s pour agréger une ligne ?* Le coût fixe d'environ 1 s par job, multiplié par les étapes du lot (état, 16 partitions).

<a id="c23"></a>

#### 2.23. Notebook, cellules 17 et 18 : streaming et monitoring
- **Ce qu'elle fait :** affiche les résultats par IRM, les fenêtres agrégées et la figure 08.
- **Ce qui le fait :** `pd.read_csv` sur `streaming_segmentations.csv` et `streaming_fenetres.csv`, `display(Image(…))`, dans `notebooks/demonstration.ipynb`.
- **Questions possibles :**
  - *Où voit-on le watermark ?* L'IRM de 08:01 a bien un résultat de segmentation, mais elle n'est comptée dans aucune fenêtre : [08:00, 08:10) contient 3 IRM, [08:10, 08:20) en contient 2.

<a id="g4"></a>

### Étape 10 : l'optimisation (`src/optimisation.py`)

<a id="c24"></a>

#### 2.24. Fonctions `actions_repetees` et `taille_cache`
- **Ce qu'elle fait :** trois actions typiques sur le même DataFrame de features, et la mesure de la place prise par le cache en mémoire et sur disque.
- **Ce qui le fait :** `actions_repetees` (trois `groupBy … collect()` sur des features de fenêtre) et `taille_cache` (`getRDDStorageInfo` du BlockManager), dans `src/optimisation.py` (lignes 44-61).
- **Questions possibles :**
  - *Pourquoi des features de fenêtre dans les trois actions ?* Piège découvert : si une action ne lit que `label`, Catalyst supprime les fenêtres inutiles, et le cache ralentit (8,46 s avec contre 6,17 s sans).

<a id="c25"></a>

#### 2.25. Fonction `exp_cache`
- **Ce qu'elle fait :** compare trois fois les mêmes actions sans cache, avec cache en mémoire et disque, et avec cache sur disque seul.
- **Ce qui le fait :** la fonction `exp_cache`, avec `persist(StorageLevel.MEMORY_AND_DISK)`, `persist(StorageLevel.DISK_ONLY)` et `unpersist(blocking=True)`, dans `src/optimisation.py` (lignes 64-87).
- **Questions possibles :**
  - *Quel résultat ?* 14,87 s sans cache, 7,73 s avec (×1,92), 8,11 s sur disque seul ; 57,6 Mo en cache.
  - *Le cache accélère-t-il toujours ?* Non : seulement si le calcul coûteux est vraiment réutilisé.
  - *Pourquoi `unpersist(blocking=True)` ?* Pour que le cache soit vraiment vidé avant la mesure suivante.

<a id="c26"></a>

#### 2.26. Fonction `exp_partitions`
- **Ce qu'elle fait :** mesure la même requête avec 200, 16 ou 4 partitions de shuffle, avec et sans AQE.
- **Ce qui le fait :** la fonction `exp_partitions`, avec `spark.sql.shuffle.partitions` et `spark.sql.adaptive.enabled` posés par `mesurer`, dans `src/optimisation.py` (lignes 90-106).
- **Questions possibles :**
  - *Quel résultat ?* 200 sans AQE : 53,84 s ; 16 sans AQE : 4,48 s ; 4 sans AQE : 4,40 s ; 200 avec AQE : 6,82 s ; 16 avec AQE (notre réglage) : 4,67 s.
  - *Pourquoi 4 partitions ne sont pas plus lentes ?* Sur 2 millions de lignes, ce sont les tâches qui coûtent (environ 54 ms chacune), pas le manque de parallélisme.

<a id="c27"></a>

#### 2.27. Fonctions `compter_fichiers` et `exp_ecriture`
- **Ce qu'elle fait :** écrit la même table partitionnée par patient, avec et sans regroupement préalable par patient, et compte les fichiers produits.
- **Ce qui le fait :** `exp_ecriture` avec `repartition(8)` (données mélangées) puis, ou non, `repartition("patient_id")` avant `write.partitionBy("patient_id")`, et `compter_fichiers`, dans `src/optimisation.py` (lignes 109-131).
- **Questions possibles :**
  - *Quel résultat ?* Sans regroupement : 80 fichiers, 13,1 Mo, 5,01 s. Avec : 10 fichiers, 6,5 Mo, 2,00 s (2,5 fois plus rapide).
  - *Pourquoi 80 fichiers ?* `partitionBy` ne déplace pas les données : chacune des 8 tâches écrit un fichier par patient rencontré, 8 × 10.
  - *`repartition` ou `coalesce` ?* `repartition` fait un shuffle et peut regrouper par colonne ; `coalesce` fusionne des partitions sans shuffle, mais ne regroupe pas par patient.

<a id="c28"></a>

#### 2.28. Fonctions `fig_benchmark`, `ecrire_markdown` et `main` de l'optimisation
- **Ce qu'elle fait :** lance les trois expériences sur 10 patients avec un point de reprise par expérience, puis écrit le tableau, le rapport et la figure 09.
- **Ce qui le fait :** `main` (CSV de reprise par expérience, avec une signature), `ecrire_markdown` (`benchmark.md`) et `fig_benchmark` (matplotlib), dans `src/optimisation.py` (lignes 134-203).
- **Questions possibles :**
  - *Pourquoi un point de reprise par expérience ?* La surveillance a arrêté ce benchmark 71 fois pendant la nuit. Les variantes d'une même expérience sont toujours mesurées dans la même session, donc comparables.
  - *Pourquoi 10 patients ?* 2 001 820 blocs : assez pour voir les effets, assez court pour 3 répétitions de chaque variante.

<a id="c29"></a>

#### 2.29. Notebook, cellules 19 et 20 : l'optimisation
- **Ce qu'elle fait :** affiche le rapport des mesures et la figure 09.
- **Ce qui le fait :** `display(Markdown(…))` sur `benchmark.md` et `display(Image(…))`, dans `notebooks/demonstration.ipynb`.
- **Questions possibles :**
  - *Quel réglage avez-vous gardé ?* 16 partitions avec AQE, le cache quand un calcul coûteux est réutilisé, et `repartition("patient_id")` avant une écriture partitionnée.

<a id="c30"></a>

#### 2.30. Notebook, cellule 21 : arrêt
- **Ce qu'elle fait :** arrête la session Spark et affiche les minimums de disque et de RAM observés.
- **Ce qui le fait :** `config.stop_spark()`, dans `notebooks/demonstration.ipynb`.
- **Questions possibles :**
  - *Pourquoi arrêter Spark à la fin ?* Pour rendre la mémoire au système et vider les fichiers temporaires. Minimum observé pendant le notebook : 2,72 Go de RAM.

<a id="g5"></a>

### Tests de ma partie

<a id="c31"></a>

#### 2.31. `tests/test_streaming.py` : simulateur, monitoring et mesures
- **Ce qu'elle fait :** vérifie les heures (croissantes puis un retard), le dépôt atomique, le seuil d'alerte, la relecture de la progression, le tableau markdown, le bilan de segmentation, la tolérance des comparaisons et le comptage des opérateurs.
- **Ce qui le fait :** `test_horodatages_croissants_puis_un_retard`, `test_depot_atomique`, `test_alerte_seulement_au_dessus_du_seuil`, `test_lecture_progression`, `test_vers_markdown`, `test_bilan_segmentation`, `test_memes_resultats_tolere_l_ordre_de_sommation`, `test_compter_operateurs_plan_final_aqe_seulement`, dans `tests/test_streaming.py`.
- **Questions possibles :**
  - *Que vérifie le test du bilan ?* Un Dice de 0,5 sur un cas calculé à la main, et un Dice de 1 quand rien n'est à trouver ni prédit.

<a id="c32"></a>

#### 2.32. `tests/test_streaming.py` : écriture idempotente
- **Ce qu'elle fait :** simule une vraie panne : on efface la validation du lot 0 dans le checkpoint, on relance, et on vérifie que rien n'est écrit en double.
- **Ce qui le fait :** `test_alerte_pas_de_doublon_si_lot_rejoue`, `test_lot_rejoue_sur_checkpoint_n_ecrit_rien_en_double` (`trigger(availableNow=True)`, suppression de `commits/0`) et `test_segmenteur_saute_un_lot_deja_ecrit`, dans `tests/test_streaming.py`.
- **Questions possibles :**
  - *Que montre le test de reprise ?* Spark rejoue bien le lot 0 (numéros reçus : 0 puis 0), mais il reste un seul fichier, 2 lignes, et la requête suivante a vu chaque ligne une seule fois.
  - *Exactly-once alors ?* Avec `foreachBatch`, Spark garantit « au moins une fois ». C'est notre écriture idempotente qui évite les doublons.

<div class="saut"></div>

<a id="nettoyage"></a>

## 3. Nettoyage des données de ma partie

Dans ma partie, les données arrivent en continu. Le nettoyage consiste à choisir des IRM valides, à ne jamais lire un fichier à moitié écrit, à écarter les données trop en retard et à ne rien compter deux fois. Les chiffres viennent du passage de streaming du 16 décembre (12 h 40) et d'un rejeu du tirage du simulateur.

**1. Patients du projet exclus du streaming** : `src/simulateur.py`, lignes 47-48
- Ce qu'on fait : les 40 patients du manifeste sont retirés des candidats.
- Pourquoi : le modèle ne doit jamais avoir vu les IRM du streaming. C'est une vraie évaluation hors échantillon.
- Chiffre : **1 413 candidats** sur 1 453 sujets.

**2. Volumes trop gros ou sans lésion écartés** : `src/simulateur.py`, lignes 53-57
- Ce qu'on fait : on écarte les volumes de plus de 16 millions de voxels (SOOP, environ 800 Mo en mémoire) et les sujets dont le masque est vide.
- Pourquoi : tenir dans la RAM libre de la machine, et pouvoir calculer un Dice.
- Chiffre : avec la graine 42, **6 sujets examinés, aucun écarté** par ces deux règles. Elles protègent sans avoir servi dans ce tirage.

**3. Dépôt atomique des messages** : `src/simulateur.py`, lignes 80-87
- Ce qu'on fait : le JSON est écrit dans un dossier provisoire, puis déplacé d'un coup (`os.replace`) dans le dossier surveillé.
- Pourquoi : la source fichiers de Spark ne doit jamais lire un fichier à moitié écrit.
- Chiffre : **6 messages déposés, 6 lus**, aucun rejeté.

**4. Schéma imposé** : `src/streaming.py`, ligne 46 (et 47-49 pour les résultats)
- Ce qu'on fait : les colonnes et leurs types sont donnés à l'avance (l'heure est de type `timestamp`…).
- Pourquoi : en streaming, Spark ne devine pas le schéma. Un type fixe évite qu'une heure soit lue comme du texte.

**5. Heure d'acquisition sans décalage** : `src/streaming.py`, lignes 123-126 et 149
- Ce qu'on fait : l'heure est convertie en secondes (epoch) avant le `collect`, puis remise en heure UTC.
- Pourquoi : correction d'un vrai défaut. `collect()` rendait une heure locale, relue ensuite comme UTC, soit une heure de décalage.

**6. Lot vide ignoré** : `src/streaming.py`, lignes 127-128
- Ce qu'on fait : un micro-lot sans message ne lance aucun calcul.

**7. Lot rejoué : rien en double** : `src/streaming.py`, lignes 54-76 (`ecrire_lot`), 117-122 (lot déjà écrit sauté) et 132-137 (blocs dans un dossier par lot, écrasé)
- Ce qu'on fait : chaque lot est écrit dans `lot_<batchId>.parquet`, remplacé s'il existe.
- Pourquoi : après une panne, Spark rejoue le lot non validé avec le même `batchId`.
- Chiffres : test de reprise réelle : lot 0 traité deux fois (`[0, 0]`), **1 seul fichier, 2 lignes**, chaque ligne vue une seule fois en aval. Passage réel : 6 fichiers de résultats, 6 dossiers de blocs.

**8. Alertes sans doublon** : `src/monitoring.py`, lignes 61-70 et 78-81
- Ce qu'on fait : une alerte déjà enregistrée pour la même IRM (même patient, même heure d'acquisition) n'est pas réécrite.
- Chiffre : **4 alertes, 0 doublon** dans `logs/alertes.jsonl`.

**9. Données trop en retard écartées (watermark)** : `src/streaming.py`, ligne 187
- Ce qu'on fait : `withWatermark` sur l'heure d'acquisition, avec 5 minutes de retard toléré. Une ligne dont la fenêtre est déjà fermée est écartée de l'agrégation.
- Pourquoi : sans watermark, l'état des fenêtres grossirait sans fin.
- Chiffre : **1 ligne écartée** (l'IRM de 08:01, arrivée quand le watermark valait 08:11, au lot 10 de l'agrégation). Elle est quand même segmentée par la requête 1.

**10. Dernière version de chaque fenêtre** : `src/streaming.py`, lignes 218-220
- Ce qu'on fait : en mode update, une fenêtre est réécrite à chaque lot où elle change. À la fin, on garde sa dernière version.
- Chiffre : **5 lignes de fenêtres écrites** sur 11 lots d'agrégation → **2 fenêtres finales** (3 IRM de 08:00 à 08:10, 2 IRM de 08:10 à 08:20).

**11. Lignes vides du journal ignorées** : `src/monitoring.py`, lignes 97-99
- Ce qu'on fait : en relisant `streaming_progression.jsonl`, on saute les lignes vides.
- Chiffre : **17 lots** relus (6 de segmentation, 11 d'agrégation).

<div class="saut"></div>

<a id="cours"></a>

## 4. Questions de cours : optimiseur, streaming, monitoring et optimisation

Pour chaque question : une réponse courte, puis un exemple tiré de notre code.

<a id="q1"></a>

#### 4.1. Qu'est-ce que Catalyst ?

**Réponse :** L'optimiseur de Spark SQL et des DataFrames. Il part du plan logique, le vérifie avec le catalogue, puis le réécrit avec des règles : il pousse les filtres vers la lecture, supprime les colonnes inutiles, simplifie les expressions. Il produit des plans physiques et choisit, par exemple, le type de jointure.

**Dans notre code :** Élagage des colonnes vu dans `optimisation.py` : quand une action ne lisait pas les fenêtres, Catalyst les supprimait (6,17 s sans cache contre 8,46 s avec). Poussée des filtres : `PartitionFilters` dans le plan, 3 tâches au lieu de 17 (`avance.py`, ligne 144).

<a id="q2"></a>

#### 4.2. Qu'est-ce que Tungsten ?

**Réponse :** Le moteur d'exécution de Spark. Il range les lignes en binaire compact plutôt qu'en objets Java, gère lui-même la mémoire, et génère du code : plusieurs opérateurs sont fusionnés en une seule fonction compilée (« whole-stage codegen »).

**Dans notre code :** Dans nos plans, les opérateurs précédés de `*` (par exemple `* SortMergeJoin`, `* Project`) sont compilés ensemble. La fonction native `log1p` (0,34 s) en profite. L'UDF Python (12,42 s) en sort, car elle s'exécute dans un processus Python.

<a id="q3"></a>

#### 4.3. Qu'est-ce qu'une variable broadcast ?

**Réponse :** Une valeur en lecture seule, envoyée une seule fois à chaque exécuteur (au lieu d'une fois par tâche), puis gardée en mémoire. Utile pour une table de correspondance ou un petit modèle. La jointure broadcast repose sur la même idée.

**Dans notre code :** Nous utilisons la jointure broadcast (`F.broadcast(stats)` dans `normaliser`, `F.broadcast(infos)` dans la jointure stream-statique), mais pas de variable broadcast explicite. Les petites listes, comme les groupes du manifeste (`ingestion.py`, lignes 137-138), partent avec le code de la tâche.

<a id="q4"></a>

#### 4.4. Qu'est-ce qu'un accumulateur ?

**Réponse :** Une variable que les tâches peuvent seulement incrémenter, et que seul le driver lit : compteurs, sommes. Elle n'est fiable que dans une action : dans une transformation, une tâche relancée peut compter deux fois.

**Dans notre code :** Nous n'en utilisons pas. Nos comptes passent par des agrégations Spark, exactes même si une tâche est relancée : par exemple le contrôle des lésions en SQL, ou les comptes par label avant le sous-échantillonnage.

<a id="q5"></a>

#### 4.5. Comment fonctionne Structured Streaming (micro-lots) ?

**Réponse :** La source est vue comme une table qui grandit sans fin. À chaque déclenchement, Spark traite les nouvelles lignes comme un petit job batch : un micro-lot. On écrit donc le même code qu'en batch. Un mode continu (latence d'environ 1 ms) existe, mais il est limité et expérimental.

**Dans notre code :** Deux requêtes dans `streaming.py` : la segmentation (source JSON, une IRM par lot avec `maxFilesPerTrigger = 1`, ligne 246) et l'agrégation (source Parquet des résultats). Passage réel : 6 lots de segmentation, 11 d'agrégation.

<a id="q6"></a>

#### 4.6. À quoi sert le trigger ?

**Réponse :** Il fixe quand lancer un lot. Par défaut, dès que le précédent est fini. `processingTime` : à intervalle fixe. `availableNow` : traite tout ce qui est disponible, en plusieurs lots, puis s'arrête. `once` : ancienne version d'un seul lot. `continuous` : mode continu.

**Dans notre code :** `trigger(processingTime="5 seconds")` pour les deux requêtes (`streaming.py`, lignes 200 et 249). `availableNow=True` dans le test de reprise, pour que la requête s'arrête seule.

<a id="q7"></a>

#### 4.7. Qu'est-ce que le checkpoint ?

**Réponse :** Le dossier où la requête note, avant chaque lot, ce qu'elle va lire (offsets), puis les lots terminés (commits), ainsi que l'état des agrégations. Au redémarrage, elle reprend au dernier lot validé, et rejoue celui qui n'était pas validé.

**Dans notre code :** `data/streaming/checkpoints/segmentation` et `.../agregats`. Le test efface `commits/0` : Spark rejoue le lot 0 avec le même `batchId`, ce qui nous a obligés à rendre l'écriture idempotente.

<a id="q8"></a>

#### 4.8. Qu'est-ce que le watermark ?

**Réponse :** Le retard toléré sur l'heure de l'événement. Watermark = plus grande heure vue − délai. Une fenêtre qui se termine avant le watermark est fermée : son état est supprimé, et une ligne qui arrive ensuite pour elle est écartée. Sans watermark, l'état grossirait sans fin.

**Dans notre code :** `withWatermark("horodatage", "5 minutes")`, fenêtres de 10 min (`streaming.py`, ligne 187). Après l'IRM de 08:16, le watermark vaut 08:11. L'IRM de 08:01, arrivée ensuite, est écartée de l'agrégation (1 ligne), mais elle est quand même segmentée.

<a id="q9"></a>

#### 4.9. Quels sont les modes de sortie ?

**Réponse :** `append` : seulement les nouvelles lignes définitives ; avec une agrégation, une fenêtre ne sort qu'une fois fermée par le watermark. `update` : les lignes modifiées depuis le dernier lot. `complete` : tout le résultat à chaque lot (agrégations seulement, l'état n'est jamais vidé).

**Dans notre code :** Mode `update` pour l'agrégation (`streaming.py`, ligne 197) : on voit les fenêtres tout de suite. `etat_final` garde la dernière version de chaque fenêtre : 5 lignes écrites → 2 fenêtres finales.

<a id="q10"></a>

#### 4.10. À quoi sert foreachBatch ?

**Réponse :** Spark passe chaque micro-lot à notre fonction comme un DataFrame batch ordinaire, avec son numéro (`batchId`). On peut alors utiliser tout le code batch (fenêtres, modèle, plusieurs écritures) et écrire vers n'importe quelle destination, y compris en mode update vers des fichiers.

**Dans notre code :** `Segmenteur` (`streaming.py`, lignes 102-162) : ingestion, features et modèle exactement comme en batch, ce qui est impossible directement sur un DataFrame de streaming (fenêtres sans notion de temps). `ecrire_agregats` pour la requête 2.

<a id="q11"></a>

#### 4.11. Qu'est-ce que l'exactly-once ?

**Réponse :** Chaque donnée compte exactement une fois dans le résultat, même après une panne. Il faut une source rejouable, un checkpoint, et une écriture idempotente ou transactionnelle. Avec `foreachBatch`, Spark ne garantit que « au moins une fois » : c'est à nous de rendre l'écriture idempotente.

**Dans notre code :** `ecrire_lot` (`streaming.py`, lignes 59-76) : fichier au nom fixe `lot_<batchId>.parquet`, mis en place avec `os.replace`. Test de vraie reprise : lot 0 traité deux fois, mais 1 seul fichier, 2 lignes, et chaque ligne vue une fois en aval.

<a id="q12"></a>

#### 4.12. Comment surveiller une application Spark ?

**Réponse :** L'interface web (port 4040) montre les jobs, les stages, le cache (Storage), les exécuteurs, les plans SQL exécutés avec leurs métriques, et les requêtes de streaming. Elle disparaît à l'arrêt de l'application, sauf avec un History Server. Un `StreamingQueryListener`, ou `lastProgress`, donne la progression de chaque lot dans le programme.

**Dans notre code :** `JournalProgression` (`monitoring.py`, lignes 31-58) écrit chaque lot en JSON (17 lots). L'API REST de l'interface nous a servi à lire le plan exécuté des features. La surveillance RAM/disque de `config.py` complète le tout.

<a id="q13"></a>

#### 4.13. Comment régler le nombre de partitions ?

**Réponse :** Viser quelques tâches par cœur, avec des partitions ni minuscules ni énormes. `spark.sql.shuffle.partitions` vaut 200 par défaut, trop pour un petit volume sur 8 cœurs. AQE corrige en partie un mauvais réglage en fusionnant les petites partitions.

**Dans notre code :** `exp_partitions` (`optimisation.py`, ligne 90), 10 patients : 200 sans AQE 53,84 s (1 053 tâches), contre 4,67 s avec 16 et AQE. Environ 54 ms par tâche en plus.

<a id="q14"></a>

#### 4.14. Le cache accélère-t-il toujours ?

**Réponse :** Non. Il aide seulement si un calcul coûteux est vraiment relu plusieurs fois. Sinon, il force à calculer et à stocker toutes les colonnes, y compris celles que Catalyst aurait supprimées.

**Dans notre code :** `exp_cache` (`optimisation.py`, ligne 64) : 14,87 s → 7,73 s (×1,92) quand les trois actions relisent les fenêtres. Dans une première version, deux actions ne les lisaient pas, et le cache ralentissait (8,46 s contre 6,17 s).

<a id="q15"></a>

#### 4.15. repartition ou coalesce ?

**Réponse :** `repartition(n)` ou `repartition(colonne)` fait un shuffle complet : les partitions sont équilibrées, regroupées par clé, et on peut augmenter leur nombre. `coalesce(n)` fusionne des partitions sans shuffle : c'est rapide, mais seulement pour diminuer, et les partitions peuvent être déséquilibrées.

**Dans notre code :** `repartition("patient_id")` avant `partitionBy` : 10 fichiers au lieu de 80, 2,00 s contre 5,01 s (`exp_ecriture`, `optimisation.py`, ligne 114). `coalesce(1)` pour écrire un seul fichier par lot en streaming et la table patients.
