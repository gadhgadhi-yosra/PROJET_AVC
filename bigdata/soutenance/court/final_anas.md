# Dossier de soutenance : Anas

Projet : segmentation des lésions d'AVC avec Spark (jeu ATLAS v3). Groupe : Fayfa, Yosra, Anas.  
Ma partie : streaming, monitoring, optimisation (et leurs tests). Ordre de passage : Fayfa, puis Yosra, puis **Anas**. Temps : **environ 4 min**.

<div class="pitch">

**Mon fil en 4 minutes**

1. `simulateur.py` : 6 IRM jamais vues par le modèle arrivent une par une, toutes les 8 s, dont une en retard.
2. `streaming.py` (**le cœur**) : requête 1, segmentation de chaque IRM avec le modèle de Yosra (`foreachBatch`, écriture idempotente) ; requête 2, comptage par fenêtres de 10 min avec un watermark de 5 min. **6 IRM en 144 s, Dice moyen 0,46, 4 alertes.**
3. `monitoring.py` : chaque micro-lot est journalisé, alertes au-delà de 50 mL.
4. `optimisation.py` : cache ×1,92 ; 16 partitions + AQE au lieu de 200 ; `repartition` avant l'écriture : 10 fichiers au lieu de 80.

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

### `src/streaming.py` : la segmentation en continu (fichier central)

**Ce que fait le fichier.** Deux requêtes Structured Streaming tournent ensemble. La **requête 1** surveille un dossier de messages JSON (une IRM par lot) et, pour chaque lot, réutilise le code batch : ingestion de Fayfa, features et modèle de Yosra, puis écrit le résultat et déclenche les alertes. La **requête 2** relit ces résultats en continu, les joint à une table fixe des patients (jointure stream-statique) et compte les IRM par fenêtre de 10 min d'acquisition.

| Fonction | Rôle |
|---|---|
| `Segmenteur` (appelé par `foreachBatch`) | pour chaque lot : lire l'IRM, écrire puis relire ses blocs, features, prédiction avec le seuil 0,701, Dice et volume, alerte si ≥ 50 mL |
| `ecrire_lot` | **écriture idempotente** : un fichier au nom fixe `lot_<batchId>.parquet`, remplacé s'il existe |
| `requete_agregats` | `withWatermark("horodatage", "5 minutes")`, `window` de 10 min, mode `update` |
| `ecrire_infos_patients` | table fixe des 1 453 sujets (centre, délai) pour la jointure stream-statique |
| `bilan_segmentation` | blocs réels, prédits, communs → Dice et volumes en mL |
| `main` | démarre les 2 requêtes (`trigger` 5 s, `maxFilesPerTrigger = 1`), lance le simulateur, attend, arrête proprement |

**Questions probables**
- *Pourquoi `foreachBatch` ?* Le traitement utilise des fenêtres sans notion de temps, `mapInPandas`, un modèle et plusieurs écritures : impossible sur un DataFrame de streaming. Dans `foreachBatch`, chaque lot est un DataFrame ordinaire.
- *Pourquoi un nom de fichier fixe ?* Après une panne, Spark rejoue le lot non validé avec le même `batchId` : même lot = même fichier = rien en double (testé par une vraie reprise).
- *Expliquez le watermark avec votre exemple.* Watermark = plus grande heure vue − 5 min. Après l'IRM de 08:16, il vaut 08:11 : la fenêtre 08:00-08:10 est fermée. L'IRM de 08:01 arrive ensuite : écartée de l'agrégation, mais quand même segmentée.
- *Pourquoi le mode update ?* On voit les fenêtres dès qu'elles changent ; en append, une fenêtre ne sort qu'une fois fermée.
- *Micro-lots ou continu ?* Micro-lots toutes les 5 s : ~23 s par IRM, et le mode continu n'accepte ni `foreachBatch` ni les agrégations.
- *Le modèle est-il meilleur qu'au test (0,46 contre 0,40) ?* Non : 4 IRM sur 6 ont une grosse lésion, là où il marche bien. Une fausse alerte : 51,6 mL prédits pour 43,8 réels.
- *Le `collect` est-il dangereux ?* Non : il ramène l'identifiant, les chemins et l'heure d'une IRM, jamais des voxels.

### Fichiers secondaires (résumé)

**`src/simulateur.py`** : fait arriver les IRM.
- `choisir_irm` : 6 IRM hors des 40 patients du projet (1 413 candidats), graine fixe, au moins une grosse lésion (64 mL) pour l'alerte.
- `horodatages` : une IRM toutes les 4 min d'acquisition, sauf la dernière datée de 08:01, pour montrer le watermark.
- `deposer` : écrit le JSON dans un dossier provisoire puis le déplace d'un coup (`os.replace`) : Spark ne lit jamais un fichier à moitié écrit.

**`src/monitoring.py`** : surveille le streaming.
- `JournalProgression` (`StreamingQueryListener`) : écrit la progression de chaque lot en JSON (lignes, durées, watermark, état). 17 lots : 6 de segmentation, 11 d'agrégation.
- `alerter` : alerte si le volume prédit ≥ 50 mL, sans doublon pour une même IRM (4 alertes, 0 doublon).
- `rapport_monitoring` : figure 08 et `monitoring.md` (lot médian : 22,9 s en segmentation, 9,6 s en agrégation).

**`src/optimisation.py`** : trois mesures sur 10 patients (2 M blocs), médiane de 3.

| Expérience | Résultat |
|---|---|
| `exp_cache` : mêmes actions sans / avec cache | 14,87 s → **7,73 s (×1,92)**, 57,6 Mo en cache |
| `exp_partitions` : partitions de shuffle et AQE | 200 sans AQE **53,84 s** ; 16 + AQE (notre réglage) **4,67 s** |
| `exp_ecriture` : `repartition("patient_id")` avant `partitionBy` | **10 fichiers au lieu de 80**, 2,00 s contre 5,01 s |

**Notebook, cellules 17 à 21** : résultats par IRM, fenêtres agrégées, figures 08 et 09, arrêt de Spark.  
**Tests** (`test_streaming.py`) : heures du simulateur, dépôt atomique, seuil d'alerte, Dice calculé à la main, et **vraie reprise sur checkpoint** : lot 0 rejoué (0 puis 0), mais 1 seul fichier et 2 lignes.

**Questions probables sur ces fichiers**
- *Pourquoi un listener alors que l'interface Spark montre tout ?* L'interface disparaît à l'arrêt ; le fichier garde une trace qu'on analyse après coup.
- *Le cache accélère-t-il toujours ?* Non : quand une action ne lisait pas les fenêtres, Catalyst les supprimait, et le cache ralentissait (8,46 s contre 6,17 s).
- *Pourquoi 80 fichiers sans `repartition` ?* `partitionBy` ne déplace pas les données : 8 tâches × 10 patients.
- *Pourquoi 4 partitions ne sont pas plus lentes que 16 ?* Sur 2 M lignes, c'est le coût fixe des tâches (~54 ms chacune) qui compte.

## 3. Nettoyage des données (en bref)

| Règle | Où | Chiffre |
|---|---|---|
| Patients du projet exclus du streaming | `simulateur.py` | 1 413 candidats sur 1 453 |
| Volumes trop gros ou sans lésion écartés | `simulateur.py` | 6 examinés, 0 écarté |
| Dépôt atomique des messages | `simulateur.py` | 6 déposés, 6 lus |
| Schéma imposé à la source | `streaming.py` | heure typée `timestamp` |
| Heure sans décalage (passage par l'epoch) | `streaming.py` | bug d'une heure corrigé |
| Lot vide ignoré | `streaming.py` | aucun calcul lancé |
| Lot rejoué sans doublon | `streaming.py` | 1 fichier, 2 lignes après reprise |
| Alertes sans doublon | `monitoring.py` | 4 alertes, 0 doublon |
| Watermark de 5 min | `streaming.py` | 1 ligne en retard écartée |
| Dernière version de chaque fenêtre | `streaming.py` | 5 lignes écrites → 2 fenêtres |

<div class="saut"></div>

## 4. Questions de cours : optimiseur, streaming, monitoring et optimisation

- **Catalyst ?** L'optimiseur des DataFrames : pousse les filtres vers la lecture, supprime les colonnes inutiles, choisit les jointures. *Chez nous :* fenêtres supprimées quand une action ne les lisait pas ; `PartitionFilters` (3 tâches au lieu de 17).
- **Tungsten ?** Le moteur d'exécution : lignes en binaire compact, mémoire gérée par Spark, code généré (« whole-stage codegen », les `*` du plan). *Chez nous :* `log1p` natif 0,34 s contre 12,42 s en UDF Python.
- **Variable broadcast ?** Valeur en lecture seule envoyée une fois par exécuteur. *Chez nous :* jointures broadcast (`F.broadcast`), pas de variable broadcast explicite.
- **Accumulateur ?** Compteur que les tâches incrémentent et que seul le driver lit ; fiable seulement dans une action. *Chez nous :* aucun, nos comptes sont des agrégations.
- **Structured Streaming ?** La source est une table qui grandit ; chaque déclenchement traite les nouvelles lignes comme un petit job batch (micro-lot). *Chez nous :* 6 lots de segmentation, 11 d'agrégation.
- **Trigger ?** Quand lancer un lot : par défaut dès que possible, `processingTime`, `availableNow`, `continuous`. *Chez nous :* `processingTime="5 seconds"` ; `availableNow` dans le test.
- **Checkpoint ?** Dossier où la requête note ce qu'elle va lire (offsets), les lots terminés (commits) et l'état ; au redémarrage, elle rejoue le lot non validé. *Chez nous :* le test efface `commits/0`.
- **Watermark ?** Retard toléré sur l'heure de l'événement ; ferme les fenêtres et supprime leur état. *Chez nous :* 5 min, 1 ligne écartée.
- **Modes de sortie ?** `append` (lignes définitives), `update` (lignes modifiées), `complete` (tout, à chaque lot). *Chez nous :* `update`.
- **foreachBatch ?** Chaque micro-lot passe à notre fonction comme un DataFrame batch, avec son `batchId`. *Chez nous :* `Segmenteur`, `ecrire_agregats`.
- **Exactly-once ?** Chaque donnée compte une fois, même après une panne : source rejouable + checkpoint + écriture idempotente. `foreachBatch` seul = « au moins une fois ». *Chez nous :* `ecrire_lot`.
- **Surveiller une application Spark ?** Interface web (port 4040 : jobs, stages, Storage, SQL, streaming), History Server, `StreamingQueryListener`. *Chez nous :* `JournalProgression` et la surveillance RAM/disque.
- **Nombre de partitions ?** Quelques tâches par cœur ; 200 par défaut est trop pour un petit volume ; AQE fusionne les petites. *Chez nous :* 53,84 s contre 4,67 s.
- **Le cache accélère-t-il toujours ?** Non : seulement si un calcul coûteux est relu ; sinon il force à tout calculer. *Chez nous :* ×1,92, mais plus lent dans la première version.
- **repartition ou coalesce ?** `repartition` : shuffle complet, équilibré, peut regrouper par colonne ou augmenter. `coalesce` : sans shuffle, seulement pour diminuer. *Chez nous :* `repartition("patient_id")` avant l'écriture, `coalesce(1)` pour un seul fichier par lot.
