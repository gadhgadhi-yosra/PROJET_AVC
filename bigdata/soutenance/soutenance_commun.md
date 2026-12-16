# Soutenance : ce que tout le monde doit savoir

À lire par les trois. Chacun a ensuite son fichier détaillé :
- `soutenance_fayfa.md` : infrastructure, sélection des patients, ingestion, exploration ;
- `soutenance_yosra.md` : features, découpage, Spark ML ;
- `soutenance_anas.md` : Spark avancé, streaming, monitoring, optimisation, notebook.

Les chiffres ci-dessous viennent des exécutions du 15-16 décembre (fichiers de `reports/`,
`models/meilleur_modele.json`, `JOURNAL_NUIT.md`). Les modèles sont reproductibles (graine 42).
Les temps mesurés peuvent changer un peu d'une exécution à l'autre.

---

## 1. Le projet en une phrase

À partir des IRM T1 3D (format NIfTI) et des masques de lésion du jeu ATLAS v3, nous
construisons avec Spark une table de « blocs » d'environ 2 mm. Nous l'explorons, calculons
des features de voisinage et de symétrie, puis entraînons des modèles Spark ML qui disent,
bloc par bloc, « lésion ou pas ». Le meilleur modèle segmente ensuite en continu des IRM qui
arrivent dans un dossier (Structured Streaming), avec monitoring et mesures d'optimisation.

## 2. Architecture (une page)

```
                     ATLAS v3 (1 453 sujets, 55 centres, NIfTI .nii.gz, lus sur place)
                                         │
  [Fayfa] 2. src/donnees.py      tirage de 40 patients (graine 42) ──► data/manifeste_patients.csv
                                         │
  [Fayfa] 3. src/ingestion.py    mapInPandas + nibabel, blocs ~2 mm ──► data/voxels/  (Parquet, partitionBy patient_id)
                                 contrôle des lésions (Spark SQL)    ──► data/patients/ + controle_lesions_ingestion.csv
                                         │
  [Fayfa] 4. src/exploration.py  Spark SQL : déséquilibre, tailles, intensités par centre ──► figures 01-05
                                         │   (conclusion : il faut normaliser par patient)
  [Yosra] 5. src/features.py     z-score par patient, fenêtres (voisins), symétrie, positions
                                 découpage par patient, sous-échantillonnage du train
                                                                    ──► data/features/{complet,train,test}
                                         │
  [Yosra] 6. src/modelisation.py Pipeline (Ecreteur → VectorAssembler → StandardScaler → LR / RF / GBT)
                                 CrossValidator par patient, seuil hors pli ──► models/meilleur_modele/ (RF)
                                         │
  [Anas]  7. src/avance.py       broadcast, AQE, élagage, UDF : mesures + plans ──► spark_avance.md
  [Anas]  8. src/simulateur.py   dépose une IRM (JSON) toutes les 8 s dans data/incoming/
          8. src/streaming.py    requête 1 : segmentation (foreachBatch, même code qu'en batch)
                                 requête 2 : jointure stream-statique + watermark + fenêtre de 10 min
  [Anas]  9. src/monitoring.py   StreamingQueryListener, alertes ≥ 50 mL ──► monitoring.md, figure 08
  [Anas] 10. src/optimisation.py cache, partitions de shuffle, écriture partitionnée ──► benchmark.md, figure 09

  Transversal [Fayfa] : src/config.py (SparkSession unique, réglages, surveillance RAM/disque),
                        run_all.py (tout enchaîner), tests/ (pytest)
```

Principes qui reviennent partout (à savoir dire tous les trois) :
1. **Une seule SparkSession**, créée par `config.get_spark()`, avec tous les réglages au même endroit.
2. **Rien de gros ne revient sur le driver** : on ne fait `collect()` / `toPandas()` que sur des
   agrégats (une ligne par patient, par classe, par lot…).
3. **Pas de fuite de données** : découpage par patient, sous-échantillonnage après le découpage,
   plis de validation croisée par patient, seuil réglé sans le test, modèle choisi sur la CV.
4. **Chaque choix est mesuré** : plans `explain()` enregistrés dans `reports/plans/`, temps
   médians sur 3 répétitions exécutées à tour de rôle.
5. **Machine fragile** : 15,8 Go de RAM mais environ 3 Go libres au repos. D'où la mémoire du
   driver à 2 Go, la surveillance RAM/disque et les points de reprise.

## 3. Environnement

| Élément | Valeur |
|---|---|
| Spark | 4.2.0, mode `local[*]` (driver et exécuteurs dans une seule JVM), 8 cœurs logiques |
| Python / Java | 3.12 / JDK 17 ; Windows 11 (winutils.exe nécessaire pour Hadoop) |
| Mémoire du driver | 2 Go (6 Go puis 4 Go ont fait gonfler le fichier d'échange Windows jusqu'à remplir le disque) |
| Partitions de shuffle | 16 (défaut Spark : 200), AQE activé |
| Bibliothèques | pyspark, nibabel (lecture NIfTI), numpy, pandas 2.3 (pyspark 4.2 ne gère pas pandas 3), pyarrow, matplotlib, psutil, pytest |

## 4. Chiffres clés (à connaître par cœur)

**Données**
- ATLAS v3 : 1 453 sujets complets dans 55 centres ; nous en tirons **40** (graine 42), de **22 centres**.
- 123,4 millions de voxels de cerveau dans les volumes d'origine → **7 931 189 blocs** (~2 mm), 24 Mo de Parquet.
- **2,01 %** de blocs de lésion (159 565), soit **49 sains pour 1 lésion** ; de 0,001 % à 23,35 % selon le patient.
- Volume de lésion médian **9,7 mL** (de 0,03 à 290 mL) : 9 patients < 1 mL, 12 entre 1 et 10, 14 entre 10 et 50, 5 ≥ 50 mL.
- L'intensité médiane brute varie d'un **facteur 58** entre patients (43,8 à 2 540).
  Rapport dispersion entre patients / dans un patient : **1,75 en brut → 0,06 après z-score**.
- Contrôle de l'ingestion : pour les 40 patients, la lésion reconstituée = la lésion d'origine (écart nul). Aucune lésion disparue.

**Découpage**
- **27 patients en train** (plis 9/9/9), **13 en test**, stratifié sur la classe de volume, aucun patient commun.
- Train : 5 229 785 blocs (2,25 % lésion) → **471 152 après sous-échantillonnage** (24,96 % lésion, ratio 3 sains : 1 lésion, fraction de sains gardée f = 0,0690).
- Test non modifié : 2 701 404 blocs, **1,55 % de lésion**.

**Features : cache du voisinage (40 patients, médiane de 3)**
- Vérifié sur le plan exécuté : sans cache, les 3 Window sont recalculées dans chaque branche de l'auto-jointure de symétrie (6 Window).
- Voisinage mis en cache avant la symétrie (`features_en_cache`) : **45,6 s → 36,6 s**, résultat identique.

**Modèles (test, seuil réglé hors pli)**

| Modèle | AUC PR (CV) | Seuil | Dice global | Dice moyen / patient | AUC ROC | AUC PR test |
|---|---|---|---|---|---|---|
| LogisticRegression | 0,7306 | 0,704 | 0,3126 | 0,1724 | 0,880 | 0,294 |
| **RandomForest (retenu)** | **0,7848** | **0,701** | **0,4018** | **0,2328** | **0,907** | **0,358** |
| GBT | 0,7739 | 0,816 | 0,4064 | 0,2258 | 0,901 | 0,373 |

- RF retenu sur la **CV seule** (GBT est à peine meilleur sur le test, mais choisir sur le test serait tricher).
- RF : 100 arbres, profondeur 12. Feature la plus importante : **asym_moy6 (0,30)**.
- Limite principale : petites lésions. Dice moyen 0,016 pour les 6 patients de test < 2 mL, 0,419 pour les 7 ≥ 9,9 mL.

**Spark avancé (40 patients)**
- Broadcast join 1,14 s (18 tâches) contre sort-merge 2,99 s (50 tâches).
- AQE : 27 tâches et 1,31 s contre 408 tâches et 6,30 s sans AQE.
- Élagage de partitions : 3 tâches contre 17.
- Fonction native 0,34 s < Pandas UDF 9,64 s < UDF Python 12,42 s.

**Streaming**
- 6 IRM jamais vues (hors des 40), une toutes les 8 s ; traitées en 144 s ; ~**23 s par IRM** (médiane 22,9 s).
- Écritures idempotentes : un lot rejoué après une panne (même `batchId`) n'écrit rien en double (testé par une vraie reprise sur checkpoint).
- Dice moyen 0,46 (lésions surtout grosses) ; 4 alertes ≥ 50 mL, dont 1 fausse (51,6 mL prédits pour 43,8 mL réels).
- Watermark : l'IRM en retard (08:01) est écartée de l'agrégation (`numRowsDroppedByWatermark = 1`) mais quand même segmentée.

**Optimisation (10 patients, 2 001 820 blocs, médiane de 3)**
- Cache : 14,87 s sans cache → 7,73 s avec `cache()` (×1,92).
- 200 partitions sans AQE : 53,84 s ; 16 partitions avec AQE (notre réglage) : 4,67 s.
- `repartition("patient_id")` avant `partitionBy` : 10 fichiers et 2,00 s, contre 80 fichiers et 5,01 s.

## 5. Vocabulaire Spark (à maîtriser par les trois)

| Terme | Explication simple |
|---|---|
| **Transformation** | Décrit un calcul (`filter`, `select`, `join`, `groupBy`…). Rien ne s'exécute : Spark construit un plan (évaluation paresseuse). |
| **Action** | Déclenche l'exécution : `count`, `collect`, `toPandas`, `first`, `show`, `write`. |
| **Transformation étroite** | Chaque partition de sortie ne dépend que d'une partition d'entrée (`filter`, `withColumn`, `mapInPandas`, `sampleBy`, `coalesce`) : pas d'échange réseau. |
| **Transformation large / shuffle** | Les lignes doivent être regroupées par clé entre partitions (`groupBy`, `join` non diffusé, fenêtre, `distinct`, `repartition`). Visible dans `explain()` comme un opérateur **Exchange**. C'est l'opération la plus chère. |
| **Exchange hashpartitioning** | Le shuffle : les lignes sont redistribuées selon un hash de la clé. |
| **BroadcastExchange / BroadcastHashJoin** | La petite table est envoyée entière à chaque tâche. La grande table ne bouge pas : pas de shuffle de la grande table. |
| **SortMergeJoin** | Jointure de deux grandes tables : shuffle des deux côtés, tri, puis fusion. |
| **HashAggregate (partiel puis final)** | Agrégation en deux temps : pré-agrégation dans chaque partition, Exchange, puis agrégation finale. |
| **Window** | Fonction de fenêtre. Dans le plan : Exchange (partitionBy) + Sort (orderBy) + Window. |
| **AQE (Adaptive Query Execution)** | Spark réoptimise le plan pendant l'exécution avec les vraies tailles : fusion des petites partitions (`AQEShuffleRead coalesced`), passage en broadcast. Le plan affiche alors « Final Plan » et « Initial Plan ». |
| **PartitionFilters** | Dans le scan Parquet : seuls les dossiers `patient_id=…` utiles sont lus (élagage de partitions). |
| **PushedFilters** | Filtre transmis au lecteur Parquet, qui saute des blocs de lignes grâce aux statistiques min/max. |
| **InMemoryTableScan** | Lecture d'un DataFrame mis en cache. |
| **Écriture idempotente** | Réécrire le même lot donne le même résultat, sans doublon. En streaming, un lot rejoué après une panne garde le même `batchId` : on écrit `lot_<batchId>.parquet`, remplacé s'il existe. |
| **Catalyst** | L'optimiseur de Spark SQL : élagage des colonnes, poussée des filtres, choix des jointures. |
| **Tâche / stage / job** | Une action lance un job. Un job est découpé en stages aux frontières de shuffle, et chaque stage a une tâche par partition. |
| **Micro-lot (streaming)** | Structured Streaming traite les nouvelles données par petits lots, déclenchés ici toutes les 5 s. |
| **Checkpoint** | Dossier où une requête de streaming note ce qu'elle a déjà lu et son état, pour reprendre après une panne. |
| **Watermark** | Retard toléré sur l'heure de l'événement. Au-delà, l'état d'une fenêtre est fermé et les lignes trop en retard sont écartées. |

## 6. « Pourquoi Spark et pas pandas ? » (question certaine)

Réponse honnête en trois points :
1. **Les données brutes** : 123 millions de voxels de cerveau rien que pour 40 patients. Un volume
   SOOP fait environ 780 Mo en mémoire une fois chargé, avec seulement ~3 Go libres sur la machine.
   Spark répartit la lecture des NIfTI entre workers et déborde sur disque au lieu de planter.
2. **Le passage à l'échelle** : le même code tourne sur 3 patients (`--rapide`), 40, ou les 1 453
   sujets d'ATLAS, en local ou sur un cluster, sans réécriture.
3. **Tout le cycle dans un seul outil** : SQL (exploration), fenêtres et jointures (features),
   ML avec validation croisée (Spark ML), streaming avec état (Structured Streaming).

À reconnaître si on insiste : après agrégation en blocs, la table de 40 patients (7,9 M lignes,
24 Mo de Parquet) tiendrait dans pandas. Notre surcoût fixe mesuré est d'environ 1 s par job
Spark sur cette machine. Pour ce volume, Spark est plus lent qu'un script pandas. Il devient
utile quand on monte en nombre de patients, et le projet est construit pour ça.

## 7. Les incidents (une histoire commune, à raconter de la même façon)

1. **Ingestion, 8 lectures NIfTI simultanées** : un worker Python est tué faute de mémoire →
   `PARALLELISME_NIFTI` (4 puis 2) et lecture des volumes par tranches.
2. **Features avec un driver à 6 Go puis 4 Go** : la RAM libre tombe à 0,03 Go. Windows agrandit
   son fichier d'échange jusqu'à 27,6 Go et le disque se remplit (« Espace insuffisant sur le
   disque ») → driver à 2 Go, contrôle des ressources au démarrage, nettoyage de `spark_tmp`.
3. **Un autre programme occupe la RAM pendant nos calculs** → fil de surveillance toutes les 5 s :
   sous 1 Go de RAM ou 8 Go de disque, il annule les jobs, arrête la session, et le script sort
   avec le code 2. `run_all.py --relances` relance l'étape, et des points de reprise évitent de
   tout recommencer.
4. **RandomForest : OutOfMemoryError** → `maxMemoryInMB=64` au lieu de 256 (8 tâches × 256 Mo = tout le tas de 2 Go).
5. **Streaming** : modèle enregistré sous `__main__.Ecreteur` (non rechargeable), décalage d'une
   heure (fuseau). Les deux sont corrigés.

Leçon : surveiller la machine (RAM, disque) et pas seulement l'interface Spark. Un job qui
« passe » en faisant gonfler le fichier d'échange n'est pas sain.

## 8. Les fuites de données (question piège certaine, même réponse pour tous)

| Risque | Ce que nous faisons |
|---|---|
| Blocs voisins du même patient dans le train et le test | Découpage **par patient** (27 / 13), plis de CV **par patient** (`foldCol`) |
| Sous-échantillonnage qui déforme le test | Fait **après** le découpage, **sur le train seulement** ; le test garde 1,55 % de lésion |
| Normalisation qui utilise des infos du test | z-score **par patient**, avec ses propres blocs, sans le label |
| Choix du seuil sur le test | Seuil réglé sur des **prédictions hors pli** du train |
| Choix du modèle sur le test | Meilleure **AUC PR de CV** (RF), même si GBT est un peu meilleur sur le test |
| Patients du streaming | Sujets **hors des 40** : jamais vus par le modèle |
| **Point faible connu** | À l'ingestion, un bloc hors cerveau est gardé **s'il contient de la lésion**. La règle utilise donc le masque. Mesuré : **1 589 blocs** sur 7,9 M sont gardés pour cette seule raison, dont **638 étiquetés lésion (0,4 % des blocs de lésion)**. Effet faible : l'importance de `frac_cerveau` vaut 0,004 dans la forêt. Dans un vrai déploiement sans masque, il faudrait garder les blocs sur le seul critère du cerveau. |

## 9. Conseils pour l'oral

- Partir du pipeline (section 2), puis entrer dans le code. Toujours dire **quoi**, **pourquoi**,
  et **le chiffre mesuré**.
- Sur une question hors de sa partie : donner la réponse courte de ce fichier, puis passer la main.
- Ne jamais inventer un chiffre : « nous ne l'avons pas mesuré, voici comment on le mesurerait »
  est une bonne réponse.
