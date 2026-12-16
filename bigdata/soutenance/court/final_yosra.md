# Dossier de soutenance : Yosra

Projet : segmentation des lésions d'AVC avec Spark (jeu ATLAS v3). Groupe : Fayfa, Yosra, Anas.  
Ma partie : features, découpage par patient, Spark ML, techniques Spark avancées (et leurs tests). Ordre de passage : Fayfa, puis **Yosra**, puis Anas. Temps : **environ 4 min**.

<div class="pitch">

**Mon fil en 4 minutes**

1. `features.py` : 13 features par bloc (z-score par patient, voisinage par fenêtres, positions, asymétrie gauche-droite), découpage **par patient** 27 / 13, sous-échantillonnage du train à 3 sains pour 1 lésion.
2. `modelisation.py` (**le cœur**) : pipeline Ecreteur → VectorAssembler → StandardScaler → LR / RF / GBT, validation croisée par patient, seuil réglé hors pli. **RF retenu, Dice 0,402.**
3. `avance.py` : quatre techniques Spark mesurées (broadcast, AQE, élagage, UDF), même résultat, plan et temps médian.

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

### `src/features.py` : les features (fichier central)

**Ce que fait le fichier.** Il part de la table de blocs de Fayfa, calcule 13 features sur la grille complète, découpe les patients en train / test, puis rééquilibre le train seulement. Résultat : train 471 152 blocs (25 % de lésion), test 2 701 404 blocs (1,55 %, non modifié).

| Fonction | Rôle |
|---|---|
| `normaliser` | z-score de l'intensité avec la moyenne et l'écart-type **de son patient** (statistiques jointes en broadcast) |
| `voisinage_fenetres` | moyenne, écart-type et contraste des voisins à distance 1 et 2 : 3 fenêtres `rangeBetween`, une par axe |
| `ajouter_positions` | position relative du bloc dans le cerveau (0 à 1), en tenant compte de l'orientation |
| `ajouter_symetrie` | compare chaque bloc à son miroir dans l'autre hémisphère (auto-jointure sort-merge) |
| `features_en_cache` | met le voisinage en cache pendant le calcul : 45,6 s → 36,6 s |
| `decouper_patients` | train 70 % / test 30 % par patient, stratifié par taille de lésion, 3 plis de CV par patient |
| `sous_echantillonner` | `sampleBy` : tous les blocs de lésion, une fraction des sains (f = 0,069) |

Alternatives écartées mais mesurées : `voisinage_explode` (60 s contre 27,8 s) et `voisinage_six_jointures` (7 shuffles). Les trois donnent exactement le même résultat (testé).

**Questions probables**
- *Pourquoi un z-score par patient ?* L'intensité médiane varie ×58 entre patients ; le rapport de dispersion passe de 1,75 à 0,06.
- *Pourquoi `rangeBetween` et pas `rowsBetween` ?* Il porte sur la valeur de la coordonnée : si le bloc x+1 manque, `rowsBetween` prendrait x+2.
- *Pourquoi l'asymétrie ?* Un AVC touche en général un seul hémisphère. `asym_moy6` est la feature n° 1 de la forêt (0,30).
- *Pourquoi découper par patient ?* Des blocs voisins se ressemblent : les mettre des deux côtés serait une fuite.
- *Pourquoi rééquilibrer, et seulement le train ?* À 2 % de lésion, dire toujours « sain » donne 98 % de réussite. Le test garde la vraie proportion.
- *Pourquoi les features avant le sous-échantillonnage ?* Sinon un bloc perdrait des voisins réels, et ses features changeraient entre entraînement et prédiction.

### `src/modelisation.py` : les modèles Spark ML (fichier central)

**Ce que fait le fichier.** Il compare trois classifieurs dans un même pipeline, avec une validation croisée par patient, règle le seuil de décision sur des prédictions hors pli, évalue sur le test et sauvegarde le meilleur modèle pour le streaming.

| Fonction | Rôle |
|---|---|
| `Ecreteur` | Transformer maison : borne les z-scores dans [−5, 5] ; fait partie du modèle sauvegardé |
| `construire_pipeline` | Ecreteur → VectorAssembler (13 colonnes) → StandardScaler → classifieur |
| `classifieurs` | LR (6 combinaisons), RF (4), GBT (4) |
| `entrainer` | `CrossValidator` avec `foldCol` (plis par patient), métrique AUC PR |
| `seuil_hors_pli` + `meilleur_seuil_dice` | seuil qui maximise le Dice sur des prédictions hors pli : **0,701** pour RF |
| `evaluer` | Dice global, Dice moyen par patient, AUC ROC et AUC PR sur le test |
| `sauver_reprise` / `charger_reprise` | point de reprise par modèle (le calcul a été arrêté plus de 30 fois la nuit) |

**Résultats (test)** : RF Dice 0,402 (moyen par patient 0,233), AUC ROC 0,907, AUC PR 0,358 ; LR 0,313 ; GBT 0,406.

**Questions probables**
- *GBT a un meilleur Dice. Pourquoi garder RF ?* Le choix se fait sur la CV (AUC PR 0,785 contre 0,774), jamais sur le test. L'écart sur le test est minime.
- *Pourquoi `foldCol` ?* Sinon les plis sont tirés bloc par bloc : même patient des deux côtés, score trop optimiste.
- *Le seuil 0,701 a-t-il été réglé sur le test ?* Non, sur des prédictions hors pli du train. Gain : Dice 0,316 (seuil 0,5) → 0,402.
- *Pourquoi l'AUC PR ?* Avec une classe rare, l'AUC ROC reste haute (0,907) malgré beaucoup de faux positifs ; l'AUC PR (0,358) le montre.
- *Pourquoi un Transformer maison ?* Il est sauvegardé dans le pipeline : le streaming le réapplique tout seul.
- *Un Dice de 0,40, c'est bien ?* Modeste mais attendu avec des features locales : bon sur les grosses lésions (0,77), mauvais sur les petites.

### `src/avance.py` : techniques Spark mesurées (résumé)

**Ce que fait le fichier.** Pour chaque technique, il exécute deux ou trois variantes d'une même requête à tour de rôle (3 fois, médiane), vérifie qu'elles donnent le même résultat (`memes_resultats`), compte les tâches (`nombre_taches`) et enregistre le plan dans `reports/plans/`. Fonctions clés : `mesurer` (la méthode), `exp_jointure`, `exp_aqe`, `exp_elagage`, `exp_udf`.

| Expérience | Résultat |
|---|---|
| Broadcast contre sort-merge (7,9 M × 40 lignes) | **1,14 s, 18 tâches, aucun tri** contre 2,99 s, 50 tâches, 3 Exchange, 2 Sort |
| AQE avec 200 partitions de shuffle | **27 tâches, 1,31 s** contre 408 tâches, 6,30 s sans AQE |
| Élagage de partitions (`patient_id`) | **3 tâches** (`PartitionFilters`) contre 17 |
| `log1p` : native / Pandas UDF / UDF Python | **0,34 s** / 9,64 s / 12,42 s |

**Questions probables**
- *Vos mesures sont-elles fiables ?* Médiane de 3, variantes à tour de rôle (sinon la JVM chaude favorise la seconde), même résultat vérifié. Limite : 3 répétitions seulement.
- *Pourquoi désactiver deux seuils pour forcer le sort-merge ?* Sinon AQE repasse en broadcast pendant l'exécution.
- *Pourquoi la fonction native est-elle 28 fois plus rapide ?* Elle reste dans la JVM, en code généré ; une UDF envoie les données à Python et retour.
- *Utilisez-vous ces techniques dans le pipeline ?* Oui : broadcast des petites tables, AQE activé, partitionnement par patient, pas d'UDF sauf pour lire les NIfTI.

### Notebook et tests (en une phrase)

- **Notebook, cellules 8 à 16** : bilan du découpage, tableau des 3 modèles et figures 06-07, segmentation en direct de 4 patients de test (Dice 0,00 / 0,00 / 0,14 / 0,77 : la limite sur les petites lésions se voit), rapport de `avance.py`.
- **`test_features.py`** : les trois méthodes de voisinage = calcul numpy direct ; 3 shuffles pour les fenêtres ; même résultat avec et sans cache.
- **`test_modelisation.py`** : Ecreteur (borne, sauvegarde, rechargement), Dice = F1, CV par patient sur données synthétiques, reprise.

## 3. Nettoyage des données (en bref)

| Règle | Où | Chiffre |
|---|---|---|
| Statistiques calculées sur le cerveau seulement | `features.py` | 1 589 blocs de bord écartés de μ et σ |
| Z-score par patient | `features.py` | dispersion entre patients 1,75 → 0,06 |
| Bords : voisins manquants comptés (`n_voisins`) | `features.py` | 619 041 blocs avec < 6 voisins, 6 sans voisin |
| Symétrique absent → asymétrie 0 | `features.py` | 307 750 blocs (3,9 %) |
| Contrôle des nuls et NaN (arrêt si un seul) | `features.py` | 0 sur 13 × 7,9 M valeurs |
| Rééquilibrage du train seulement | `features.py` | 5 229 785 → 471 152 blocs ; test intact à 1,55 % |
| Écrêtage [−5, 5] (Ecreteur) | `modelisation.py` | 112 valeurs dans 91 blocs |
| Standardisation apprise sur le train seulement | `modelisation.py` | dans le pipeline |
| Même résultat vérifié avant de comparer des temps | `avance.py` | toutes les variantes identiques |

<div class="saut"></div>

## 4. Questions de cours : transformations, jointures, cache, Spark ML, AQE et UDF

- **Transformation étroite ou large ?** Étroite : une partition d'entrée par partition de sortie (`filter`, `select`). Large : il faut un shuffle (`groupBy`, jointure, fenêtre). *Chez nous :* dans `normaliser`, `filter` étroit, `groupBy("patient_id")` large.
- **Shuffle ?** Redistribution des lignes par hash de clé, via disque et réseau : l'opération la plus chère (`Exchange` dans le plan). *Chez nous :* 3 Exchange pour les fenêtres.
- **Fonction de fenêtre ?** Calcul sur des lignes liées, sans les regrouper : `partitionBy`, `orderBy`, cadre `rowsBetween` ou `rangeBetween`. *Chez nous :* `voisinage_fenetres`.
- **Jointure broadcast ?** La petite table est copiée vers chaque exécuteur, la grande ne bouge pas (seuil auto 10 Mo, ou `F.broadcast`). *Chez nous :* statistiques de 40 lignes ; 1,14 s contre 2,99 s.
- **Jointure sort-merge ?** Pour deux grandes tables : shuffle et tri des deux côtés, puis fusion. *Chez nous :* la symétrie, 7,9 M lignes de chaque côté.
- **cache() ou persist() ?** `cache()` = `persist()` au niveau par défaut ; les deux sont paresseux ; `unpersist()` libère. Utile seulement si un résultat est relu. *Chez nous :* voisinage en cache, 45,6 → 36,6 s.
- **Niveaux de stockage ?** `MEMORY_ONLY`, `MEMORY_AND_DISK` (le surplus va sur disque), `DISK_ONLY`, versions `_2` répliquées, `OFF_HEAP`. *Chez nous :* `MEMORY_AND_DISK`.
- **Où est le cache ?** Dans la mémoire des exécuteurs (BlockManager, zone stockage de la mémoire unifiée) et sur leur disque local. *Chez nous :* tas de 2 Go et `data/spark_tmp`.
- **Transformer ou Estimator ?** Transformer : `transform`. Estimator : `fit` → un modèle (qui est un Transformer). *Chez nous :* Ecreteur, VectorAssembler / StandardScaler, RandomForestClassifier.
- **Pipeline ?** Enchaîne préparation et modèle ; se sauve et se recharge d'un bloc : mêmes étapes en production. *Chez nous :* rechargé par le streaming.
- **CrossValidator ?** Pour chaque combinaison et chaque pli : entraînement sur les autres plis, évaluation ; garde la meilleure moyenne puis réentraîne sur tout le train. *Chez nous :* 3 plis par patient, RF 12 entraînements.
- **Régression logistique ?** Somme pondérée des features dans une sigmoïde ; régularisation L1/L2. Frontière linéaire. *Chez nous :* Dice 0,313.
- **Forêt aléatoire ?** Beaucoup d'arbres indépendants, échantillons et features tirés au hasard, vote moyen. *Chez nous :* 100 arbres, profondeur 12, Dice 0,402.
- **Gradient boosting ?** Arbres ajoutés un par un, chacun corrige les erreurs des précédents ; séquentiel. *Chez nous :* Dice 0,406, non retenu (choix sur la CV).
- **Déséquilibre des classes ?** Sous-échantillonner, pondérer, régler le seuil, utiliser AUC PR / F1 / Dice. *Chez nous :* les trois, sur le train seulement.
- **Précision, rappel, F1, Dice ?** Précision = VP/(VP+FP), rappel = VP/(VP+FN), Dice = 2VP/(2VP+FP+FN) = F1 sur des blocs. *Chez nous :* 0,357 / 0,459 / 0,402.
- **AUC ROC ou AUC PR ?** Avec beaucoup de négatifs, l'AUC ROC paraît bonne ; l'AUC PR montre les faux positifs. *Chez nous :* 0,907 contre 0,358 (hasard à 0,0155).
- **Fuite de données ?** Une information du test qui sert à l'entraînement. *Chez nous :* découpage, plis et seuil par patient, sous-échantillonnage après découpage, choix sur la CV.
- **AQE ?** Spark réoptimise le plan pendant l'exécution avec les vraies tailles : fusionne les petites partitions, passe en broadcast, découpe le skew. *Chez nous :* 27 tâches contre 408.
- **UDF Python ou Pandas UDF ?** UDF Python : une ligne à la fois (pickle). Pandas UDF : lots en colonnes (Arrow), bien moins cher. Les deux sont opaques pour Catalyst : préférer une fonction native. *Chez nous :* 0,34 s / 9,64 s / 12,42 s.
