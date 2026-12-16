# Dossier de soutenance : Yosra

Projet : segmentation des lésions d'AVC avec Spark (jeu ATLAS v3). Groupe : Fayfa, Yosra, Anas.  
Ma partie : features, découpage par patient, Spark ML, techniques Spark avancées (et leurs tests). Ordre de passage : Fayfa, puis Yosra, puis Anas.

<a id="sommaire"></a>

## Table des matières

<div class="toc">

- [1. Résumé commun : architecture et chiffres clés](#resume)
- [2. Cellule par cellule, dans l'ordre du pipeline (51 cellules)](#cellules)
    - [Étape 5 : les features (`src/features.py`)](#g1)
        - [2.1. Liste des features et ordre des opérations](#c1)
        - [2.2. Fonction `est_cerveau`](#c2)
        - [2.3. Fonction `normaliser`](#c3)
        - [2.4. Fonction `voisinage_fenetres`](#c4)
        - [2.5. Fonction `voisinage_explode` (alternative écartée)](#c5)
        - [2.6. Fonction `voisinage_six_jointures` (alternative écartée)](#c6)
        - [2.7. Fonction `_finaliser_voisinage`](#c7)
        - [2.8. Fonctions `_coord` et `reperes_patients`](#c8)
        - [2.9. Fonction `ajouter_positions`](#c9)
        - [2.10. Fonction `ajouter_symetrie`](#c10)
        - [2.11. Fonctions `calculer_voisinage`, `completer_features` et `construire_features`](#c11)
        - [2.12. Fonction `features_en_cache`](#c12)
        - [2.13. Fonctions `classe_volume` et `decouper_patients`](#c13)
        - [2.14. Fonction `sous_echantillonner`](#c14)
        - [2.15. Fonctions `plan_physique`, `_sans_sous_plans_caches` et `compter_operateurs`](#c15)
        - [2.16. Fonction `comparer_voisinage`](#c16)
        - [2.17. Fonction `main` : calcul et contrôle des features](#c17)
        - [2.18. Fonction `main` : découpage, sous-échantillonnage et bilans](#c18)
        - [2.19. Notebook, cellules 8 et 9 : le bilan du découpage](#c19)
    - [Étape 6 : les modèles Spark ML (`src/modelisation.py`)](#g2)
        - [2.20. Constantes `COLONNES_A_ECRETER` et `MODELE_DIR`](#c20)
        - [2.21. Classe `Ecreteur`](#c21)
        - [2.22. Fonction `classifieurs`](#c22)
        - [2.23. Fonction `construire_pipeline`](#c23)
        - [2.24. Fonction `evaluateur`](#c24)
        - [2.25. Fonction `entrainer`](#c25)
        - [2.26. Fonction `histogramme_probas`](#c26)
        - [2.27. Fonction `meilleur_seuil_dice`](#c27)
        - [2.28. Fonction `seuil_hors_pli`](#c28)
        - [2.29. Fonctions `params_choisis`, `seuil_corrige`, `avec_probabilite` et `scores_seuil`](#c29)
        - [2.30. Fonction `evaluer`](#c30)
        - [2.31. Fonction `importances`](#c31)
        - [2.32. Fonctions `fig_comparaison` et `fig_importances`](#c32)
        - [2.33. Fonctions `sauver_reprise` et `charger_reprise`](#c33)
        - [2.34. Fonction `main` : préparation et validation croisée](#c34)
        - [2.35. Fonction `main` : choix, sauvegarde et rapports](#c35)
        - [2.36. Point d'entrée du module](#c36)
        - [2.37. Notebook, cellules 10 à 12 : les résultats des modèles](#c37)
        - [2.38. Notebook, cellules 13 et 14 : segmentation de 4 patients de test](#c38)
    - [Étape 7 : techniques Spark mesurées (`src/avance.py`)](#g3)
        - [2.39. Fonction `mesurer`](#c39)
        - [2.40. Fonction `nombre_taches`](#c40)
        - [2.41. Fonction `memes_resultats`](#c41)
        - [2.42. Fonction `bilan`](#c42)
        - [2.43. Fonction `exp_jointure` : broadcast contre sort-merge](#c43)
        - [2.44. Fonction `exp_aqe`](#c44)
        - [2.45. Fonction `exp_elagage`](#c45)
        - [2.46. Fonctions `_log1p_pandas`, `_log1p_python` et `exp_udf`](#c46)
        - [2.47. Fonction `rappel_fenetres`](#c47)
        - [2.48. Fonctions `ecrire_markdown` et `main` de `avance.py`](#c48)
        - [2.49. Notebook, cellules 15 et 16 : Spark avancé](#c49)
    - [Tests de ma partie](#g4)
        - [2.50. `tests/test_features.py`](#c50)
        - [2.51. `tests/test_modelisation.py`](#c51)
- [3. Nettoyage des données de ma partie](#nettoyage)
- [4. Questions de cours : transformations, jointures, cache, Spark ML, AQE et UDF (20 questions)](#cours)
    - [4.1. Transformation étroite ou large ?](#q1)
    - [4.2. Qu'est-ce qu'un shuffle, et pourquoi coûte-t-il cher ?](#q2)
    - [4.3. Qu'est-ce qu'une fonction de fenêtre ?](#q3)
    - [4.4. Comment fonctionne une jointure broadcast ?](#q4)
    - [4.5. Comment fonctionne une jointure sort-merge ?](#q5)
    - [4.6. cache() ou persist() ?](#q6)
    - [4.7. Quels sont les niveaux de stockage du cache ?](#q7)
    - [4.8. Où sont stockées les données mises en cache ?](#q8)
    - [4.9. Transformer, Estimator : quelle différence ?](#q9)
    - [4.10. À quoi sert un Pipeline ?](#q10)
    - [4.11. Comment fonctionne CrossValidator ?](#q11)
    - [4.12. Comment fonctionne la régression logistique ?](#q12)
    - [4.13. Comment fonctionne une forêt aléatoire (RF) ?](#q13)
    - [4.14. Comment fonctionne le gradient boosting (GBT) ?](#q14)
    - [4.15. Comment gérer le déséquilibre des classes ?](#q15)
    - [4.16. Précision, rappel, F1 et Dice : que mesurent-ils ?](#q16)
    - [4.17. AUC ROC ou AUC PR ?](#q17)
    - [4.18. Qu'est-ce qu'une fuite de données ?](#q18)
    - [4.19. Qu'est-ce qu'AQE (Adaptive Query Execution) ?](#q19)
    - [4.20. UDF Python ou Pandas UDF ?](#q20)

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

### Étape 5 : les features (`src/features.py`)

<a id="c1"></a>

#### 2.1. Liste des features et ordre des opérations
- **Ce qu'elle fait :** fixe les 13 features du modèle, et l'ordre : features sur la grille complète, puis découpage par patient, puis sous-échantillonnage du train.
- **Ce qui le fait :** la liste `COLONNES_FEATURES` (int_norm, moy6, std6, contraste6, moy_r2, contraste_r2, n_voisins, asym, asym_moy6, pos_lateral, pos_ap, pos_is, frac_cerveau) et le texte d'en-tête du module, dans `src/features.py` (lignes 1-47).
- **Questions possibles :**
  - *Pourquoi calculer les features avant de sous-échantillonner ?* Sinon un bloc perdrait des voisins qui existent dans la réalité, et ses features ne seraient pas les mêmes à l'entraînement et en prédiction.
  - *Pourquoi une seule liste ?* Elle sert aussi au `VectorAssembler` : une seule source de vérité, pas de risque d'oublier une colonne.

<a id="c2"></a>

#### 2.2. Fonction `est_cerveau`
- **Ce qu'elle fait :** désigne les blocs de vrai cerveau : au moins à moitié dans le cerveau, avec une intensité positive.
- **Ce qui le fait :** la fonction `est_cerveau`, qui renvoie une condition Spark (`F.col`), dans `src/features.py` (lignes 51-52).
- **Questions possibles :**
  - *Pourquoi exclure les blocs de bord des statistiques ?* À moitié vides, ils tireraient la moyenne vers le bas. 1 589 blocs sont écartés du calcul, mais reçoivent quand même leur valeur normalisée.

<a id="c3"></a>

#### 2.3. Fonction `normaliser`
- **Ce qu'elle fait :** calcule le z-score de l'intensité de chaque bloc avec la moyenne et l'écart-type de son propre patient.
- **Ce qui le fait :** la fonction `normaliser`, avec `filter(est_cerveau())`, `groupBy("patient_id").agg(avg, stddev)` et une jointure `F.broadcast(stats)`, dans `src/features.py` (lignes 55-62).
- **Questions possibles :**
  - *Pourquoi par patient et pas globalement ?* L'intensité médiane varie d'un facteur 58 entre patients. Le rapport de dispersion passe de 1,75 à 0,06 avec le z-score par patient ; une normalisation globale ne corrigerait pas ces écarts.
  - *Pourquoi un broadcast ?* Les statistiques n'ont que 40 lignes : elles sont copiées dans chaque tâche, sans déplacer la grande table.
  - *Est-ce une fuite ?* Non : on n'utilise que l'intensité du patient lui-même, jamais le label ni les autres patients.

<a id="c4"></a>

#### 2.4. Fonction `voisinage_fenetres`
- **Ce qu'elle fait :** pour chaque bloc, calcule la somme, le nombre et la somme des carrés de ses voisins, à distance 1 et 2, sur les trois axes.
- **Ce qui le fait :** la fonction `voisinage_fenetres`, avec `Window.partitionBy("patient_id", deux autres axes).orderBy(axe).rangeBetween(-r, r)` et `F.sum` / `F.count` `.over(w)`, toutes les fenêtres dans un seul `select`, dans `src/features.py` (lignes 66-98).
- **Questions possibles :**
  - *Pourquoi `rangeBetween` et pas `rowsBetween` ?* `rangeBetween` porte sur la valeur de la coordonnée. Si le bloc x+1 manque, `rowsBetween` prendrait x+2 à sa place, ce qui serait faux.
  - *Pourquoi tout dans un seul `select` ?* Spark regroupe les fenêtres qui ont le même partitionnement : 3 Window et 3 shuffles au lieu de 6 (vérifié par un test).
  - *Comment obtient-on les 6 voisins avec 3 fenêtres ?* Somme des trois fenêtres moins 3 fois la valeur du bloc, car le bloc est compté une fois par axe.

<a id="c5"></a>

#### 2.5. Fonction `voisinage_explode` (alternative écartée)
- **Ce qu'elle fait :** autre façon de trouver les voisins : chaque bloc « envoie » sa valeur à ses voisins, puis on regroupe par coordonnée et on joint à la table.
- **Ce qui le fait :** la fonction `voisinage_explode`, avec `F.explode`, `groupBy` et une jointure, dans `src/features.py` (lignes 101-122).
- **Questions possibles :**
  - *Pourquoi ne pas l'avoir gardée ?* Sur 40 patients, les fenêtres sont deux fois plus rapides (27,8 s contre 60 s) : explode fait passer 12 lignes par bloc dans le shuffle, environ 95 millions de lignes.
  - *Pourquoi la garder dans le code ?* Pour la comparaison mesurée et pour le test : les trois méthodes doivent donner exactement le même résultat.

<a id="c6"></a>

#### 2.6. Fonction `voisinage_six_jointures` (alternative écartée)
- **Ce qu'elle fait :** troisième façon : six jointures gauches de la table avec elle-même, sur les coordonnées décalées de ±1.
- **Ce qui le fait :** la fonction `voisinage_six_jointures`, avec six `join(…, "left")`, dans `src/features.py` (lignes 125-138).
- **Questions possibles :**
  - *Pourquoi est-ce la plus lente ?* 7 shuffles et 6 tris de la table entière : 13,5 s sur 10 patients, contre 6,9 s pour les fenêtres.

<a id="c7"></a>

#### 2.7. Fonction `_finaliser_voisinage`
- **Ce qu'elle fait :** transforme les sommes en moyenne, écart-type et contraste ; un bloc sans voisin prend sa propre valeur.
- **Ce qui le fait :** la fonction `_finaliser_voisinage`, avec `F.when`, `F.greatest` et `F.sqrt`, dans `src/features.py` (lignes 141-155).
- **Questions possibles :**
  - *Pourquoi `greatest(variance, 0)` avant la racine ?* En flottant, une variance peut être très légèrement négative : la racine donnerait NaN.
  - *Combien de blocs ont moins de 6 voisins ?* 619 041 (7,8 %), et 6 n'en ont aucun : ils gardent leur propre valeur, sans division par zéro.

<a id="c8"></a>

#### 2.8. Fonctions `_coord` et `reperes_patients`
- **Ce qu'elle fait :** pour chaque patient, trouve le plan médian (le milieu gauche-droite du cerveau) et l'étendue du cerveau sur chaque axe.
- **Ce qui le fait :** `_coord` (choisit x, y ou z selon l'orientation) et `reperes_patients` (`groupBy("patient_id")` avec moyenne, min et max), dans `src/features.py` (lignes 159-173).
- **Questions possibles :**
  - *Pourquoi tenir compte de l'orientation ?* Les centres n'enregistrent pas les volumes dans le même sens (RAS ou LAS) : l'axe gauche-droite n'est pas toujours x.
  - *Combien de lignes ?* 40, une par patient : elles seront jointes en broadcast.

<a id="c9"></a>

#### 2.9. Fonction `ajouter_positions`
- **Ce qu'elle fait :** donne à chaque bloc sa position relative dans le cerveau, entre 0 et 1 : latérale, avant-arrière, bas-haut.
- **Ce qui le fait :** la fonction `ajouter_positions`, avec une jointure `F.broadcast` des repères et des `withColumn`, dans `src/features.py` (lignes 176-187).
- **Questions possibles :**
  - *Pourquoi des positions relatives ?* Les cerveaux n'ont pas la même taille : 0 à 1 rend les patients comparables.
  - *Que vaut `pos_lateral` ?* 0 sur le plan médian, 1 au bord. Si un axe est inversé, on prend 1 − p pour que « avant » et « haut » aient le même sens pour tous.

<a id="c10"></a>

#### 2.10. Fonction `ajouter_symetrie`
- **Ce qu'elle fait :** compare chaque bloc avec son bloc miroir dans l'autre hémisphère.
- **Ce qui le fait :** la fonction `ajouter_symetrie`, avec une auto-jointure gauche sur les coordonnées miroir et `F.coalesce(…, 0)`, dans `src/features.py` (lignes 190-208).
- **Questions possibles :**
  - *Pourquoi l'asymétrie ?* Un AVC touche le plus souvent un seul hémisphère. Mesuré : asym moyen −1,1 pour la lésion contre 0,02 pour le sain. `asym_moy6` est la feature la plus importante de la forêt (0,30).
  - *Quel type de jointure dans le plan ?* Un SortMergeJoin, le seul du plan des features : deux grandes tables, donc shuffle et tri des deux côtés.
  - *Et si le miroir n'existe pas ?* L'asymétrie vaut 0 (307 750 blocs, 3,9 %), au lieu d'une valeur nulle que le modèle ne saurait pas traiter.

<a id="c11"></a>

#### 2.11. Fonctions `calculer_voisinage`, `completer_features` et `construire_features`
- **Ce qu'elle fait :** enchaînent les étapes : normalisation et voisinage d'un côté, positions et symétrie de l'autre, puis les colonnes finales.
- **Ce qui le fait :** `calculer_voisinage` (méthode choisie par `VOISINAGE_METHODE` de la configuration, « fenetres » par défaut), `completer_features` et `construire_features` (version sans cache), dans `src/features.py` (lignes 211-229).
- **Questions possibles :**
  - *Pourquoi couper en deux fonctions ?* Pour pouvoir mettre en cache le résultat du voisinage entre les deux.

<a id="c12"></a>

#### 2.12. Fonction `features_en_cache`
- **Ce qu'elle fait :** calcule les features avec le voisinage en cache pendant un bloc `with`, puis libère le cache à la sortie.
- **Ce qui le fait :** le gestionnaire de contexte `features_en_cache`, avec `persist(StorageLevel.MEMORY_AND_DISK)` et `unpersist()`, dans `src/features.py` (lignes 232-245).
- **Questions possibles :**
  - *Les voisins étaient-ils calculés deux fois ?* Oui, vérifié sur le plan exécuté : les deux branches de l'auto-jointure refaisaient leurs 3 Window, soit 6. Avec le cache, 3 Window calculées une seule fois.
  - *Quel gain ?* Sur les 40 patients : 45,6 s → 36,6 s en médiane, pour un résultat identique.
  - *Pourquoi `MEMORY_AND_DISK` ?* Le voisinage ne tient pas toujours en mémoire avec 2 Go : il déborde sur disque au lieu d'être recalculé.

<a id="c13"></a>

#### 2.13. Fonctions `classe_volume` et `decouper_patients`
- **Ce qu'elle fait :** répartit les patients entre train (70 %) et test (30 %) dans chaque classe de volume de lésion, et donne aux patients du train un pli de validation croisée.
- **Ce qui le fait :** `classe_volume` (`np.digitize` avec les bornes 1, 10, 50 mL) et `decouper_patients` (pandas, permutation `default_rng(42)`), dans `src/features.py` (lignes 249-272).
- **Questions possibles :**
  - *Pourquoi découper par patient et pas par bloc ?* Des blocs voisins d'un même patient se ressemblent presque : les mettre des deux côtés serait une fuite.
  - *Pourquoi stratifier ?* Avec 40 patients, un tirage simple pourrait mettre toutes les grosses lésions du même côté.
  - *Résultat ?* 27 patients en train (plis de 9, 9, 9) et 13 en test.

<a id="c14"></a>

#### 2.14. Fonction `sous_echantillonner`
- **Ce qu'elle fait :** garde tous les blocs de lésion du train et une fraction des blocs sains, pour viser 3 sains pour 1 lésion.
- **Ce qui le fait :** la fonction `sous_echantillonner`, avec `sampleBy("label", fractions, seed)`, dans `src/features.py` (lignes 275-280).
- **Questions possibles :**
  - *Pourquoi rééquilibrer ?* À 2,25 % de lésion, un modèle qui dit toujours « sain » a 97,75 % de réussite et n'apprend rien. Et le train est divisé par 11 : 5 229 785 → 471 152 blocs.
  - *Le test est-il rééquilibré ?* Non : il reste à 1,55 % de lésion, comme dans la réalité.
  - *Pourquoi le nombre obtenu n'est-il pas exact ?* `sampleBy` tire chaque ligne au hasard : on obtient un nombre proche de la cible.

<a id="c15"></a>

#### 2.15. Fonctions `plan_physique`, `_sans_sous_plans_caches` et `compter_operateurs`
- **Ce qu'elle fait :** récupère le plan physique d'un DataFrame en texte et compte ses opérateurs : Exchange, Sort, Window, jointures.
- **Ce qui le fait :** `plan_physique` (`explain(mode="formatted")`), `_sans_sous_plans_caches` et `compter_operateurs` (expressions régulières sur le texte), dans `src/features.py` (lignes 284-317).
- **Questions possibles :**
  - *Pourquoi ne compter que le plan final avec AQE ?* Après exécution, le texte contient le plan final et le plan initial : compter les deux donnerait le double (bug corrigé et testé).
  - *Pourquoi retirer les sous-plans en cache ?* Ils sont affichés sous chaque lecture du cache, mais ne sont calculés qu'une fois.

<a id="c16"></a>

#### 2.16. Fonction `comparer_voisinage`
- **Ce qu'elle fait :** mesure les méthodes de voisinage à tour de rôle et vérifie qu'elles donnent le même résultat.
- **Ce qui le fait :** la fonction `comparer_voisinage` (3 répétitions, médiane, `System.gc()` de la JVM entre deux mesures), dans `src/features.py` (lignes 320-365).
- **Questions possibles :**
  - *Pourquoi à tour de rôle ?* Si on mesurait A trois fois puis B trois fois, la JVM déjà chaude favoriserait B.
  - *Pourquoi appeler le GC ?* Pour que Spark supprime les fichiers de shuffle des mesures précédentes : leur accumulation avait rempli le disque.

<a id="c17"></a>

#### 2.17. Fonction `main` : calcul et contrôle des features
- **Ce qu'elle fait :** écrit le plan sans cache pour comparaison, calcule les features avec le cache, les écrit en Parquet, les relit, et vérifie qu'il n'y a aucune valeur manquante.
- **Ce qui le fait :** la fonction `main` : `features_en_cache`, `write.partitionBy("patient_id").parquet`, `spark.read.parquet`, puis `isNull()` et `isnan()` sur les 13 features, dans `src/features.py` (lignes 402-417).
- **Questions possibles :**
  - *Pourquoi écrire puis relire ?* Pour couper la lignée : la suite part du Parquet au lieu de recalculer les fenêtres.
  - *Pourquoi `isnan` en plus de `isNull` ?* `isNull` ne voit pas les NaN (par exemple 0/0 en flottant). Résultat : 0 valeur manquante.
  - *Combien de temps ?* Environ 93 s pour les 40 patients.

<a id="c18"></a>

#### 2.18. Fonction `main` : découpage, sous-échantillonnage et bilans
- **Ce qu'elle fait :** découpe les patients, joint le découpage aux features, sous-échantillonne le train, écrit train et test, puis les bilans et la fraction gardée.
- **Ce qui le fait :** `decouper_patients`, jointure `F.broadcast` du découpage, `sous_echantillonner`, `write.partitionBy`, `bilan_split.csv`, `echantillonnage.json` et `features_par_classe.csv`, dans `src/features.py` (lignes 419-460).
- **Questions possibles :**
  - *Pourquoi sauver la fraction f = 0,0690 ?* Elle sert ensuite au calcul du seuil corrigé dans la modélisation.
  - *Pourquoi les moyennes par classe sur le test ?* Le test a la distribution réelle : on y voit honnêtement quelles features séparent lésion et sain.

<a id="c19"></a>

#### 2.19. Notebook, cellules 8 et 9 : le bilan du découpage
- **Ce qu'elle fait :** affiche les trois jeux : train avant et après sous-échantillonnage, et test.
- **Ce qui le fait :** `pd.read_csv` sur `reports/bilan_split.csv`, dans `notebooks/demonstration.ipynb`.
- **Questions possibles :**
  - *Que montre le tableau ?* Train : 5 229 785 → 471 152 blocs, lésion 2,25 % → 24,96 %, avec les 117 606 blocs de lésion tous gardés. Test : 2 701 404 blocs, 1,55 % de lésion, non modifié.

<a id="g2"></a>

### Étape 6 : les modèles Spark ML (`src/modelisation.py`)

<a id="c20"></a>

#### 2.20. Constantes `COLONNES_A_ECRETER` et `MODELE_DIR`
- **Ce qu'elle fait :** liste les 8 features issues de z-scores, à borner, et l'endroit où le meilleur modèle est sauvé.
- **Ce qui le fait :** `COLONNES_A_ECRETER` et `MODELE_DIR`, dans `src/modelisation.py` (lignes 52-53).
- **Questions possibles :**
  - *Pourquoi pas les positions ?* Elles sont déjà entre 0 et 1, et `n_voisins` entre 0 et 6 : rien à borner.

<a id="c21"></a>

#### 2.21. Classe `Ecreteur`
- **Ce qu'elle fait :** Transformer Spark ML maison qui borne les features choisies entre −5 et +5.
- **Ce qui le fait :** la classe `Ecreteur` (`Transformer`, `Param`, `@keyword_only`, `DefaultParamsReadable` / `Writable`, `F.greatest` et `F.least`), dans `src/modelisation.py` (lignes 57-81).
- **Questions possibles :**
  - *Pourquoi écrêter ?* Quelques blocs (vaisseaux, bords) ont des z-scores extrêmes qui pèsent trop sur la régression logistique et la standardisation. 112 valeurs écrêtées sur 7,9 M blocs.
  - *Pourquoi un Transformer et pas une simple fonction ?* Il fait partie du pipeline sauvegardé : en streaming, le modèle rechargé l'applique tout seul.
  - *Quel bug a-t-on corrigé ?* Lancée par `python -m`, la classe était enregistrée sous `__main__.Ecreteur` et le streaming ne pouvait pas recharger le modèle. Le point d'entrée passe donc par `from src import modelisation`.

<a id="c22"></a>

#### 2.22. Fonction `classifieurs`
- **Ce qu'elle fait :** définit les trois modèles comparés et leur grille d'hyperparamètres.
- **Ce qui le fait :** la fonction `classifieurs`, avec `LogisticRegression`, `RandomForestClassifier`, `GBTClassifier` et `ParamGridBuilder`, dans `src/modelisation.py` (lignes 88-112).
- **Questions possibles :**
  - *Quelles grilles ?* LR : 6 combinaisons (regParam × elasticNetParam) ; RF : 4 (numTrees 50 / 100 × maxDepth 8 / 12) ; GBT : 4 (maxIter 30 / 60 × maxDepth 4 / 6).
  - *Pourquoi `maxMemoryInMB = 64` ?* Avec 256 (défaut) et 8 tâches en parallèle, la forêt remplissait le tas de 2 Go : `OutOfMemoryError` mesuré. Avec 64, plus d'erreur, même modèle.

<a id="c23"></a>

#### 2.23. Fonction `construire_pipeline`
- **Ce qu'elle fait :** enchaîne écrêtage, assemblage des 13 colonnes en un vecteur, standardisation et classifieur.
- **Ce qui le fait :** la fonction `construire_pipeline`, avec `Pipeline` : `Ecreteur` → `VectorAssembler` → `StandardScaler` → classifieur, dans `src/modelisation.py` (lignes 118-124).
- **Questions possibles :**
  - *Pourquoi standardiser, même pour les arbres ?* C'est indispensable pour la régression logistique (régularisation) et sans effet pour les arbres : un seul pipeline pour les trois modèles.
  - *Pourquoi tout dans le pipeline ?* La moyenne du scaler est apprise sur les plis d'entraînement seulement pendant la validation croisée : pas de fuite.

<a id="c24"></a>

#### 2.24. Fonction `evaluateur`
- **Ce qu'elle fait :** choisit la mesure qui classe les modèles pendant la validation croisée : l'aire sous la courbe précision-rappel.
- **Ce qui le fait :** la fonction `evaluateur`, avec `BinaryClassificationEvaluator(metricName="areaUnderPR")`, dans `src/modelisation.py` (lignes 127-129).
- **Questions possibles :**
  - *Pourquoi l'AUC PR et pas l'AUC ROC ?* Avec une classe rare, l'AUC ROC reste haute malgré beaucoup de faux positifs. Mesuré pour RF sur le test : AUC ROC 0,907 mais AUC PR 0,358.

<a id="c25"></a>

#### 2.25. Fonction `entrainer`
- **Ce qu'elle fait :** lance la validation croisée sur les plis par patient et renvoie le meilleur modèle, réentraîné sur tout le train.
- **Ce qui le fait :** la fonction `entrainer`, avec `CrossValidator(…, foldCol="fold", parallelism=1)` et `fit`, dans `src/modelisation.py` (lignes 132-144).
- **Questions possibles :**
  - *Pourquoi `foldCol` ?* Sans lui, Spark tire les plis bloc par bloc : des blocs voisins d'un même patient seraient à la fois en entraînement et en validation, et le score serait trop optimiste.
  - *Pourquoi `parallelism = 1` ?* Chaque entraînement occupe déjà les 8 cœurs, et le tas ne fait que 2 Go.
  - *Combien de temps ?* LR 269 s, RF 826 s, GBT 465 s.

<a id="c26"></a>

#### 2.26. Fonction `histogramme_probas`
- **Ce qu'elle fait :** range les probabilités prédites en 1 000 classes et compte les blocs par classe et par label, dans Spark.
- **Ce qui le fait :** la fonction `histogramme_probas`, avec `F.floor`, `F.least` et `groupBy(bin, "label").count()`, dans `src/modelisation.py` (lignes 151-155).
- **Questions possibles :**
  - *Pourquoi ne pas ramener toutes les probabilités ?* Il y en a des millions. Ici, au plus 2 000 lignes reviennent au driver.

<a id="c27"></a>

#### 2.27. Fonction `meilleur_seuil_dice`
- **Ce qu'elle fait :** à partir de l'histogramme, calcule le Dice pour les 1 000 seuils possibles et garde le meilleur.
- **Ce qui le fait :** la fonction `meilleur_seuil_dice` (pandas et numpy, sommes cumulées inversées), dans `src/modelisation.py` (lignes 158-175).
- **Questions possibles :**
  - *Comment calculer 1 000 seuils d'un coup ?* Avec des sommes cumulées en partant de la fin, on obtient vrais positifs, faux positifs et faux négatifs pour chaque seuil.
  - *En cas d'égalité ?* On garde le seuil le plus haut : moins de faux positifs.

<a id="c28"></a>

#### 2.28. Fonction `seuil_hors_pli`
- **Ce qu'elle fait :** pour chaque pli, entraîne sur les deux autres et prédit tous les blocs des patients du pli ; le seuil retenu maximise le Dice de ces prédictions.
- **Ce qui le fait :** la fonction `seuil_hors_pli`, avec `construire_pipeline`, `fit`, `transform`, `histogramme_probas` et `meilleur_seuil_dice`, dans `src/modelisation.py` (lignes 178-186).
- **Questions possibles :**
  - *Le seuil 0,701 a-t-il été réglé sur le test ?* Non : sur des prédictions hors pli du train. Le test ne sert qu'à la mesure finale.
  - *Pourquoi tous les blocs et pas le train rééquilibré ?* Pour régler le seuil sur la vraie proportion de lésion, comme en usage réel.
  - *Quel gain ?* Dice RF : 0,316 avec le seuil 0,5, 0,402 avec le seuil hors pli.

<a id="c29"></a>

#### 2.29. Fonctions `params_choisis`, `seuil_corrige`, `avec_probabilite` et `scores_seuil`
- **Ce qu'elle fait :** petits calculs : paramètres retenus par la validation croisée, seuil corrigé du sous-échantillonnage, probabilité de lésion, et précision, rappel, F1, Dice.
- **Ce qui le fait :** `params_choisis`, `seuil_corrige` (1 / (1 + f)), `avec_probabilite` (`vector_to_array("probability")[1]`) et `scores_seuil`, dans `src/modelisation.py` (lignes 189-211).
- **Questions possibles :**
  - *D'où vient le seuil corrigé 0,935 ?* Garder une fraction f des sains multiplie les cotes de la lésion par 1/f. Il suppose des probabilités bien calibrées.
  - *Pourquoi est-il mauvais pour RF ?* Les probabilités d'une forêt (moyenne de votes) ne sont pas calibrées : Dice 0,265, contre 0,402 hors pli.

<a id="c30"></a>

#### 2.30. Fonction `evaluer`
- **Ce qu'elle fait :** calcule, pour chaque seuil, les vrais et faux positifs et négatifs par patient de test, puis le Dice global, le Dice moyen par patient et les deux AUC.
- **Ce qui le fait :** la fonction `evaluer`, avec `cache()`, un seul `groupBy("patient_id")` et `BinaryClassificationEvaluator`, dans `src/modelisation.py` (lignes 214-246).
- **Questions possibles :**
  - *Dice global ou Dice moyen par patient ?* Le global est dominé par les grosses lésions ; la moyenne donne le même poids à chaque patient. RF : 0,40 contre 0,23.
  - *Le Dice est-il le F1 ?* Oui, sur des blocs le Dice est exactement le F1 de la classe lésion (testé).
  - *Pourquoi un cache ici ?* La même table de prédictions sert à trois calculs : comptes et deux AUC.

<a id="c31"></a>

#### 2.31. Fonction `importances`
- **Ce qu'elle fait :** donne l'importance de chaque feature : celle des arbres, ou la valeur absolue des coefficients pour la régression logistique.
- **Ce qui le fait :** la fonction `importances`, avec `featureImportances` ou `coefficients`, dans `src/modelisation.py` (lignes 249-257).
- **Questions possibles :**
  - *Quelles features comptent le plus ?* Pour RF : asym_moy6 0,300, asym 0,126, std6 0,116, pos_is 0,110, pos_lateral 0,101.

<a id="c32"></a>

#### 2.32. Fonctions `fig_comparaison` et `fig_importances`
- **Ce qu'elle fait :** dessinent les figures 06 (comparaison des modèles) et 07 (importance des features).
- **Ce qui le fait :** `fig_comparaison` et `fig_importances` (matplotlib), dans `src/modelisation.py` (lignes 261-297).
- **Questions possibles :**
  - *Que compare la figure 06 ?* Dice global, Dice moyen par patient, précision, rappel et AUC PR des trois modèles, au seuil hors pli.

<a id="c33"></a>

#### 2.33. Fonctions `sauver_reprise` et `charger_reprise`
- **Ce qu'elle fait :** après chaque modèle, sauvent son résultat avec une signature ; à la relance, un modèle déjà fait est repris au lieu d'être recalculé.
- **Ce qui le fait :** `sauver_reprise` et `charger_reprise` (`write().overwrite().save`, `PipelineModel.load`, fichier JSON de signature), dans `src/modelisation.py` (lignes 304-323).
- **Questions possibles :**
  - *Pourquoi un point de reprise ?* La surveillance a arrêté ce calcul plus de 30 fois pendant la nuit : la régression logistique n'a pas été refaite.
  - *Et si les données changent ?* La signature (grille, taille du train, plis, graine) diffère : le modèle est recalculé (testé).

<a id="c34"></a>

#### 2.34. Fonction `main` : préparation et validation croisée
- **Ce qu'elle fait :** relit train et test, prépare les blocs complets des patients du train pour le seuil hors pli, vérifie les plis, met le train en cache, puis traite chaque modèle.
- **Ce qui le fait :** la fonction `main`, avec `spark.read.parquet`, jointure `F.broadcast` des plis, `persist()`, puis `entrainer`, `seuil_hors_pli` et `evaluer` pour chaque modèle, dans `src/modelisation.py` (lignes 326-380).
- **Questions possibles :**
  - *Pourquoi mettre le train en cache ?* La validation croisée le relit des dizaines de fois.
  - *Pourquoi vérifier que les plis valent 0, 1, 2 ?* `foldCol` exige des numéros entiers qui se suivent ; une erreur de découpage serait sinon silencieuse.

<a id="c35"></a>

#### 2.35. Fonction `main` : choix, sauvegarde et rapports
- **Ce qu'elle fait :** choisit le meilleur modèle sur la validation croisée, le sauve, le recharge pour vérifier, écrit son seuil et ses chiffres, puis les tableaux et les figures.
- **Ce qui le fait :** `max` sur l'AUC PR de validation croisée, `write().overwrite().save`, `PipelineModel.load`, `meilleur_modele.json`, `resultats_modeles.csv`, dans `src/modelisation.py` (lignes 382-413).
- **Questions possibles :**
  - *GBT a un meilleur Dice de test. Pourquoi garder RF ?* Le choix se fait sur la validation croisée (AUC PR 0,7848 contre 0,7739). Choisir sur le test, ce serait régler le modèle avec lui. L'écart sur le test est de toute façon minime (0,406 contre 0,402).
  - *Pourquoi recharger le modèle juste après l'avoir sauvé ?* Pour être sûr que le streaming pourra le recharger, Transformer maison compris.

<a id="c36"></a>

#### 2.36. Point d'entrée du module
- **Ce qu'elle fait :** lance `main` en passant par le module importé, sous la protection de la surveillance.
- **Ce qui le fait :** `from src import modelisation` puis `config.lancer(modelisation.main)`, dans `src/modelisation.py` (lignes 416-420).
- **Questions possibles :**
  - *Pourquoi ce détour ?* Sans lui, l'Ecreteur est sauvé sous le nom `__main__.Ecreteur` et ne se recharge pas depuis un autre script.

<a id="c37"></a>

#### 2.37. Notebook, cellules 10 à 12 : les résultats des modèles
- **Ce qu'elle fait :** affiche le tableau des trois modèles au seuil hors pli, puis les figures 06 et 07.
- **Ce qui le fait :** `pd.read_csv` sur `reports/resultats_modeles.csv` et `display(Image(…))`, dans `notebooks/demonstration.ipynb`.
- **Questions possibles :**
  - *Pourquoi l'AUC PR vaut 0,78 en validation croisée et 0,36 sur le test ?* Elle dépend de la part de positifs : 25 % dans les plis rééquilibrés, 1,55 % dans le test. Le Dice hors pli (0,42) est proche du Dice de test (0,40) : pas de surapprentissage visible.
  - *Un Dice de 0,40, c'est bien ?* C'est modeste et attendu pour des features locales : bon sur les grosses lésions, mauvais sur les petites.

<a id="c38"></a>

#### 2.38. Notebook, cellules 13 et 14 : segmentation de 4 patients de test
- **Ce qu'elle fait :** recharge le modèle depuis le disque et segmente le premier patient de test de chaque classe de volume.
- **Ce qui le fait :** `PipelineModel.load`, `transform`, `avec_probabilite`, le seuil lu dans `meilleur_modele.json`, puis `groupBy("patient_id")` et `toPandas` (4 lignes), dans `notebooks/demonstration.ipynb`.
- **Questions possibles :**
  - *Quels résultats ?* Dice 0,000 / 0,000 / 0,136 / 0,771 pour les classes 0 à 3 : la limite sur les petites lésions se voit en direct.
  - *Pourquoi 4098 blocs prédits pour une lésion de 3 blocs ?* Ce sont des faux positifs : le modèle voit des zones suspectes ailleurs, et la vraie lésion est trop petite pour lui.

<a id="g3"></a>

### Étape 7 : techniques Spark mesurées (`src/avance.py`)

<a id="c39"></a>

#### 2.39. Fonction `mesurer`
- **Ce qu'elle fait :** exécute chaque variante d'une expérience à tour de rôle, 3 fois, et renvoie les durées, le résultat et le plan réellement exécuté.
- **Ce qui le fait :** la fonction `mesurer`, avec `spark.conf.set` / `unset`, `setJobGroup`, l'action `collect()`, `plan_physique` et `System.gc()` de la JVM, dans `src/avance.py` (lignes 35-66).
- **Questions possibles :**
  - *Vos mesures sont-elles fiables ?* Médiane de 3 mesures, variantes à tour de rôle, mêmes données, même résultat vérifié. Limites : 3 répétitions seulement, une machine chargée par d'autres programmes.
  - *Pourquoi à tour de rôle ?* Si on mesurait A trois fois puis B trois fois, la JVM chaude et le cache disque favoriseraient B.
  - *Pourquoi le plan après l'exécution ?* Avec AQE, c'est le plan final, celui qui a vraiment tourné.

<a id="c40"></a>

#### 2.40. Fonction `nombre_taches`
- **Ce qu'elle fait :** compte les tâches lancées par les jobs d'une mesure.
- **Ce qui le fait :** la fonction `nombre_taches`, avec `statusTracker()` (jobs du groupe, puis étapes, puis `numTasks`), dans `src/avance.py` (lignes 69-78).
- **Questions possibles :**
  - *Pourquoi compter les tâches ?* C'est la preuve la plus claire de l'effet d'AQE (27 tâches contre 408) et de l'élagage (3 contre 17).

<a id="c41"></a>

#### 2.41. Fonction `memes_resultats`
- **Ce qu'elle fait :** vérifie que deux variantes donnent le même résultat, avec une petite tolérance sur les nombres à virgule.
- **Ce qui le fait :** la fonction `memes_resultats` (tolérance relative de 1e-9), dans `src/avance.py` (lignes 81-95).
- **Questions possibles :**
  - *Pourquoi une tolérance ?* L'ordre des additions change avec le plan, donc les derniers chiffres aussi.
  - *Et si les résultats diffèrent ?* Le script s'arrête : comparer des temps n'a de sens que si le résultat est le même.

<a id="c42"></a>

#### 2.42. Fonction `bilan`
- **Ce qu'elle fait :** range les mesures d'une expérience en tableau : durée médiane, tâches, opérateurs du plan, même résultat ; et écrit chaque plan dans un fichier.
- **Ce qui le fait :** la fonction `bilan`, avec `compter_operateurs` et les fichiers `reports/plans/avance_*.txt`, dans `src/avance.py` (lignes 98-113).
- **Questions possibles :**
  - *Où voir les plans ?* Dans `reports/plans/` : un fichier par variante, pour les montrer pendant l'oral.

<a id="c43"></a>

#### 2.43. Fonction `exp_jointure` : broadcast contre sort-merge
- **Ce qu'elle fait :** joint la table de blocs (7,9 M lignes) et la table des patients (40 lignes) de deux façons, puis compte par centre.
- **Ce qui le fait :** la fonction `exp_jointure`, avec `F.broadcast(patients)` d'un côté, et les deux seuils de diffusion à −1 (`autoBroadcastJoinThreshold` et sa version AQE) de l'autre, dans `src/avance.py` (lignes 117-128).
- **Questions possibles :**
  - *Quel résultat ?* Broadcast : 1,14 s, 18 tâches, aucun tri. Sort-merge : 2,99 s, 50 tâches, 3 Exchange et 2 Sort.
  - *Pourquoi désactiver deux seuils ?* Sinon AQE repasse en broadcast pendant l'exécution.
  - *Pourquoi le broadcast va-t-il plus vite ?* La petite table est copiée dans chaque tâche : la grande n'est ni déplacée ni triée.

<a id="c44"></a>

#### 2.44. Fonction `exp_aqe`
- **Ce qu'elle fait :** lance deux agrégations successives avec 200 partitions de shuffle, avec et sans AQE.
- **Ce qui le fait :** la fonction `exp_aqe`, avec deux `groupBy` et `spark.sql.adaptive.enabled` à vrai ou faux, dans `src/avance.py` (lignes 131-141).
- **Questions possibles :**
  - *Quel résultat ?* Avec AQE : 27 tâches, 1,31 s. Sans : 408 tâches, 6,30 s.
  - *Que fait AQE ?* Après le shuffle, il voit que les 200 partitions sont minuscules et les fusionne (`AQEShuffleRead coalesced` dans le plan).

<a id="c45"></a>

#### 2.45. Fonction `exp_elagage`
- **Ce qu'elle fait :** filtre un seul patient, une fois sur la colonne de partition seule, une fois avec un filtre qui mélange une colonne de données.
- **Ce qui le fait :** la fonction `exp_elagage`, avec `filter(patient_id == p)` contre `filter(patient_id == p OR x < 0)`, dans `src/avance.py` (lignes 144-156).
- **Questions possibles :**
  - *Quel résultat ?* 3 tâches et 0,12 s contre 17 tâches et 0,25 s. Le plan montre `PartitionFilters` : un seul dossier lu.
  - *Pourquoi `x < 0` ?* Ça n'arrive jamais, donc le résultat est le même, mais Spark ne peut plus choisir les dossiers à l'avance.
  - *Pourquoi le gain en temps est-il faible ?* La table ne fait que 24 Mo. Sur une grosse table, ne lire qu'un dossier sur 40 change tout.

<a id="c46"></a>

#### 2.46. Fonctions `_log1p_pandas`, `_log1p_python` et `exp_udf`
- **Ce qu'elle fait :** fait le même calcul (logarithme de l'intensité) de trois façons : fonction native, Pandas UDF, UDF Python.
- **Ce qui le fait :** `F.log1p` (native), `@pandas_udf(DoubleType())` et `@udf(DoubleType())`, dans `src/avance.py` (lignes 159-182).
- **Questions possibles :**
  - *Quel résultat ?* Native 0,34 s ; Pandas UDF 9,64 s ; UDF Python 12,42 s.
  - *Pourquoi la native est-elle 28 fois plus rapide que la Pandas UDF ?* Elle reste dans la JVM, en code généré. Une UDF envoie les données à Python et les récupère.
  - *Pourquoi une somme en entiers ?* Une somme d'entiers est exacte quel que soit l'ordre des additions : les trois variantes sont comparables exactement.

<a id="c47"></a>

#### 2.47. Fonction `rappel_fenetres`
- **Ce qu'elle fait :** ajoute au rapport les opérateurs du plan des features, avec et sans cache, et ma comparaison des méthodes de voisinage (`comparer_voisinage`).
- **Ce qui le fait :** la fonction `rappel_fenetres`, avec `compter_operateurs` sur `features_complet.txt` et `features_complet_cache.txt`, dans `src/avance.py` (lignes 185-205).
- **Questions possibles :**
  - *Que montre-t-elle ?* 6 Window dans le plan sans cache (fenêtres calculées deux fois), 0 hors du sous-plan en cache avec le cache.

<a id="c48"></a>

#### 2.48. Fonctions `ecrire_markdown` et `main` de `avance.py`
- **Ce qu'elle fait :** lit les tables, lance les 4 expériences, s'arrête si une variante ne donne pas le même résultat, et écrit le rapport.
- **Ce qui le fait :** `main` et `ecrire_markdown` (avec `vers_markdown`), sorties `reports/spark_avance.csv` et `spark_avance.md`, dans `src/avance.py` (lignes 209-262).
- **Questions possibles :**
  - *Pourquoi l'expérience d'élagage relit-elle la table entière ?* Avec l'option `--limite`, la table serait déjà filtrée, ce qui fausserait l'expérience.

<a id="c49"></a>

#### 2.49. Notebook, cellules 15 et 16 : Spark avancé
- **Ce qu'elle fait :** affiche le rapport des quatre expériences.
- **Ce qui le fait :** `display(Markdown(…))` sur `reports/spark_avance.md`, dans `notebooks/demonstration.ipynb`.
- **Questions possibles :**
  - *Laquelle de ces techniques utilisez-vous vraiment dans le pipeline ?* Toutes : broadcast des petites tables, AQE activé, partitionnement par patient, et pas d'UDF sauf pour lire les NIfTI.

<a id="g4"></a>

### Tests de ma partie

<a id="c50"></a>

#### 2.50. `tests/test_features.py`
- **Ce qu'elle fait :** vérifie les features sur de petites grilles : voisins, plan, symétrie, positions, orientation, découpage, sous-échantillonnage et cache.
- **Ce qui le fait :** `test_voisinage_identique_au_calcul_direct` (3 méthodes contre numpy, grille trouée), `test_plan_fenetres_trois_shuffles`, `test_voisinage_ne_traverse_pas_les_patients`, `test_asymetrie_signale_la_lesion_et_son_miroir`, `test_positions_relatives`, `test_orientation`, `test_decoupage_par_patient`, `test_sous_echantillonnage_garde_toutes_les_lesions`, `test_features_en_cache_meme_resultat_et_fenetres_calculees_une_fois`, dans `tests/test_features.py`.
- **Questions possibles :**
  - *Comment savez-vous que les voisins sont justes ?* Les trois méthodes donnent le même résultat qu'un calcul direct en numpy, sur une grille avec des trous.
  - *Que vérifie le test du cache ?* Même résultat avec et sans cache ; 6 Window sans cache, aucune hors du sous-plan en cache avec ; cache bien libéré à la sortie du `with`.

<a id="c51"></a>

#### 2.51. `tests/test_modelisation.py`
- **Ce qu'elle fait :** vérifie l'Ecreteur, le seuil corrigé, les scores, l'évaluation, la validation croisée par patient, la recherche du seuil et la reprise.
- **Ce qui le fait :** `test_ecreteur_borne_et_se_sauvegarde`, `test_seuil_corrige`, `test_scores_seuil` (Dice = F1), `test_evaluer_global_et_par_patient`, `test_validation_croisee_par_patient`, `test_meilleur_seuil_dice`, `test_histogramme_probas`, `test_reprise_ignoree_si_signature_differente`, dans `tests/test_modelisation.py`.
- **Questions possibles :**
  - *Que prouve le test de l'Ecreteur ?* Il borne bien, ne touche pas une colonne non listée, et survit à une sauvegarde puis un rechargement.
  - *Pourquoi tester la validation croisée sur des données synthétiques ?* Pour vérifier en quelques secondes que tout le pipeline, Ecreteur compris, tourne avec des plis par patient.

<div class="saut"></div>

<a id="nettoyage"></a>

## 3. Nettoyage des données de ma partie

Dans ma partie, le nettoyage rend les blocs comparables entre patients, gère les bords, vérifie qu'il ne manque aucune valeur et rééquilibre le train. Les chiffres viennent des exécutions du 16 décembre, ou d'un comptage en lecture seule sur la table `data/features/complet` (7 931 189 lignes).

**1. Statistiques calculées sur le cerveau seulement** : `src/features.py`, lignes 51-52 et 57
- Ce qu'on fait : la moyenne et l'écart-type de chaque patient sont calculés sur les blocs au moins à moitié dans le cerveau et d'intensité positive (fonction `est_cerveau`).
- Pourquoi : les blocs de bord, à moitié vides, tireraient la moyenne vers le bas.
- Chiffre : **1 589 blocs** sont écartés du calcul de μ et σ. Ils reçoivent quand même leur `int_norm`.

**2. Normalisation par patient (z-score)** : `src/features.py`, lignes 55-62
- Ce qu'on fait : fonction `normaliser`. On retire à l'intensité la moyenne du patient, puis on divise par son écart-type. Les statistiques (une ligne par patient) sont jointes en broadcast.
- Pourquoi : l'intensité brute n'a pas d'unité commune entre machines. La médiane varie d'un facteur 58 entre patients.
- Chiffre : le rapport de dispersion entre patients / dans un patient passe de **1,75 à 0,06**.

**3. Bords du cerveau : voisins manquants** : `src/features.py`, lignes 92 et 141-155
- Ce qu'on fait : `n_voisins` compte les voisins présents. La moyenne des voisins est divisée par ce nombre, et un bloc sans aucun voisin prend sa propre valeur (écart-type 0).
- Pourquoi : éviter une division par zéro et ne pas inventer des voisins hors du cerveau.
- Chiffres : **619 041 blocs** (7,8 %) ont moins de 6 voisins. **6 blocs** n'en ont aucun.

**4. Symétrique absent** : `src/features.py`, lignes 206-207
- Ce qu'on fait : si le bloc miroir de l'autre hémisphère n'existe pas, `asym` et `asym_moy6` valent 0 (`F.coalesce`).
- Pourquoi : la jointure gauche donnerait sinon des valeurs nulles, que le modèle ne sait pas traiter.
- Chiffre : **307 750 blocs** (3,9 %) n'ont pas de symétrique.

**5. Contrôle des valeurs manquantes et NaN** : `src/features.py`, lignes 415-417
- Ce qu'on fait : on compte, pour les 13 features, les valeurs nulles (`isNull`) et les NaN (`isnan`). S'il y en a un seul, le script s'arrête avec une erreur.
- Pourquoi : `isNull` ne voit pas les NaN (par exemple 0/0 en flottant), d'où les deux tests.
- Chiffre : **0 valeur manquante ou NaN** sur 13 features × 7 931 189 lignes.

**6. Rééquilibrage du train seulement** : `src/features.py`, lignes 275-280
- Ce qu'on fait : `sampleBy` garde tous les blocs de lésion et une fraction des blocs sains, pour viser 3 sains pour 1 lésion. Le test n'est pas touché.
- Pourquoi : avec 2 % de lésion, un modèle qui dit toujours « sain » a 98 % de réussite et n'apprend rien.
- Chiffres : train **5 229 785 → 471 152 blocs** (lésion 2,25 % → 24,96 %), fraction gardée f = **0,0690**. Le test reste à **1,55 %** de lésion.

**7. Écrêtage des valeurs extrêmes (Ecreteur)** : `src/modelisation.py`, ligne 52 (colonnes), lignes 57-81 (classe) et ligne 120 (dans le pipeline)
- Ce qu'on fait : les 8 features normalisées sont bornées dans [−5, 5].
- Pourquoi : quelques blocs (vaisseaux, artefacts de bord) ont des z-scores extrêmes, qui pèseraient trop sur la régression logistique et sur la standardisation. L'écrêtage fait partie du modèle sauvegardé, donc il s'applique aussi en streaming.
- Chiffres, sur la grille complète : **112 valeurs écrêtées dans 91 blocs** sur 7,9 M (`asym` 86, `int_norm` 19, `contraste_r2` 5, `asym_moy6` 2). C'est une protection, pas une correction de masse.

**8. Mise à l'échelle** : `src/modelisation.py`, ligne 122
- Ce qu'on fait : `StandardScaler` (moyenne 0, écart-type 1), appris sur le train seulement, dans le pipeline.
- Pourquoi : la régression logistique est sensible à l'échelle des features (`n_voisins` va de 0 à 6, les positions de 0 à 1).

**9. Même résultat vérifié avant de comparer des temps** : `src/avance.py`, lignes 81-95 (`memes_resultats`)
- Ce qu'on fait : avant de comparer deux variantes, on vérifie qu'elles donnent le même résultat, à une tolérance près sur les flottants (l'ordre des additions change avec le plan).
- Chiffre : **toutes les variantes identiques** (jointures, AQE, élagage, UDF). Un écart arrêterait le script.

<div class="saut"></div>

<a id="cours"></a>

## 4. Questions de cours : transformations, jointures, cache, Spark ML, AQE et UDF

Pour chaque question : une réponse courte, puis un exemple tiré de notre code.

<a id="q1"></a>

#### 4.1. Transformation étroite ou large ?

**Réponse :** Étroite : chaque partition de sortie dépend d'une seule partition d'entrée (`filter`, `withColumn`, `select`, `sampleBy`). Rien ne bouge entre machines. Large : il faut réunir des lignes venues d'autres partitions (`groupBy`, jointure non diffusée, fenêtre, `distinct`, `repartition`). Il y a un shuffle et un nouveau stage.

**Dans notre code :** `normaliser` (`features.py`, lignes 55-62) : le `filter` est étroit, le `groupBy("patient_id")` est large (40 lignes en sortie), et la jointure en broadcast ne déplace pas la grande table. Les fenêtres sont larges : un shuffle par axe.

<a id="q2"></a>

#### 4.2. Qu'est-ce qu'un shuffle, et pourquoi coûte-t-il cher ?

**Réponse :** La redistribution des lignes entre partitions, selon un hash de la clé. Chaque tâche écrit ses lignes triées par destination sur le disque local, puis les tâches suivantes les relisent, par le réseau sur un cluster. Disque, réseau et sérialisation : c'est l'opération la plus chère. Dans le plan, c'est un `Exchange`.

**Dans notre code :** Chaque fenêtre par axe ajoute un Exchange (3 au total, vérifié par le test `test_plan_fenetres_trois_shuffles`). Dans le plan exécuté des features, ces shuffles font de 786 à 1 392 Mio. Les fichiers vont dans `data/spark_tmp`.

<a id="q3"></a>

#### 4.3. Qu'est-ce qu'une fonction de fenêtre ?

**Réponse :** Un calcul sur un groupe de lignes liées à la ligne courante, sans regrouper les lignes : chaque ligne garde sa propre sortie. On donne `partitionBy` (les groupes), `orderBy` (l'ordre) et un cadre : `rowsBetween` (en nombre de lignes) ou `rangeBetween` (en valeur de la clé de tri).

**Dans notre code :** `voisinage_fenetres` (`features.py`, lignes 66-98) : `Window.partitionBy("patient_id", deux autres axes).orderBy(axe).rangeBetween(-r, r)` fait la somme des voisins à ±1 et ±2 blocs. Il y a 3 Window, une par axe. `rangeBetween` est nécessaire car des blocs manquent : un voisin doit être à la bonne coordonnée.

<a id="q4"></a>

#### 4.4. Comment fonctionne une jointure broadcast ?

**Réponse :** La petite table est copiée entière vers chaque exécuteur. Chaque tâche fait la jointure avec sa partie de la grande table, qui ne bouge pas : pas de shuffle de la grande table. Spark le fait seul sous un seuil (`autoBroadcastJoinThreshold`, 10 Mo par défaut), ou sur demande avec `F.broadcast`.

**Dans notre code :** `normaliser` joint les statistiques (40 lignes) en broadcast. Mesure (`avance.py`, ligne 117) : 1,14 s et 18 tâches en broadcast, contre 2,99 s et 50 tâches en sort-merge.

<a id="q5"></a>

#### 4.5. Comment fonctionne une jointure sort-merge ?

**Réponse :** Pour deux grandes tables : les deux côtés sont redistribués (shuffle) sur la clé de jointure, triés, puis fusionnés en les parcourant ensemble. Elle supporte de très gros volumes, mais coûte deux shuffles et deux tris.

**Dans notre code :** L'auto-jointure de symétrie (`features.py`, lignes 190-208) relie chaque bloc à son miroir dans l'autre hémisphère : 7,9 M lignes de chaque côté. C'est le seul `SortMergeJoin` du plan des features.

<a id="q6"></a>

#### 4.6. cache() ou persist() ?

**Réponse :** `cache()` est un `persist()` au niveau par défaut. `persist(niveau)` permet de choisir où garder les données. Les deux sont paresseux : le cache se remplit à la première action. `unpersist()` libère la place. C'est utile quand un même résultat est relu plusieurs fois, sinon Spark le recalcule à chaque fois.

**Dans notre code :** `features_en_cache` (`features.py`, lignes 232-245) : le voisinage, lu par les deux branches de la symétrie, est mis en cache, puis libéré à la fin du bloc `with`. Résultat : 45,6 s → 36,6 s. Dans `optimisation.py` : 14,87 s → 7,73 s (×1,92).

<a id="q7"></a>

#### 4.7. Quels sont les niveaux de stockage du cache ?

**Réponse :** `MEMORY_ONLY` : en mémoire ; ce qui ne tient pas est recalculé. `MEMORY_AND_DISK` : en mémoire, et le surplus va sur le disque. `DISK_ONLY` : sur disque seulement. Les versions `_2` (et `DISK_ONLY_3`) copient chaque partition sur 2 (ou 3) exécuteurs, pour survivre à une panne. `OFF_HEAP` : hors du tas Java (à activer avec `spark.memory.offHeap.enabled`). En Scala/Java, il existe des versions `_SER` (sérialisées : plus compactes, plus de calcul). En PySpark, le niveau par défaut d'un DataFrame s'appelle `MEMORY_AND_DISK_DESER`.

**Dans notre code :** Mesure (`optimisation.py`, ligne 64) : `MEMORY_AND_DISK` 7,73 s, `DISK_ONLY` 8,11 s (écart non significatif), pour 57,6 Mo en cache. Nous utilisons `MEMORY_AND_DISK` : il déborde sur le disque au lieu de recalculer.

<a id="q8"></a>

#### 4.8. Où sont stockées les données mises en cache ?

**Réponse :** Dans la mémoire des exécuteurs, gérée par le BlockManager. C'est la zone « stockage » de la mémoire unifiée (`spark.memory.fraction` = 0,6 du tas moins 300 Mo, partagée avec l'exécution). La partie disque va dans le dossier local des exécuteurs (`spark.local.dir`), et OFF_HEAP hors du tas Java. Un DataFrame est gardé en format colonne compressé. L'onglet Storage de l'interface montre ce qui est en cache.

**Dans notre code :** Chez nous, un seul processus : la mémoire, c'est le tas de 2 Go du driver (environ 1 Go pour stockage + exécution), et le disque, c'est `data/spark_tmp` (`SPARK_LOCAL_DIRS`, `config.py`, ligne 144). `optimisation.py` lit la taille du cache avec `getRDDStorageInfo`.

<a id="q9"></a>

#### 4.9. Transformer, Estimator : quelle différence ?

**Réponse :** Un Transformer transforme un DataFrame en un autre (`transform`), en général en ajoutant des colonnes. Un Estimator apprend sur des données (`fit`) et renvoie un modèle, qui est lui-même un Transformer.

**Dans notre code :** `Ecreteur` (notre Transformer personnalisé, `modelisation.py`, lignes 57-81) et `VectorAssembler` sont des Transformers. `StandardScaler` et `RandomForestClassifier` sont des Estimators : `fit` donne un `StandardScalerModel` et un `RandomForestClassificationModel`.

<a id="q10"></a>

#### 4.10. À quoi sert un Pipeline ?

**Réponse :** Il enchaîne les étapes de préparation et le modèle. `fit` les applique dans l'ordre (fit des Estimators, transform des Transformers) et renvoie un `PipelineModel`. On sauvegarde et on recharge tout d'un bloc : les mêmes étapes s'appliquent en production, sans écart avec l'entraînement.

**Dans notre code :** `construire_pipeline` (`modelisation.py`, lignes 118-124) : Ecreteur → VectorAssembler → StandardScaler → classifieur. En streaming, `PipelineModel.load` recharge le tout, Ecreteur compris.

<a id="q11"></a>

#### 4.11. Comment fonctionne CrossValidator ?

**Réponse :** Pour chaque combinaison de la grille d'hyperparamètres et chaque pli : entraînement sur les autres plis, évaluation sur ce pli. Il garde la combinaison de meilleure moyenne, puis réentraîne sur tout le train.

**Dans notre code :** `entrainer` (`modelisation.py`, lignes 132-144) : 3 plis **par patient** (`foldCol="fold"`), métrique AUC PR. Pour RF, 4 combinaisons × 3 plis = 12 entraînements (826 s). Meilleur : 100 arbres, profondeur 12, AUC PR 0,7848.

<a id="q12"></a>

#### 4.12. Comment fonctionne la régression logistique ?

**Réponse :** Un modèle linéaire : une somme pondérée des features passe dans une sigmoïde, qui donne une probabilité entre 0 et 1. La régularisation (`regParam`, et `elasticNetParam` pour le mélange L1/L2) limite le surapprentissage. Le modèle est rapide et lisible, mais il ne voit que des frontières linéaires.

**Dans notre code :** Grille : `regParam` {0,001 ; 0,01 ; 0,1} × `elasticNetParam` {0 ; 0,5}. Meilleur : 0,001 et 0,5. Test : Dice 0,313, en dessous des arbres, car la relation entre features et lésion n'est pas linéaire.

<a id="q13"></a>

#### 4.13. Comment fonctionne une forêt aléatoire (RF) ?

**Réponse :** Beaucoup d'arbres de décision indépendants, chacun appris sur un échantillon tiré au hasard et, à chaque nœud, sur un sous-ensemble des features. La prédiction est la moyenne des votes (bagging). C'est robuste, peu sensible au réglage, et les arbres s'entraînent en parallèle.

**Dans notre code :** `RandomForestClassifier` (`modelisation.py`, lignes 94-95) : `featureSubsetStrategy="sqrt"`, `subsamplingRate=0.8`, `maxMemoryInMB=64` (pour éviter un dépassement de mémoire mesuré). Retenu : 100 arbres, profondeur 12, Dice test 0,402.

<a id="q14"></a>

#### 4.14. Comment fonctionne le gradient boosting (GBT) ?

**Réponse :** Les arbres sont ajoutés un par un. Chaque nouvel arbre corrige les erreurs des précédents, avec un pas d'apprentissage (`stepSize`). C'est souvent plus précis, mais l'entraînement est séquentiel, donc plus long, et le risque de surapprentissage est plus grand.

**Dans notre code :** `GBTClassifier` (`stepSize=0.1`) : meilleur à 60 itérations, profondeur 6 ; AUC PR en CV 0,7739. Sur le test, il est légèrement meilleur (Dice 0,406 contre 0,402), mais nous gardons RF, choisi sur la CV, pour ne pas choisir sur le test.

<a id="q15"></a>

#### 4.15. Comment gérer le déséquilibre des classes ?

**Réponse :** Avec une classe rare, un modèle qui prédit toujours la classe majoritaire a une excellente exactitude et ne sert à rien. Solutions : sous-échantillonner la classe majoritaire (ou suréchantillonner la rare), pondérer les classes, régler le seuil de décision, et choisir des métriques adaptées (AUC PR, F1, Dice) plutôt que l'exactitude.

**Dans notre code :** 2,01 % de lésion. `sampleBy` 3 sains pour 1 lésion sur le train seulement (f = 0,0690), et test intact à 1,55 %. Seuil réglé sur des prédictions hors pli (0,701 pour RF) au lieu de 0,5. Choix du modèle sur l'AUC PR.

<a id="q16"></a>

#### 4.16. Précision, rappel, F1 et Dice : que mesurent-ils ?

**Réponse :** Précision = VP / (VP + FP) : parmi les blocs prédits lésion, la part qui l'est vraiment. Rappel = VP / (VP + FN) : parmi les vrais blocs de lésion, la part retrouvée. F1 = moyenne harmonique des deux. Dice = 2 VP / (2 VP + FP + FN) : le recouvrement entre la lésion prédite et la vraie. Calculé sur les blocs, c'est exactement le F1.

**Dans notre code :** RF sur le test, au seuil 0,701 : précision 0,357, rappel 0,459, Dice 0,402. Au seuil 0,5 : rappel 0,594 mais précision 0,216, Dice 0,316. Le seuil fait varier l'équilibre entre les deux.

<a id="q17"></a>

#### 4.17. AUC ROC ou AUC PR ?

**Réponse :** La courbe ROC trace le taux de vrais positifs contre le taux de faux positifs, pour tous les seuils. Avec beaucoup de négatifs, le taux de faux positifs reste petit même avec beaucoup de faux positifs : l'AUC ROC paraît bonne. La courbe PR (précision contre rappel) est sensible aux faux positifs. Son niveau du hasard est la proportion de positifs.

**Dans notre code :** RF sur le test : AUC ROC 0,907, mais AUC PR 0,358, pour un hasard à 0,0155 (1,55 % de lésion). En CV, l'AUC PR vaut 0,78, car le train rééquilibré a 25 % de lésion. C'est pourquoi `evaluateur` utilise `areaUnderPR` (`modelisation.py`, lignes 127-129).

<a id="q18"></a>

#### 4.18. Qu'est-ce qu'une fuite de données ?

**Réponse :** Une information du test, ou de la réponse, qui sert pendant l'entraînement. Le score paraît meilleur qu'il ne le sera en vrai.

**Dans notre code :** Ce que nous faisons pour l'éviter : découpage par patient (27 / 13), plis de CV par patient, sous-échantillonnage après le découpage et sur le train seulement, z-score par patient sans le label, seuil réglé hors pli, modèle choisi sur la CV. Point faible connu : l'ingestion garde 1 589 blocs hors cerveau parce qu'ils contiennent de la lésion (le masque sert au filtre). Effet faible : importance de `frac_cerveau` 0,004.

<a id="q19"></a>

#### 4.19. Qu'est-ce qu'AQE (Adaptive Query Execution) ?

**Réponse :** Spark réoptimise le plan pendant l'exécution, avec les vraies tailles mesurées après chaque shuffle. Il fusionne les petites partitions, passe une jointure en broadcast si une table s'avère petite, et découpe les partitions trop grosses (skew). Le plan affiche alors « Final Plan » et « Initial Plan ».

**Dans notre code :** Expérience AQE (`avance.py`, ligne 131), avec 200 partitions de shuffle : 27 tâches et 1,31 s avec AQE, contre 408 tâches et 6,30 s sans. Optimisation : 200 partitions avec AQE 6,82 s, contre 53,84 s sans.

<a id="q20"></a>

#### 4.20. UDF Python ou Pandas UDF ?

**Réponse :** Une UDF Python traite une ligne à la fois : chaque valeur est sérialisée (pickle), envoyée à Python, puis renvoyée. Une Pandas UDF reçoit des lots en format colonne (Arrow) et calcule avec numpy/pandas : c'est bien moins coûteux. Les deux sont opaques pour Catalyst. Une fonction native reste dans la JVM : toujours la préférer quand elle existe.

**Dans notre code :** `exp_udf` (`avance.py`, ligne 169), `log1p` de l'intensité sur 7,9 M blocs : native 0,34 s, Pandas UDF 9,64 s, UDF Python 12,42 s. Nous n'utilisons Python que pour ce que Spark ne sait pas faire : lire les NIfTI (`mapInPandas`).
