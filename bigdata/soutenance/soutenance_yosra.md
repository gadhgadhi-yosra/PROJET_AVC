# Soutenance : partie de Yosra

**Fichiers** : `src/features.py`, `src/modelisation.py`, `tests/test_features.py`, `tests/test_modelisation.py`.

**Ton histoire** : « de la table de blocs à un modèle de segmentation évalué honnêtement ».

## 1. Rôle de ta partie dans le pipeline (5 lignes)

1. Tu pars de la table de blocs de Fayfa (7,9 M blocs, 40 patients) et de sa conclusion : les intensités ne sont pas comparables d'un patient à l'autre.
2. `features.py` calcule 13 features par bloc : intensité normalisée par patient, voisinage (fenêtres Spark), asymétrie gauche-droite, position dans le cerveau.
3. Il découpe ensuite **par patient** (27 train / 13 test), attribue les plis de CV et sous-échantillonne les blocs sains **du train seulement**.
4. `modelisation.py` compare LR, RandomForest et GBT dans un Pipeline Spark ML avec CrossValidator par patient, règle le seuil sur des prédictions hors pli et sauvegarde le meilleur modèle (RF).
5. Ce modèle et son seuil sont réutilisés tels quels par Anas dans le streaming.

---

## 2. `src/features.py`

### Liste des features (l. 42-45)
`COLONNES_FEATURES` = 13 colonnes : `int_norm, moy6, std6, contraste6, moy_r2, contraste_r2,
n_voisins, asym, asym_moy6, pos_lateral, pos_ap, pos_is, frac_cerveau`. La même liste sert au
VectorAssembler : une seule source de vérité.

### Ordre des opérations (docstring, l. 3-9) : à savoir réciter
1. Features calculées sur la **grille complète** de chaque patient (chaque bloc a tous ses voisins et son symétrique).
2. **Puis** découpage train / test par patient.
3. **Puis** sous-échantillonnage des blocs sains, dans le train seulement.

Si on sous-échantillonnait avant, un bloc perdrait des voisins qui existent dans la réalité, et les
features ne seraient plus les mêmes en entraînement et en prédiction.

### `normaliser` (l. 55-62) : z-score par patient
```python
stats = voxels.filter(est_cerveau()).groupBy("patient_id").agg(avg("intensite"), stddev("intensite"))
voxels.join(F.broadcast(stats), "patient_id").withColumn("int_norm", (intensite - mu) / sigma)
```
- Moyenne et écart-type calculés **sur les blocs de cerveau** du patient, puis appliqués à tous ses blocs.
- `stats` n'a que 40 lignes : on la **diffuse** (`F.broadcast`). Pas de shuffle de la grande table.
- **Pourquoi par patient** : Fayfa a mesuré un facteur 58 sur l'intensité médiane entre patients.
  Le rapport de dispersion passe de 1,75 à 0,06. Une normalisation globale ne corrigerait pas ces écarts.
- **Pas de fuite** : on n'utilise que l'intensité du patient lui-même, jamais le label ni les autres patients.

### `voisinage_fenetres` (l. 66-98) : la fonction la plus importante, ligne par ligne
```python
base = Window.partitionBy("patient_id", *autres).orderBy(axe)
w = base.rangeBetween(-r, r)
F.sum(v).over(w), F.count(v).over(w), F.sum(v * v).over(w)
```
- Pour l'axe x, `partitionBy("patient_id", "y", "z")` forme des **lignes de blocs** le long de x ;
  `orderBy("x")` les trie ; la fenêtre `[-1, 1]` contient le bloc et ses voisins x−1 et x+1.
- **`rangeBetween` et pas `rowsBetween`** : la fenêtre porte sur la **valeur** de la coordonnée, pas
  sur le rang de la ligne. Si le bloc x+1 est absent (hors cerveau), `rowsBetween` prendrait x+2 à
  la place, ce qui serait faux. Avec `rangeBetween`, il est simplement absent.
- Somme des 6 voisins = somme des 3 fenêtres `[-1,1]` − 3 × valeur du bloc (le bloc est compté une
  fois par axe). De même, `n_voisins = somme des count − 3`.
- `sum(v*v)` sert à l'écart-type : variance = moyenne des carrés − carré de la moyenne.
- Rayon 2 : fenêtre `[-2, 2]` sur chaque axe → 12 blocs à distance 1 ou 2 → `moy_r2`.
- **Toutes les fenêtres dans un seul `select`** (l. 87) : Spark regroupe les expressions qui ont le
  même partitionnement. Résultat : **3 Window et 3 shuffles** (un par axe). Avec des `withColumn`
  successifs, il y en avait 6. Vu dans `explain()` et vérifié par un test (`test_plan_fenetres_trois_shuffles`).

### Les deux alternatives écartées (l. 101-138)
- `voisinage_explode` : chaque bloc « envoie » sa valeur à ses 6 (ou 12) voisins (`explode`),
  puis on agrège par coordonnée cible et on joint à la table.
- `voisinage_six_jointures` : 6 jointures gauches sur les coordonnées décalées.
- Comparaison sur 10 patients (2 001 820 blocs, même résultat exact pour les 5 variantes) :

| Méthode | Médiane | Exchange | SortMergeJoin |
|---|---|---|---|
| fenêtres, 6 voisins | 7,4 s | 3 | 0 |
| explode + jointure, 6 voisins | 5,8 s | 2 | 1 |
| 6 jointures successives | 13,5 s | 7 | 6 |
| **fenêtres, 6 + 12 voisins (retenu)** | **6,9 s** | 3 | 0 |
| explode + jointure, 6 + 12 voisins | 7,2 s (1 mesure) | 2 | 1 |

- **Pourquoi les fenêtres** : sur 10 patients elles sont au niveau d'explode. Sur 40 patients, elles
  sont **deux fois plus rapides** (27,8 s contre 60 s, une mesure chacune), car explode fait passer
  12 lignes par bloc dans le shuffle (~95 millions de lignes), alors que les fenêtres déplacent la
  table elle-même trois fois. Les 6 jointures sont les plus lentes : 7 shuffles et 6 tris de la table entière.

### `_finaliser_voisinage` (l. 141-155)
- `moy6 = s6 / n`, sauf si aucun voisin : le bloc prend sa propre valeur (pas de division par zéro, pas de null).
- `F.greatest(var, 0)` avant `sqrt` : une variance calculée en flottant peut être très légèrement négative.
- `contraste6 = int_norm − moy6` : le bloc est-il plus sombre que son entourage ?

### `reperes_patients` et `ajouter_positions` (l. 159-187)
- `_coord(axe_col)` choisit la coordonnée x, y ou z selon l'orientation du patient (table de Fayfa).
- `reperes_patients` : par patient, `centre_lr` = moyenne de la coordonnée gauche-droite des blocs
  de cerveau (le **plan médian**), et min / max sur chaque axe. `groupBy` → shuffle → 40 lignes.
- `ajouter_positions` : jointure **broadcast**, puis positions relatives dans [0, 1].
  `pos_lateral` = 0 sur le plan médian, 1 au bord. Si l'axe est inversé (`sens < 0`), on prend `1 − p`
  pour que « avant » et « haut » aient le même sens pour tous les patients.

### `ajouter_symetrie` (l. 190-208)
- Coordonnée miroir : `round(2 × centre_lr − coord)`. On joint la table **à elle-même** (jointure
  gauche) sur (patient, coordonnées miroir).
- `asym = int_norm − int_sym`, `asym_moy6 = moy6 − moy6_sym` ; 0 si le symétrique est absent (`coalesce`).
- **Pourquoi** : un AVC touche le plus souvent un seul hémisphère, donc une zone qui diffère de son
  miroir est suspecte. Résultat mesuré sur le test : asym moyen −1,106 pour la lésion contre 0,017
  pour le sain. Et **`asym_moy6` est la feature la plus importante de la forêt (0,30)**.
- C'est une jointure de deux grandes tables : **SortMergeJoin**, le seul du plan des features.

### `construire_features` et `features_en_cache` (l. 211-246)
- `calculer_voisinage` : normalisation → voisinage (les 3 fenêtres).
- `completer_features` : repères → positions → symétrie, et seulement les colonnes utiles.
- `construire_features` enchaîne les deux, sans cache.
- `features_en_cache` (gestionnaire de contexte, `with`) : même chose, mais le voisinage est mis en
  cache (`persist(MEMORY_AND_DISK)`) **avant** les repères et l'auto-jointure de symétrie, et libéré
  (`unpersist`) à la sortie du bloc. Utilisé par `main` et par le streaming.
- **Pourquoi** : vérifié sur le plan **exécuté** (texte du plan dans l'interface Spark, plan final
  AQE). Sans cache, chaque branche de la jointure recalcule ses 3 Window : 6 opérateurs Window
  différents (numéros 21, 26, 30 et 52, 58, 64), avec chacun son shuffle. Seul le shuffle de départ
  est réutilisé (`ReusedExchange`). Avec le cache, les 3 Window sont calculées une seule fois, et les
  deux branches lisent le cache (`TableCacheQueryStage`).
- **Gain mesuré** sur les 40 patients (7 931 189 blocs), 3 mesures à tour de rôle, écriture `noop` :
  **45,6 s → 36,6 s** en médiane (×1,25, environ −20 %), pour un résultat identique (sommes de toutes
  les features comparées). Le cache lance pourtant plus de tâches (616 contre 382), mais chaque
  rangée n'est triée et redistribuée qu'une fois. Détails : `reports/cache_voisinage.csv` et
  `reports/plans/features_execute_*.txt`.
- **Même code en batch et en streaming** : pas d'écart entre l'entraînement et la prédiction.

### `decouper_patients` (l. 253-272) : le découpage par patient
- `classe_volume` : `np.digitize(vol, [1, 10, 50])` → 0 (< 1 mL), 1, 2, 3 (≥ 50 mL).
- Pour chaque classe : permutation aléatoire (`default_rng(42)`), 30 % en test (arrondi), le reste en train.
- Les plis : `rang_train % 3`, compteur **continu entre les classes**. Chaque pli reçoit donc des
  patients de chaque classe : les plis sont eux aussi stratifiés.
- Tri par `patient_id` au départ : le résultat ne dépend pas de l'ordre des lignes (testé).
- Résultat : train 6/8/10/3 et test 3/4/4/2 selon la classe → **27 train (plis 9/9/9), 13 test**.
- **Pourquoi stratifier** : avec 40 patients, un tirage simple pourrait mettre toutes les grosses lésions du même côté.

### `sous_echantillonner` (l. 275-280)
```python
fraction = min(1, 3 × n_lesion / n_sain)
train.sampleBy("label", fractions={0: fraction, 1: 1.0}, seed=42)
```
- On garde **toutes** les lésions et une fraction des sains, pour viser 3 sains pour 1 lésion.
  Résultat : f = **0,0690** ; 5 229 785 → **471 152 blocs**, 24,96 % de lésion.
- `sampleBy` tire chaque ligne au hasard (Bernoulli) : le nombre obtenu est proche de la cible, pas exact.
- **Pourquoi** : à 2,25 % de lésion, un modèle qui dit toujours « sain » a 97,75 % d'exactitude.
  Rééquilibrer aide l'apprentissage et divise le train par 11 (CV bien plus rapide).
- **Le test n'est pas touché** : 1,55 % de lésion, comme dans la réalité.
- `f` est écrit dans `echantillonnage.json` : il sert au seuil corrigé.

### `plan_physique`, `compter_operateurs`, `comparer_voisinage` (l. 284-365)
- `plan_physique` capture le texte de `df.explain(mode="formatted")`.
- `compter_operateurs` compte les Exchange, Sort, Window, SortMergeJoin… Avec AQE, le plan après
  exécution contient le plan final **et** le plan initial : on ne compte que le final (bug corrigé et testé).
  Les sous-plans sous un `InMemoryTableScan` (déjà en cache) sont retirés.
- `comparer_voisinage` : méthodes exécutées **à tour de rôle** (A B C D, A B C D…) pour que le
  préchauffage de la JVM ne favorise personne ; DataFrame reconstruit à chaque mesure + GC de la JVM
  (sinon les fichiers de shuffle s'accumulent : c'est ce qui avait rempli le disque).

### `main` (l. 369-460)
1. Le plan sans cache est écrit pour comparaison (`features_complet.txt`, sans rien exécuter). Puis,
   dans `with features_en_cache(...)`, les features de la grille complète sont écrites en Parquet
   (84 à 111 s selon le passage avant le cache), puis **relues**
   (`spark.read.parquet`). La lignée est coupée : la suite ne recalcule pas les fenêtres.
2. Contrôle des valeurs manquantes : `isNull() | isnan()`. `isNull` ne voit pas les NaN. Aucun trouvé.
3. Découpage (40 lignes en pandas) → DataFrame diffusé → jointure → train / test écrits partitionnés par patient.
4. Bilan des classes, `echantillonnage.json`, moyennes de chaque feature par classe sur le test.

---

## 3. `src/modelisation.py`

### `Ecreteur` (l. 57-81) : le Transformer personnalisé
- Borne les features issues de z-scores dans [−5, 5] : `greatest(-b, least(b, col))`.
- **Pourquoi** : quelques blocs ont des z-scores extrêmes (vaisseaux, bords). Ils pèsent beaucoup
  sur la régression logistique et sur la standardisation.
- `Param` + `@keyword_only` + `_set(**self._input_kwargs)` : la façon standard d'écrire un paramètre Spark ML.
- `DefaultParamsReadable / Writable` : sauvegardé et rechargé avec le pipeline.
- **Bug corrigé** : lancé par `python -m src.modelisation`, la classe était enregistrée sous
  `__main__.Ecreteur` et le streaming ne pouvait pas recharger le modèle. Le point d'entrée (l. 416-420)
  passe donc par `from src import modelisation`.

### `classifieurs` (l. 88-112) : modèles et grilles
| Modèle | Réglages fixes | Grille (complète) |
|---|---|---|
| LogisticRegression | maxIter 100 | regParam {0,001 ; 0,01 ; 0,1} × elasticNetParam {0 ; 0,5} = 6 |
| RandomForest | sqrt des features par nœud, minInstancesPerNode 5, subsamplingRate 0,8, **maxMemoryInMB 64** | numTrees {50 ; 100} × maxDepth {8 ; 12} = 4 |
| GBT | stepSize 0,1, subsamplingRate 0,8, maxMemoryInMB 64 | maxIter {30 ; 60} × maxDepth {4 ; 6} = 4 |

- **`maxMemoryInMB=64`** : avec la valeur par défaut (256 Mo) et 8 tâches en parallèle, la mémoire
  des histogrammes de coupure atteignait tout le tas de 2 Go → `OutOfMemoryError` mesuré pendant la
  CV de RF. Avec 64 Mo : plus aucune erreur. Le modèle est le même, Spark fait seulement plus de passes.
- Grille « réduite » (une valeur par paramètre) pour `run_all.py --rapide` et les essais.

### `construire_pipeline` (l. 118-124)
`Ecreteur → VectorAssembler (13 colonnes → un vecteur) → StandardScaler (moyenne 0, écart-type 1) → classifieur`.
- Le scaler est **indispensable pour LR** (la régularisation pénalise tous les coefficients de la
  même façon, il faut donc des échelles comparables). Il est inutile pour les arbres, mais sans
  effet : on garde le même pipeline pour les trois modèles.
- Tout est dans le pipeline : la moyenne du scaler est apprise **sur les plis d'entraînement seulement** pendant la CV.

### `evaluateur` (l. 127-129) : AUC PR
`areaUnderPR` et pas `areaUnderROC`. **Pourquoi** : avec une classe rare, l'AUC ROC reste élevée même
avec beaucoup de faux positifs (les vrais négatifs sont très nombreux). L'AUC PR regarde la précision,
donc les faux positifs. Mesuré : AUC ROC 0,907 mais AUC PR 0,358 pour RF sur le test.

### `entrainer` (l. 132-144) : validation croisée par patient
```python
CrossValidator(estimator=pipeline, estimatorParamMaps=grille, evaluator=AUC PR,
               numFolds=3, foldCol="fold", seed=42, parallelism=1)
```
- **`foldCol="fold"`** : les plis sont ceux que nous avons attribués **par patient**. Sans ça, Spark
  tire les plis bloc par bloc, et les blocs voisins d'un même patient (presque identiques) seraient à
  la fois en entraînement et en validation. Le score serait trop optimiste.
- `parallelism=1` : un modèle à la fois. Chaque entraînement occupe déjà les 8 cœurs, et le tas fait 2 Go.
- `cv.fit` : pour chaque combinaison et chaque pli, entraîne sur 2 plis et évalue sur le 3e, puis
  **réentraîne la meilleure combinaison sur tout le train** (`bestModel`).
- Durées : LR 269 s, RF 826 s, GBT 465 s. Le coût dépend surtout du nombre de jobs (~1 s de surcoût fixe par job sur cette machine).

### Le seuil de décision (l. 148-198) : point fort, à bien expliquer
Problème : le train contient 25 % de lésion et le test 1,55 %. Les probabilités du modèle sont donc
**trop hautes** pour la lésion, et le seuil 0,5 donne beaucoup de faux positifs.

Trois seuils comparés :
1. **0,5** : naïf.
2. **Corrigé : 1 / (1 + f) = 0,935**. En gardant une fraction f des sains, on multiplie les cotes
   (p / (1−p)) de la lésion par 1/f. Pour retrouver « 0,5 sur la vraie distribution », il faut
   des cotes de 1/f, donc p = 1/(1+f). Cette correction suppose des **probabilités calibrées**.
3. **Hors pli** (retenu) : `seuil_hors_pli`. Pour chaque pli k, on entraîne sur les 2 autres plis
   (rééquilibrés) et on prédit **tous** les blocs des patients du pli k (distribution réelle). On
   choisit le seuil qui maximise le Dice de ces prédictions. **Le test n'est jamais utilisé.**

- `histogramme_probas` : au lieu de rapatrier des millions de probabilités, Spark compte les blocs par
  (classe de probabilité sur 1 000 classes, label). Au plus 2 000 lignes reviennent au driver.
- `meilleur_seuil_dice` : avec des **sommes cumulées inversées** (`pos[::-1].cumsum()[::-1]`), on
  obtient d'un coup tp, fp, fn pour les 1 000 seuils possibles. En cas d'égalité, on garde le seuil le plus haut (moins de faux positifs).

Résultats (Dice global sur le test) :

| Modèle | 0,5 | corrigé 0,935 | hors pli |
|---|---|---|---|
| LR | 0,2296 | 0,2347 | **0,3126** (seuil 0,704) |
| RF | 0,3163 | 0,2649 | **0,4018** (seuil 0,701) |
| GBT | 0,2889 | 0,3778 | **0,4064** (seuil 0,816) |

Le seuil corrigé est mauvais pour RF : les probabilités d'une forêt (moyenne de votes d'arbres) ne
sont pas calibrées. Le seuil hors pli ne fait pas cette hypothèse.

### `evaluer` (l. 214-246)
- `avec_probabilite` : `vector_to_array("probability")[1]` = probabilité de lésion.
- `.cache()` : la même table sert à trois calculs (comptes et deux AUC).
- **Un seul `groupBy("patient_id")`** calcule tp, fp, fn, tn **pour tous les seuils à la fois** (13
  lignes, une par patient de test). On en déduit le Dice global (sommes) et le Dice moyen par patient.
- Dice = 2·tp / (2·tp + fp + fn) : sur des blocs, c'est **exactement le F1** de la classe lésion (testé).
- **Dice global contre Dice moyen par patient** : le global est dominé par les grosses lésions ; la
  moyenne par patient donne le même poids à chacun. RF : 0,40 contre 0,23.

### `importances` (l. 249-257)
Arbres : `featureImportances`. LR : valeur absolue des coefficients (features standardisées), ramenée à une somme de 1.
RF : asym_moy6 0,300 ; asym 0,126 ; std6 0,116 ; pos_is 0,110 ; pos_lateral 0,101.

### Points de reprise (l. 301-323)
Après chaque modèle, on sauve le modèle, ses résultats et une **signature** (grille, taille du train,
plis, graine). À la relance, un modèle déjà fait avec la même signature est repris au lieu d'être
recalculé. Si la signature diffère, on recalcule (testé). Le dossier est supprimé à la fin d'un
passage complet. **Pourquoi** : la surveillance a arrêté ce calcul plus de 30 fois pendant la nuit
(RAM prise par un autre programme) ; LR n'a pas été refaite.

### `main` (l. 326-413)
1. Lecture train / test ; `fold` converti en entier (exigé par `foldCol`). `train_complet` =
   features de **tous** les blocs des patients du train (pour le seuil hors pli).
2. Vérification que les plis valent bien 0, 1, 2.
3. `train.persist()` : le train est relu des dizaines de fois par la CV. On le garde en mémoire / disque.
4. Pour chaque modèle : reprise ou CV → seuil hors pli → évaluation sur le test → point de reprise.
5. **Meilleur modèle = meilleure AUC PR de CV** → RF. Sauvegardé, **rechargé pour vérifier**, et
   décrit dans `meilleur_modele.json` (seuil 0,701, paramètres, métriques).
6. CSV de résultats, Dice par patient, importances, figures 06 et 07.

---

## 4. Tests (ta partie)

- `test_features.py` :
  - les **3 méthodes de voisinage** donnent le même résultat qu'un calcul direct en numpy, sur une grille avec des trous ;
  - le plan des fenêtres contient bien 3 Window et 3 Exchange ;
  - les voisins ne traversent pas les patients ;
  - l'asymétrie détecte une lésion construite exprès (−7) et son miroir (+7), et vaut 0 ailleurs ;
  - positions relatives et orientation (LAS, ASL, RPI) ;
  - découpage : indépendant de l'ordre, 10 à 14 patients en test, plis 0/1/2, chaque classe en test ;
  - sous-échantillonnage : les 100 lésions sont toutes gardées, fraction = 300/4900.
  - cache du voisinage : même résultat avec et sans cache ; 6 Window dans le plan sans cache, 0 hors
    du sous-plan en cache avec ; le cache est bien libéré à la sortie du bloc `with`.
- `test_modelisation.py` : Ecreteur (bornes, colonne non listée inchangée, sauvegarde + rechargement),
  seuil corrigé, Dice = F1, évaluation calculée à la main, CV par patient sur données synthétiques,
  meilleur seuil sur un histogramme fait à la main, probabilité 1 rangée dans la dernière classe, reprise ignorée si la signature change.

---

## 5. Commandes Spark de ta partie

| Commande | Type | Shuffle ? | Dans `explain()` |
|---|---|---|---|
| `filter(est_cerveau())` | transformation étroite | non | `Filter` (et `PushedFilters` dans le scan Parquet) |
| `groupBy("patient_id").agg(avg, stddev)` | transformation large | oui | `HashAggregate → Exchange hashpartitioning(patient_id) → HashAggregate` |
| `join(F.broadcast(stats), "patient_id")` | transformation | **non pour la grande table** | `BroadcastExchange` + `BroadcastHashJoin` |
| `Window.partitionBy(...).orderBy(...).rangeBetween(-r, r)` + `F.sum(...).over(w)` | transformation large | oui, un par partitionnement | `Exchange` + `Sort` + `Window` (×3, un par axe) |
| `select("*", *exprs)` | transformation | - | regroupe les fenêtres de même partitionnement dans un `Window` |
| `persist(StorageLevel.MEMORY_AND_DISK)` puis `unpersist()` | ni l'un ni l'autre : marque le DataFrame | - | `InMemoryRelation` sous un `InMemoryTableScan` ; à l'exécution, `TableCacheQueryStage` |
| `F.explode(array)` (alternative) | transformation étroite | non, mais multiplie les lignes ×6 ou ×12 | `Generate` |
| auto-jointure gauche sur les coordonnées miroir | transformation large | oui, des deux côtés | `SortMergeJoin LeftOuter` + 2 `Exchange` + 2 `Sort` |
| `withColumn`, `F.when`, `F.coalesce`, `F.greatest` | transformation étroite | non | `Project` |
| `sampleBy("label", fractions, seed)` | transformation étroite | non | `Sample` / `Filter` aléatoire par ligne |
| `write.partitionBy("patient_id").parquet` | **action** | non | job d'écriture |
| `train.groupBy("label").count().collect()` | **action** | oui (petit) | 2 lignes au driver |
| `persist()` / `cache()` | transformation (paresseuse) | - | `InMemoryRelation` / `InMemoryTableScan` ; onglet Storage |
| `CrossValidator.fit` / `Pipeline.fit` | lance **beaucoup de jobs** | dépend du modèle | une itération = au moins un job (LR, GBT) ; histogrammes de coupure (arbres) |
| `model.transform(test)` | transformation | non | `Project` avec les UDF du modèle (assembler, scaler, prédiction) |
| `vector_to_array("probability")[1]` | transformation étroite | non | `Project` |
| `BinaryClassificationEvaluator.evaluate` | **action** | oui (tri des scores) | jobs de tri |
| `explain(mode="formatted")` | n'exécute rien | - | arbre numéroté + détail de chaque nœud |

Le plan complet des features sans cache (`reports/plans/features_complet.txt`) contient **22 Exchange,
8 Sort, 6 Window, 1 SortMergeJoin et 8 BroadcastHashJoin**. Les 6 Window viennent des 3 fenêtres, qui
apparaissent dans **les deux branches** de l'auto-jointure de symétrie. Elles étaient vraiment
calculées deux fois : d'où le cache du voisinage (`features_complet_cache.txt` : 0 Window hors du
sous-plan en cache).

---

## 6. Questions probables de la prof

**Q (piège) : Vous calculez les features avant le découpage. N'est-ce pas une fuite ?**
R : Non, car chaque feature n'utilise que **le même patient** : z-score avec ses propres blocs,
voisins dans son propre volume (testé : les voisins ne traversent pas les patients), symétrique
dans son propre cerveau. Aucune feature n'utilise le label. Le découpage est par patient : aucune
information ne passe d'un patient du test vers le train.

**Q (piège) : Et la validation croisée ?**
R : Plis **par patient** (`foldCol`). Des blocs voisins d'un même patient sont presque identiques :
avec des plis tirés bloc par bloc, on évaluerait sur des blocs quasi vus à l'entraînement.

**Q (piège) : Le seuil 0,701 n'a-t-il pas été réglé sur le test ?**
R : Non. Il maximise le Dice sur des **prédictions hors pli du train**, faites sur la distribution
réelle. Le test ne sert qu'à la mesure finale.

**Q : GBT a un meilleur Dice sur le test. Pourquoi garder RF ?**
R : Le choix est fait sur la CV (AUC PR 0,7848 contre 0,7739). Choisir avec le test, c'est l'utiliser
pour régler le modèle, et le score de test ne serait plus une estimation honnête. L'écart sur le test
(0,406 contre 0,402) est de toute façon minime.

**Q : Pourquoi l'AUC PR vaut 0,78 en CV et seulement 0,36 en test ? Surapprentissage ?**
R : Non. L'AUC PR dépend de la proportion de positifs. Les plis de CV sont sous-échantillonnés
(25 % de lésion), le test est réel (1,55 %). Avec moins de positifs, la précision baisse
mécaniquement. Le Dice hors pli (0,42, sur la distribution réelle) est proche du Dice de test (0,40) :
pas de surapprentissage visible.

**Q : Pourquoi le Dice ?**
R : C'est la mesure standard en segmentation médicale : il mesure le recouvrement entre la lésion
prédite et la vraie, et ignore les vrais négatifs (des millions de blocs sains faciles). Sur des
blocs, il est égal au F1 de la classe lésion. Attention : notre Dice est calculé **sur les blocs de
2 mm**, pas sur les voxels.

**Q : Un Dice de 0,40, c'est bien ?**
R : C'est modeste, et nous l'avions prévu : des features locales bloc par bloc ne voient pas la forme
de la lésion. Ça marche sur les grosses lésions (Dice moyen 0,42 pour les 7 patients ≥ 9,9 mL, jusqu'à
0,77) et pas sur les petites (0,016 pour les 6 patients < 2 mL). Nous aurions jugé un Dice > 0,7
suspect (fuite) pour cette approche.

**Q : Pourquoi sous-échantillonner et pas pondérer les classes ?**
R : Le sous-échantillonnage divise le train par 11 (5,2 M → 471 k blocs), ce qui rend la grille
complète faisable sur une machine avec ~1 s de surcoût par job. Une pondération (`weightCol`) est
possible en Spark ML, mais nous ne l'avons pas comparée : c'est une piste.

**Q : Pourquoi 3 sains pour 1 lésion ?**
R : Un compromis : assez de sains pour apprendre leur diversité, assez de lésions pour qu'elles comptent.
Le seuil hors pli compense ensuite le décalage des probabilités. Nous n'avons pas testé d'autres ratios.

**Q : Pourquoi l'asymétrie est-elle si importante ?**
R : Un AVC touche en général un hémisphère. Une zone plus sombre que son miroir est suspecte, quel que
soit le niveau d'intensité du patient. Mesuré : asym −1,1 pour la lésion contre 0,02 pour le sain.

**Q : Pourquoi des fenêtres et pas des jointures pour les voisins ?**
R : Mesuré : sur 40 patients, deux fois plus rapide qu'explode (27,8 s contre 60 s) et moins de shuffle ;
les 6 jointures sont les plus lentes (7 shuffles). Et dans un seul `select`, 3 shuffles au lieu de 6.

**Q : Pourquoi `rangeBetween` ?**
R : Pour que « voisin » veuille dire « coordonnée ±1 ». Avec `rowsBetween`, un bloc absent serait
remplacé par le bloc suivant de la ligne, plus loin.

**Q (piège) : Le plan des features contient 6 Window. Les voisins sont-ils calculés deux fois ?**
R : Sans cache, oui, et nous l'avons vérifié sur le plan **exécuté**, pas seulement sur le plan prévu.
L'auto-jointure de symétrie a deux branches qui partent du même DataFrame. Spark réutilise seulement
le shuffle de départ (`ReusedExchange`), mais chaque branche refait ses 3 Window : 6 opérateurs
différents, chacun avec son propre shuffle. Nous mettons donc le voisinage en cache avant la
symétrie (`features_en_cache`) : les 3 Window sont calculées une fois, et les deux branches lisent le
cache. Sur les 40 patients : 45,6 s → 36,6 s en médiane, pour un résultat identique.

**Q : Pourquoi un cache et pas un checkpoint ou une écriture sur disque ?**
R : Le voisinage ne sert que dans ce calcul, et il tient en partie en mémoire. `MEMORY_AND_DISK`
déborde sur le disque si besoin. Il est libéré dès la fin du bloc `with`, donc rien ne s'accumule,
même en streaming où la fonction est appelée à chaque lot.

**Q : Pourquoi un Transformer personnalisé ?**
R : Pour que l'écrêtage fasse partie du modèle sauvegardé. En streaming, Anas recharge le pipeline
et il s'applique tout seul, sans risque d'oublier une étape.

**Q : Pourquoi `maxMemoryInMB=64` ?**
R : `OutOfMemoryError` mesuré avec 256 (défaut) : 8 tâches × 256 Mo = tout le tas de 2 Go. Avec 64,
plus d'erreur, sans augmenter la mémoire du driver (ce qui avait rempli le disque). Le modèle est
identique, seul l'ordre de traitement des nœuds change.

**Q : Pourquoi la CV de RF prend 14 minutes ?**
R : 4 combinaisons × 3 plis + 1 réentraînement = 13 forêts de 50 à 100 arbres, chacune en plusieurs
jobs, avec environ 1 s de surcoût fixe par job sur cette machine.

**Q : Limites ?**
R : Petites lésions ratées ; faux positifs (précision 0,36) ; features locales sans contexte 3D large ;
Dice sur des blocs de 2 mm ; 40 patients seulement ; un seul ratio et un seul schéma de rééquilibrage testés.
