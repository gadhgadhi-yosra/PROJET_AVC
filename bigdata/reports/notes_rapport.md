# Notes de travail pour le rapport

Éléments relevés au fil des étapes, à reprendre dans `rapport.md`.

## Ingestion (étape 3) : temps d'exécution et gestion de la RAM

Machine de test : Windows 11, 8 cœurs logiques, 15,8 Go de RAM dont environ 3 Go libres au repos
(navigateur et éditeur ouverts), Spark 4.2.0 en mode `local[*]`, 40 patients.

| Configuration | Ingestion | Contrôle des lésions | Remarque |
|---|---|---|---|
| 1 partition par patient (40), 8 lectures NIfTI simultanées | 116,1 s | échec | worker Python tué faute de mémoire, sans trace Python |
| Contrôle seul en `local[2]` | - | 144 s | passe, mais lent : 2 cœurs pour tout le job |
| `PARALLELISME_NIFTI = 4` (4 partitions, patients alternés) | 47,0 s puis 35,6 s | 21 à 23 s | passe ; RAM libre minimale mesurée : 0,94 Go |

Points à expliquer :
- Les volumes SOOP sont stockés en float64 sur une grille de 370 × 528 × 528 : environ 780 Mo par
  volume une fois chargé. Nous lisons donc chaque volume par tranches de blocs le long de z
  (`dataobj[:, :, z0:z1]` avec `keep_file_open=True`) au lieu de le charger en entier.
- Le nombre de partitions du manifeste borne le nombre de workers Python qui lisent des NIfTI en même
  temps. Nous l'avons fixé à 4 (`PARALLELISME_NIFTI`, réglable) sans brider le reste de la session,
  qui garde ses 8 cœurs. Les patients sont distribués en alternance (`lignes[k::n]`) pour que les gros
  volumes d'un même centre, consécutifs dans le manifeste, ne tombent pas dans la même partition.
- La baisse de 116 s à 36-47 s n'est pas une mesure contrôlée : au deuxième passage, les fichiers
  étaient déjà dans le cache disque du système. Le benchmark propre (cache identique, plusieurs
  répétitions) est prévu à l'étape 10.
- Le faulthandler des workers Python est activé dans la configuration pour obtenir une trace en cas
  de plantage natif.

## Ingestion : contrôle de l'agrégation par blocs

- Grille d'environ 2 mm, bloc calculé par patient à partir de la taille des voxels (2×2×2 à 1 mm,
  4×4×4 pour SOOP, 2×1×2 pour R032 dont un axe est à 3 mm).
- `label = 1` si la proportion de lésion du bloc est supérieure ou égale à 0,5.
- Somme de `frac_lesion` × voxels par bloc = nombre de voxels de lésion d'origine pour les 40 patients
  (écart nul) ; aucune lésion ne disparaît au seuil 0,5 ; la plus petite (28 voxels) garde 3 blocs.
- 7 931 189 blocs, 24 Mo de Parquet partitionné par patient.

## Incident de l'étape 5 : fichier d'échange Windows et disque plein

Déroulé :
1. Premier calcul des features sur les 40 patients avec `spark.driver.memory = 6g` : terminé, mais la
   RAM libre est descendue à 0,03 Go. En mode local, toutes les tâches tournent dans la JVM du driver ;
   le tas peut donc grossir jusqu'à 6 Go alors que la machine n'a qu'environ 3 Go libres au repos.
2. Deuxième passage (comparaison des méthodes de voisinage, 5 méthodes x 3 répétitions) avec 4 Go : la
   RAM libre est tombée à 0,14 Go, puis le job a échoué avec `java.io.IOException: Espace insuffisant
   sur le disque`.
3. Diagnostic : les dossiers du projet ne pesaient qu'environ 1 Go (spark_tmp 0,55 Go). C'est le fichier
   d'échange de Windows, géré par le système, qui était passé à 27,6 Go pour compenser le manque de
   RAM, et avait consommé les quelque 22 Go libres du disque C:. Le fichier ne reprend sa taille qu'au
   redémarrage, ce qui n'était pas possible sur la machine de travail.

Facteurs aggravants identifiés dans notre code :
- la comparaison gardait les 5 DataFrames en mémoire : Spark conserve les fichiers de shuffle tant que
  le plan qui les a produits est référencé, et ne les supprime (ContextCleaner) qu'après un GC de la JVM ;
- la variante explode à 6 + 12 voisins émet 12 lignes par bloc, soit environ 95 millions de lignes
  à échanger.

Mesures prises :
- `spark.driver.memory` réduit à 2 Go (le tas de la JVM ne peut plus dépasser la RAM libre) ;
  `PARALLELISME_NIFTI` réduit à 2 ;
- vérification au démarrage de chaque script (`config.verifier_ressources`) : arrêt avec un message
  clair si l'espace libre du disque du projet passe sous `MIN_DISQUE_GO` (8 Go par défaut) ou la RAM
  disponible sous `MIN_RAM_GO` (1 Go) ; les deux seuils sont réglables par variable d'environnement ;
- `spark_tmp` vidé à l'arrêt de la session (y compris en cas d'erreur, via `atexit`) et au démarrage
  (restes d'une exécution interrompue) ;
- comparaison du voisinage : DataFrame reconstruit à chaque mesure, GC de la JVM demandé entre deux
  mesures, variante la plus lourde mesurée une seule fois.

Leçon pour la partie monitoring : surveiller la RAM et le disque de la machine, et pas seulement les
métriques de Spark ; un job qui « passe » en faisant grossir le fichier d'échange n'est pas sain.

## Monitoring : arrêt automatique déclenché par la surveillance (étape 5)

Après l'incident du fichier d'échange, nous avons ajouté un fil de surveillance (`config.Surveillance`),
démarré avec la session Spark : toutes les 5 s (`AVC_SURVEILLANCE_PERIODE_S`), il mesure l'espace
libre du disque du projet et la RAM disponible (psutil), garde les minimums observés et les écrit
dans le journal à l'arrêt. Sous un seuil, il annule les jobs puis arrête la session ; le script se
termine avec un message clair (code de sortie 2) au lieu d'une pile d'erreurs Py4J.

Cas réel, le 15 décembre à 23 h 48 :
- la comparaison des méthodes de voisinage (10 patients) venait de passer avec un minimum de
  1,61 Go de RAM disponible et 23,6 Go de disque ;
- une minute avant le calcul des features sur les 40 patients, un autre programme de la machine
  (compression d'un modèle ONNX, sans rapport avec le projet) a démarré et occupé 4,9 Go ;
- 20 s après le démarrage de Spark, la RAM disponible est tombée à 1,00 Go : la surveillance a
  annulé les jobs et arrêté le calcul, sans écrire de données partielles ; spark_tmp a été vidé ;
- sans ce garde-fou, le calcul aurait continué en poussant Windows à agrandir à nouveau son fichier
  d'échange, comme lors de l'incident précédent.

Première version de l'arrêt : interruption du fil principal (`_thread.interrupt_main`). Elle
tombait au milieu d'un échange Py4J et produisait des erreurs confuses (« reentrant call »,
connexion fermée). Version retenue : annuler les jobs puis arrêter la session depuis le fil de
surveillance ; l'appel en attente dans le fil principal échoue de lui-même et `config.lancer`
le transforme en message d'arrêt.

## Choix de la méthode de voisinage (étape 5)

Comparaison sur 10 patients (2 001 820 blocs, base mise en cache), 3 mesures par méthode exécutées
à tour de rôle ; les cinq méthodes donnent exactement les mêmes sommes de contrôle.

| Méthode | Médiane | Exchange | Sort | Window | SortMergeJoin |
|---|---|---|---|---|---|
| fenêtres, 6 voisins | 7,4 s | 3 | 3 | 3 | 0 |
| explode + agrégation + jointure, 6 voisins | 5,8 s | 2 | 2 | 0 | 1 |
| 6 jointures successives | 13,5 s | 7 | 7 | 0 | 6 |
| fenêtres, 6 + 12 voisins | 6,9 s | 3 | 3 | 3 | 0 |
| explode + agrégation + jointure, 6 + 12 voisins | 7,2 s (1 mesure) | 2 | 2 | 0 | 1 |

- Les 6 jointures successives sont les plus coûteuses : 7 shuffles et 6 tris de la table entière.
- Pour 6 voisins seulement, explode est un peu plus rapide (un seul shuffle de 6 lignes par bloc, en
  partie réduit par l'agrégation partielle).
- Pour le besoin réel (6 + 12 voisins), les fenêtres sont au niveau d'explode sur 10 patients, et
  deux fois plus rapides sur 40 patients (27,8 s contre 60 s, une mesure de chaque avant l'incident) :
  explode fait alors passer 12 lignes par bloc dans le shuffle (environ 95 millions de lignes), alors
  que les fenêtres ne déplacent que la table elle-même, trois fois. Nous gardons les fenêtres.
- explain() a aussi révélé un défaut : ajoutées par des `withColumn` successifs, les fenêtres
  produisaient 6 opérateurs Window et 6 shuffles ; posées dans un seul `select`, Spark les regroupe
  par partitionnement et il n'en reste que 3 (vérifié par un test).

## Surcoût fixe par job Spark sur la machine de test

Mesuré sous pression mémoire (après l'incident ci-dessus), sur des données minuscules :

| Opération | Médiane (5 essais) |
|---|---|
| `range(10).count()` | 1,11 s (max 14,3 s) |
| petit `groupBy` avec 16 partitions de shuffle | 0,94 s |
| même requête avec 2 partitions de shuffle | 0,66 s |
| écriture Parquet de 10 lignes | 1,64 s |
| `saveAsTextFile` d'une ligne | 4,60 s |

Conséquence : le coût des algorithmes itératifs de Spark ML (un job par itération pour la régression
logistique et le GBT) est dominé par le nombre de jobs et non par le volume de données. Une validation
croisée sur 240 lignes de test a pris 300 s. La taille de la grille d'hyperparamètres doit être choisie
en conséquence (voir étape 6).

## Exploration (étape 4)

- Déséquilibre : 2,01 % de blocs de lésion, soit 49 blocs sains pour 1 ; de 0,001 % à 23,35 % selon
  le patient (médiane 0,75 %).
- Taille des lésions : médiane 9,7 mL ; 9 patients sous 1 mL, 12 entre 1 et 10 mL, 14 entre 10 et
  50 mL, 5 au-delà de 50 mL (max 290 mL).
- Intensités : la médiane d'intensité brute varie d'un facteur 58 entre patients (43,8 pour R032,
  2 540 pour R001). Rapport dispersion entre patients / dispersion intra-patient : 1,75 en brut,
  0,06 après z-score par patient. Ce sont ces écarts qui justifient la normalisation par patient.
- Après z-score, les blocs de lésion sont nettement plus sombres (z moyen -0,51 contre +0,01 pour le
  tissu sain), conformément à l'hypo-intensité des lésions chroniques en T1.
- Temps de l'exploration complète : 39 s.

## Features et découpage (étape 5, 40 patients)

Source : `logs/projet.log` (passages de 00 h 28 et de 12 h 37), `reports/bilan_split.csv`, `reports/features_par_classe.csv`,
`data/split_patients.csv`, `data/features/echantillonnage.json`.

- 13 features par bloc, calculées sur la grille complète (7 931 189 blocs) avant tout sous-échantillonnage : intensité normalisée par patient, moyenne/écart-type/contraste des 6 voisins, moyenne/contraste à rayon 2, nombre de voisins, asymétrie (bloc et moyenne des voisins) avec le symétrique par rapport au plan médian, positions relatives (latérale, antéro-postérieure, inféro-supérieure), fraction de cerveau.
- Calcul des features de la grille complète : 110,8 s (écriture Parquet comprise, passage de 00 h 28) ; 92,8 s au passage final, avec le voisinage en cache (84 à 111 s selon les passages sans cache).
- Aucune valeur nulle ni NaN (contrôle sur les trois tables).
- Découpage par patient, stratifié sur la classe de volume de lésion (graine 42) :

| Classe de volume | Train | Test |
|---|---|---|
| 0 (< 1 mL) | 6 | 3 |
| 1 (1 à 10 mL) | 8 | 4 |
| 2 (10 à 50 mL) | 10 | 4 |
| 3 (≥ 50 mL) | 3 | 2 |
| Total | 27 (plis 9/9/9) | 13 |

- Aucun patient commun entre train et test (vérifié sur les dossiers de partition).

| Jeu | Patients | Blocs | Blocs de lésion | % lésion |
|---|---|---|---|---|
| Train avant sous-échantillonnage | 27 | 5 229 785 | 117 606 | 2,25 |
| Train après sous-échantillonnage (3 sains : 1 lésion) | 27 | 471 152 | 117 606 | 24,96 |
| Test (non modifié) | 13 | 2 701 404 | 41 959 | 1,55 |

- Fraction de blocs sains gardée dans le train : 0,0690 (`sampleBy`, graine 42). Tous les blocs de lésion sont gardés.
- Moyennes par classe sur le test (sain / lésion) : int_norm 0,009 / -0,564 ; asym 0,017 / -1,106 ; asym_moy6 0,017 / -1,063 ; pos_lateral 0,380 / 0,505 ; std6 0,389 / 0,302. Les lésions sont hypo-intenses en T1 et asymétriques, ce qui justifie la feature d'asymétrie.

## Spark ML (étape 6, 40 patients, grille complète)

Sources : `reports/resultats_modeles.csv`, `reports/dice_par_patient.csv`, `reports/importance_features.csv`,
`models/meilleur_modele.json`, `logs/modelisation_40_b.log`. Figures 06 et 07.

- Pipeline : `Ecreteur` (Transformer personnalisé, écrête les features normalisées à ±5) → VectorAssembler → StandardScaler → classifieur.
- CrossValidator à 3 plis **par patient** (`foldCol`), métrique AUC PR. Grilles : LR regParam {0,001 ; 0,01 ; 0,1} × elasticNet {0 ; 0,5} ; RF numTrees {50 ; 100} × maxDepth {8 ; 12} ; GBT maxIter {30 ; 60} × maxDepth {4 ; 6}.
- Seuil de décision réglé **hors pli** : pour chaque pli, modèle entraîné sur les 2 autres plis (sous-échantillonnés) et appliqué à tous les blocs des patients du pli (distribution réelle). Le seuil retenu maximise le Dice global de ces prédictions. Le test n'est jamais utilisé.
- Meilleurs paramètres : LR regParam 0,001, elasticNet 0,5 ; RF 100 arbres, profondeur 12 ; GBT 60 itérations, profondeur 6.

| Modèle | AUC PR (CV) | Seuil hors pli | Dice hors pli | Dice test | Dice moyen/patient | Précision | Rappel | AUC ROC | AUC PR test | Durée CV |
|---|---|---|---|---|---|---|---|---|---|---|
| LR | 0,7306 | 0,704 | 0,3381 | 0,3126 | 0,1724 | 0,2752 | 0,3616 | 0,8800 | 0,2940 | 269 s |
| RF | 0,7848 | 0,701 | 0,4215 | 0,4018 | 0,2328 | 0,3573 | 0,4589 | 0,9070 | 0,3579 | 826 s |
| GBT | 0,7739 | 0,816 | 0,4236 | 0,4064 | 0,2258 | 0,3899 | 0,4244 | 0,9012 | 0,3734 | 465 s |

- Modèle sauvegardé : RandomForest (choix sur la CV seule ; GBT légèrement meilleur sur le test mais on ne choisit pas sur le test).
- Comparaison des seuils pour RF : 0,5 → Dice 0,3163 ; corrigé du sous-échantillonnage 1/(1+f) = 0,935 → 0,2649 ; hors pli 0,701 → 0,4018. Pour GBT : 0,2889 / 0,3778 / 0,4064.
- L'AUC PR de CV (plis à 25 % de lésion) n'est pas comparable à celle du test (1,55 %) : l'AUC PR dépend de la prévalence.
- Dice par patient (RF, hors pli) selon le volume de lésion : 6 patients < 2 mL → moyenne 0,0158 ; 7 patients ≥ 9,9 mL → moyenne 0,4189 (min 0,1359, max 0,7706).
- Importances RF : asym_moy6 0,300 ; asym 0,126 ; std6 0,116 ; pos_is 0,110 ; pos_lateral 0,101 ; contraste_r2 0,068 ; int_norm 0,034.
- Incident mémoire : `OutOfMemoryError: Java heap space` pendant la CV de RandomForest avec le réglage par défaut `maxMemoryInMB=256` (8 tâches × 256 Mo ≈ tout le tas de 2 Go). Corrigé par `maxMemoryInMB=64` sans augmenter la mémoire du driver.
- Robustesse : point de reprise par modèle (`models/reprise`) ; la surveillance a arrêté le calcul 31 fois au total pendant la nuit (RAM prise par un autre processus), sans perte du travail déjà fait sur LR.

### Les fenêtres étaient-elles calculées deux fois ? (vérification et cache du voisinage)

Source : `reports/cache_voisinage.csv`, plans exécutés `reports/plans/features_execute_sans_cache.txt` et `features_execute_avec_cache.txt` (texte du plan lu dans l'API REST de l'interface Spark après exécution, plan final AQE).

- Question : le plan des features compte 6 Window pour 3 fenêtres. L'auto-jointure de symétrie a deux branches qui partent du même DataFrame de voisinage. Spark réutilise-t-il le calcul, ou le refait-il ?
- Plan exécuté sans cache :
  - chaque branche contient ses 3 Window : 6 opérateurs différents (numéros 21, 26, 30 et 52, 58, 64), chacun au-dessus de son propre shuffle (`ShuffleQueryStage`) ;
  - seul le shuffle de départ est réutilisé (`ReusedExchange`). Le voisinage est donc bien calculé deux fois, avec 3 shuffles de plus (484 à 726 Mio chacun dans la 2e branche).
- Correction : `features_en_cache` met le voisinage en cache (`persist(MEMORY_AND_DISK)`) avant les repères et la symétrie, et le libère à la fin du bloc `with`. Elle est utilisée par l'étape 5 et par le streaming.
- Plan exécuté avec cache :
  - les 3 Window sont dans le sous-plan en cache (`InMemoryRelation`). Ce sous-plan est affiché sous chaque lecture du cache, mais avec les mêmes numéros d'opérateurs (23, 28, 32) : il est calculé une seule fois ;
  - les deux branches lisent le cache (`TableCacheQueryStage`). Hors du cache, le plan ne compte plus aucune Window.
- Mesure sur les 40 patients (7 931 189 blocs). Les deux variantes sont exécutées à tour de rôle, 3 fois chacune, avec une écriture `noop` (tout le calcul, sans écriture disque). Résultat identique, vérifié sur la somme de chaque feature et le nombre de lignes.

| Variante | Durée médiane | Durées | Tâches | Window (plan exécuté) |
|---|---|---|---|---|
| Sans cache | 45,6 s | 45,6 / 46,4 / 42,6 | 382 | 6 |
| Voisinage en cache | 36,6 s | 39,4 / 36,6 / 36,5 | 616 | 3 (une seule fois) |

- Gain : ×1,25, soit 9 s (environ −20 %). Le cache lance plus de tâches (construction du cache, puis lectures), mais chaque bloc n'est trié et redistribué qu'une fois par fenêtre.
- Le plan sans cache reste écrit dans `reports/plans/features_complet.txt` pour comparaison. Le plan réellement utilisé est dans `features_complet_cache.txt`.

## Spark avancé (étape 7, 40 patients)

Source : `reports/spark_avance.csv` / `.md`, plans dans `reports/plans/avance_*.txt`. 7 931 189 blocs, médiane de 3 mesures à tour de rôle. Toutes les variantes donnent le même résultat (comparaison à 1e-9 près).

| Expérience | Variante | Durée médiane | Tâches | Plan |
|---|---|---|---|---|
| Jointure avec la table patients | broadcast | 1,14 s | 18 | BroadcastHashJoin, 2 Exchange (dont la diffusion), 0 Sort |
| | sort-merge (seuils de diffusion à -1) | 2,99 s | 50 | SortMergeJoin, 3 Exchange, 2 Sort |
| Agrégation, 200 partitions de shuffle | AQE activé | 1,31 s | 27 | partitions fusionnées à l'exécution (AQEShuffleRead coalesced) |
| | AQE désactivé | 6,30 s | 408 | 200 tâches par étape de shuffle |
| Filtre sur un patient | sur la colonne de partition | 0,12 s | 3 | `PartitionFilters: [patient_id = sub-r001s014]` |
| | prédicat mixte `patient_id = p OR x < 0` | 0,25 s | 17 | aucun PartitionFilters, tous les fichiers lus |
| log1p de l'intensité | fonction native | 0,34 s | 17 | expression Catalyst |
| | Pandas UDF (Arrow) | 9,64 s | 17 | ArrowEvalPython |
| | UDF Python | 12,42 s | 17 | BatchEvalPython |

- Fenêtres (rappel de l'étape 5) : sans cache, le plan des features complètes compte 22 Exchange, 8 Sort, 6 Window, 1 SortMergeJoin (symétrie) et 8 BroadcastHashJoin (statistiques et repères par patient). Avec le voisinage en cache (`features_complet_cache.txt`), il ne reste hors du cache que 8 Exchange, 2 Sort, 0 Window, 1 SortMergeJoin et 4 BroadcastHashJoin (voir la section sur le cache du voisinage).
- Points à retenir :
  - la fonction native est 28 fois plus rapide que la Pandas UDF. Une UDF ne se justifie que pour ce que Spark ne sait pas faire : ici, la lecture des NIfTI avec nibabel (`mapInPandas` à l'ingestion) ;
  - sur 3 patients, la Pandas UDF (3,82 s) était plus lente que l'UDF Python (3,46 s) : le démarrage des workers Python domine sur un petit volume ;
  - l'élagage montre surtout son effet en nombre de tâches et de fichiers. La table ne fait que 24 Mo, donc le gain en temps reste faible.
- Méthode : avec AQE, le plan formaté après exécution contient le plan final et le plan initial. Les opérateurs sont comptés sur le plan final seulement.

## Structured Streaming et monitoring (étapes 8 et 9)

Sources : `reports/streaming_segmentations.csv`, `reports/streaming_fenetres.csv`, `reports/streaming_progression.csv`,
`reports/monitoring.md`, `logs/streaming_progression.jsonl`, `logs/alertes.jsonl`, `logs/streaming_6.log`. Figure 08.

- Simulateur : 6 sujets ATLAS **hors des 40 patients** du projet (jamais vus par le modèle), tirés avec la graine 42, avec au moins une lésion de 50 mL ou plus. Un fichier JSON par IRM, toutes les 8 s, écrit dans un dossier temporaire puis renommé (écriture atomique). Heures d'acquisition 08:00, 08:04, ..., 08:16, et une IRM en retard datée de 08:01, déposée en dernier.
- Requête « segmentation » : source fichiers JSON, `maxFilesPerTrigger = 1`, `foreachBatch`. Ingestion (même code que l'étape 3), features (même code que l'étape 5), modèle sauvegardé et seuil hors pli, Dice contre le masque, alerte. Checkpoint dédié.
- Requête « agregats » : source Parquet des résultats, jointure stream-statique avec la table des 1 453 sujets ATLAS (centre, délai depuis l'AVC), `withWatermark("horodatage", "5 minutes")`, fenêtre de 10 min, mode update, `foreachBatch`. Checkpoint dédié.
- 6 IRM (1 083 386 blocs) traitées en 144 s (passage final, après le cache du voisinage et l'écriture idempotente ; 129 s lors d'un passage antérieur, 143 s juste avant ces corrections). Durée médiane d'un lot : 22,9 s (segmentation), 9,6 s (agrégation). Le cache du voisinage n'apporte pas de gain mesurable sur une seule IRM (médiane 22,9 s contre 21,7 s juste avant) : à cette taille, le surcoût fixe des jobs domine.

| IRM | Acquisition | Lésion réelle (mL) | Prédite (mL) | Dice | Alerte |
|---|---|---|---|---|---|
| sub-r048s025 | 08:00 | 158,4 | 185,7 | 0,816 | oui |
| sub-soop0381 | 08:04 | 65,9 | 78,1 | 0,611 | oui |
| sub-r067s020 | 08:08 | 9,8 | 22,9 | 0,032 | non |
| sub-r005s046 | 08:12 | 81,1 | 90,1 | 0,618 | oui |
| sub-r057s043 | 08:16 | 43,8 | 51,6 | 0,687 | oui (au-dessus du seuil par excès) |
| sub-r050s015 | 08:01 (en retard) | 0,3 | 5,3 | 0,000 | non |

- Dice moyen 0,4606 sur ces 6 IRM. Il est plus élevé qu'à l'étape 6 car 4 IRM sur 6 ont une lésion de plus de 40 mL.
- Fenêtres : [08:00, 08:10) → 3 IRM, 3 centres, 2 alertes, Dice moyen 0,486 ; [08:10, 08:20) → 2 IRM, 2 centres, 2 alertes, Dice moyen 0,652.
- Watermark : l'IRM de 08:01 arrive quand le watermark vaut 08:11 (max 08:16 - 5 min). La fenêtre [08:00, 08:10) est déjà sortie de l'état, donc la ligne est écartée (`numRowsDroppedByWatermark = 1`, lot 10 de l'agrégation). Elle est quand même segmentée par la première requête.
- Monitoring :
  - `StreamingQueryListener` qui écrit chaque `lastProgress` en JSON (17 lots : 6 de segmentation, 11 d'agrégation) ;
  - 4 alertes dans `logs/alertes.jsonl` ;
  - la surveillance des ressources tourne aussi pendant le streaming (RAM disponible minimale observée : 1,95 Go pendant le passage final).
- Constat : les lots sans donnée (5 lots, 6,7 à 12,1 s) ne servent qu'à faire avancer le watermark. Une ligne agrégée coûte environ 10 s, à cause du surcoût fixe par job de la machine.
- Défauts trouvés pendant les essais et corrigés :
  - Transformer enregistré sous `__main__.Ecreteur` (non rechargeable hors du script d'entraînement) ;
  - décalage d'une heure des heures d'événement (heure locale naïve relue en UTC) ;
  - centre absent des alertes.
- Écriture idempotente (correction ajoutée après coup) : avec `foreachBatch`, Spark garantit seulement « au moins une fois ». Après une panne, un lot commencé mais non validé dans le checkpoint est rejoué avec le même `batchId`. Les écritures en `append` l'auraient écrit deux fois. Désormais :
  - chaque lot est écrit dans un fichier au nom fixe, `lot_<batchId>.parquet`. Spark l'écrit d'abord dans `data/streaming/_provisoire/`, puis `os.replace` le met en place, en remplaçant l'ancien. C'est valable pour les résultats par IRM comme pour les fenêtres ;
  - un dossier « un lot = un dossier écrasé » ne suffisait pas pour les résultats. Ce dossier est la source de la requête « agregats ». Spark donne de nouveaux noms de fichiers à chaque écriture, et la source fichiers ne retient que les chemins déjà lus. Le lot rejoué aurait donc été relu, et compté deux fois dans les agrégats ;
  - les blocs d'une IRM vont dans `voxels/lot_<batchId>`, écrasé à chaque écriture. Un lot dont le fichier de résultat existe déjà est sauté. Une alerte déjà enregistrée pour la même IRM (même patient, même heure d'acquisition) n'est pas réécrite ;
  - le test le vérifie par une vraie reprise sur checkpoint. Une requête `availableNow` écrit un lot de 2 lignes, et une 2e requête lit la sortie comme source fichiers. On efface ensuite le commit du lot 0, puis on relance : Spark rejoue le lot 0 (`batchId` reçus `[0, 0]`), mais il reste un seul fichier, avec 2 lignes. La requête en aval a vu chaque ligne une seule fois (`tests/test_streaming.py`).

## Optimisation et benchmark (étape 10, 10 patients, 3 répétitions)

Source : `reports/benchmark.csv`, `reports/benchmark.md`, figure `reports/figures/09_benchmark_optimisation.png`. Les 10 premiers patients (ordre alphabétique) donnent 2 001 820 blocs. La valeur retenue est la médiane de 3 répétitions, avec la mémoire driver à 2g. Les valeurs ci-dessous sont celles du passage final de `run_all.py` (16 décembre, 12 h 10). Le passage de 09 h 20 donnait les mêmes conclusions avec des durées un peu différentes (cache 12,99 → 7,91 s ; 200 partitions sans AQE 71,75 s contre 5,28 s ; écriture 9,40 s contre 2,43 s).

| Expérience | Variante | Durée médiane (s) | Détail |
|---|---|---|---|
| Cache | sans cache | 14,87 | |
| Cache | persist MEMORY_AND_DISK (retenu, = `cache()`) | 7,73 | 57,6 Mo en mémoire |
| Cache | persist DISK_ONLY | 8,11 | 57,6 Mo sur disque |
| Partitions de shuffle | 200, AQE désactivé | 53,84 | 1053 tâches |
| Partitions de shuffle | 16, AQE désactivé | 4,48 | 133 tâches |
| Partitions de shuffle | 4, AQE désactivé | 4,40 | 73 tâches |
| Partitions de shuffle | 200, AQE activé | 6,82 | 157 tâches |
| Partitions de shuffle | 16, AQE activé (config du projet) | 4,67 | 189 tâches |
| Écriture partitionBy(patient_id) | sans repartition | 5,01 | 80 fichiers, 13,1 Mo |
| Écriture partitionBy(patient_id) | repartition(patient_id) | 2,00 | 10 fichiers, 6,5 Mo |

Points à commenter :
- **Cache** : il donne un gain de x1,92 (14,87 → 7,73 s) sur trois actions qui relisent les features de fenêtre. DISK_ONLY est très proche (8,11 s) : ce n'est pas un écart significatif (lors d'un passage antérieur, DISK_ONLY était au contraire un peu devant : 6,89 s contre 7,91 s). Le fichier reste probablement dans le cache disque de Windows. Nous gardons `cache()` (MEMORY_AND_DISK), qui est le réglage du code.
- **Piège découvert** : dans la première version, deux des trois actions ne lisaient que `label` ou `int_norm`. Catalyst élaguait alors les fenêtres inutiles et le cache *ralentissait* le calcul (6,17 s sans cache contre 8,46 s avec), car il force le calcul de toutes les colonnes. Un cache n'est utile que si les actions suivantes réutilisent réellement le calcul coûteux.
- **Partitions** : 200 partitions sans AQE donnent un calcul 11,5 fois plus lent que le réglage du projet. Le surcoût est d'environ 54 ms par tâche supplémentaire ((53,84 − 4,48) / (1053 − 133)), ce qui est cohérent avec le surcoût fixe par tâche relevé à l'étape 5. Avec AQE, 200 partitions coalescées restent à 6,82 s. 4 partitions ne sont pas plus lentes que 16 : sur 2 M lignes, chaque partition reste petite et ce sont les tâches qui coûtent, pas le manque de parallélisme. L'écart ne serait visible que sur un volume plus grand.
- **Écriture** : sans repartition, chacune des 8 partitions écrit un fichier par patient rencontré (8 x 10 = 80 fichiers). Avec `repartition("patient_id")`, on obtient un fichier par patient. L'écriture est 2,5 fois plus rapide et le volume est divisé par deux, car la compression est meilleure sur des fichiers plus gros.
- **Mémoire** (rappels des sections précédentes) : driver à 2g, PARALLELISME_NIFTI à 2, incident du fichier d'échange, `maxMemoryInMB=64` pour les forêts (correction de l'OOM). Pendant ce benchmark, la surveillance a arrêté le script 71 fois (30 + 30 + 11) parce que la RAM libre tombait sous 1 Go. Ajout d'un point de reprise par expérience, et d'un essai temporaire à 1g (remplacé par la mesure finale à 2g, une fois la RAM revenue).
