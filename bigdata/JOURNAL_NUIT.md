# Journal de la nuit du 15 au 16 décembre 2026

## Bilan (16 décembre, 13 h)

- **Pipeline complet exécuté** (`run_all.py`), en deux morceaux à cause d'un redémarrage puis d'une extinction du PC. Les points de reprise ont évité de refaire LR et RF. Toutes les étapes réussissent.
- **Données** : 40 patients, 7 931 189 blocs, 2,01 % de lésion. Train 27 patients (471 152 blocs après sous-échantillonnage), test 13 patients (1,55 % de lésion).
- **Modèles** (test, seuil réglé hors pli) : RandomForest retenu sur l'AUC PR de CV (0,7848) ; Dice 0,4018, Dice moyen par patient 0,2328, AUC ROC 0,907. GBT : Dice 0,4064. Résultats identiques d'un passage à l'autre.
- **Streaming** : 6 IRM jamais vues en 144 s, Dice moyen 0,46, 4 alertes, IRM en retard écartée par le watermark. Les écritures sont désormais **idempotentes** (un fichier `lot_<batchId>.parquet` par lot, remplacé s'il est rejoué), et c'est testé par une vraie reprise sur checkpoint.
- **Features** : vérifié sur le plan exécuté, les 3 fenêtres étaient calculées deux fois (une fois par branche de l'auto-jointure de symétrie). Le voisinage est maintenant mis en cache : 45,6 s → 36,6 s sur 40 patients, pour un résultat identique.
- **Benchmark (10 patients)** : cache x1,92 ; 200 partitions sans AQE 11,5 fois plus lentes que le réglage du projet ; `repartition` avant `partitionBy` : 10 fichiers au lieu de 80, 2,5 fois plus rapide.
- **Tests** : 50 réussis (46 + 4 nouveaux). Notebook ré-exécuté sans erreur avec les rapports finaux.
- **Incidents de la nuit** : fichier d'échange Windows qui remplit le disque (driver ramené à 2g), arrêts de la surveillance RAM (relances automatiques), redémarrage et extinction du PC (reprise depuis les points de sauvegarde). Rien n'a été perdu.
- **Soutenance** : fiches dans `soutenance/` (commune + une par personne), textes d'oral ligne par ligne `oral_<prénom>.md` et leurs PDF dans `soutenance/pdf/`.

---

## 23 h 59 — Étape 1 : attente des ressources

- Attendu : fin du processus `selfhealing.models.compress` et RAM disponible > 2,5 Go.
- Constaté : le processus n'existe plus ; RAM disponible 4,61 Go ; disque libre 24,2 Go.
- Décision : on peut commencer. Seuils de surveillance inchangés (8 Go de disque, 1 Go de RAM).

## 00 h 15 — Étape 2 : tests Spark (`pytest -m spark`)

- Attendu : 16 tests verts, en 5 à 10 min (environ 1 s de surcoût par job Spark sur cette machine).
- Obtenu : 8 réussis, 8 échoués, en 493 s. Ce n'est pas un bug de code. À 00:08:11, la surveillance a vu la RAM libre à 0,57 Go (seuil 1 Go). Elle a annulé les jobs puis arrêté la session. Les 8 tests suivants ont échoué faute de session (`'NoneType' object has no attribute 'sc'`).
- Cause : un autre processus Python 3.11 (`pytest ml/tests/...`, hors projet bigdata) a démarré pendant les tests. Je n'y touche pas.
- **Arrêt d'urgence simplifié : il a bien fonctionné.** Pas de blocage ni de trace Py4J en boucle : annulation, arrêt, puis échec propre des tests restants.
- Décision : relancer seulement les 8 tests échoués, sans baisser les seuils.
- 00 h 18 : relance des 8 tests : 9 réussis (6 tests + 3 de test_modelisation), 2 échoués. À 00:14:08, nouvel arrêt par la surveillance (RAM 0,99 Go). Un nouveau job SelfHealing (`selfhealing.models.dinov2_probe`, ~3 Go avec ses workers) a démarré. Je n'y touche pas. L'arrêt simplifié a encore fonctionné proprement.
- Décision : chaque calcul Spark passe désormais par un petit script d'attente. Il attend 2,5 Go de RAM libre (contrôle toutes les 30 s), lance la commande et la relance si elle sort avec le code 2 (arrêt par la surveillance). Seuils inchangés.
- Pour pytest, un arrêt par la surveillance ne donne pas le code 2 (les tests échouent). Il faut donc relire le résultat et relancer à la main les tests échoués.

## 00 h 25 — Code écrit pendant les attentes (non encore exécuté sur Spark)

- `src/simulateur.py`, `src/streaming.py`, `src/monitoring.py`, `src/optimisation.py`, `run_all.py`, `tests/test_streaming.py` (6 tests : 5 sans Spark, verts ; 1 avec Spark).
- Hook `pytest_sessionfinish` dans `conftest.py` : un arrêt par la surveillance pendant les tests donne le code 2, donc le script d'attente relance.
- Choix du streaming : les IRM simulées sont des sujets ATLAS **hors des 40 du manifeste**. Le modèle ne les a jamais vues, c'est une vraie évaluation hors échantillon. On écarte les volumes de plus de 16 M de voxels (SOOP, ~800 Mo) pour tenir dans la RAM disponible. Option plus simple envisagée : rejouer des patients du test, mais 13 patients seulement et déjà utilisés pour les métriques.
- Les métadonnées de chaque lot sont collectées sur le driver (une ligne par IRM). Les voxels ne le sont jamais.

## Étape 3 — features sur les 40 patients : attentes

- 7 931 189 blocs en entrée (table voxels), même nombre en sortie de `features/complet`, aucune valeur nulle.
- Découpage stratifié par classe de volume : ~27 patients en train (plis 9/9/9) et ~13 en test, sans patient commun.
- Train sous-échantillonné : ~25 % de blocs de lésion (ratio 3:1). Test : distribution réelle, ~1,5 à 2 % de lésion.
- Asymétrie moyenne nettement négative pour la lésion (~ -1) et proche de 0 pour le sain, comme lors du premier passage.
- Durée : quelques minutes (fenêtres sur ~8 M de lignes, ~28 s mesurés pour le voisinage seul).

## 00 h 25 — Étape 2 terminée : tests Spark

- Essai 1 de la dernière relance : 3 échecs, arrêt par la surveillance. Le hook a bien renvoyé le code 2 et le script a relancé après 60 s. Essai 2 (RAM 3,96 Go) : 3 réussis.
- Bilan : les 16 tests Spark d'origine et le nouveau test du streaming ont tous réussi, sur trois passages. Aucun n'a échoué à cause du code ; tous les échecs venaient d'arrêts de la surveillance (RAM prise par SelfHealing). Je relancerai la suite complète en fin de nuit.

## 00 h 30 — Étape 3 terminée : features sur les 40 patients

- Essai 1 (00:24) : arrêté par la surveillance après 40 s (RAM 0,85 Go, SelfHealing). Code 2, relance automatique 60 s plus tard. **L'arrêt simplifié a fonctionné** : annulation, arrêt, spark_tmp vidé (84 Mo), aucun blocage.
- Essai 2 : réussi. Features de la grille complète en 110,8 s, 4 min 30 s au total.
- Résultats comparés aux attentes :
  - 7 931 189 blocs dans `features/complet`. Train avant sous-échantillonnage 5 229 785 + test 2 701 404 = 7 931 189 : aucun bloc perdu ni dupliqué. ✔
  - 27 patients en train (plis 9/9/9), 13 en test. Dossiers de partition comparés : **0 patient commun** entre train et test. ✔
  - Train : 2,25 % de lésion avant, 24,96 % après sous-échantillonnage (fraction de sains gardée 0,0690). Toutes les lésions sont gardées (117 606). ✔
  - Test non modifié : 1,55 % de lésion (41 959 blocs). ✔
  - Aucune valeur nulle ni NaN dans les 13 features (contrôle ajouté pour NaN, `isNull` ne les voit pas). ✔
  - Moyennes sur le test, lésion vs sain : int_norm -0,564 vs 0,009 ; asym -1,106 vs 0,017 ; asym_moy6 -1,063 vs 0,017 ; pos_lateral 0,505 vs 0,380. Conforme aux attentes : lésion hypo-intense en T1 et asymétrique, plutôt latérale.
- Fuite possible ? Les features n'utilisent pas le label. La normalisation est par patient et n'utilise que l'intensité. Le découpage est fait avant le sous-échantillonnage. Rien à signaler.
- Correction : `lancer()` arrête maintenant Spark explicitement à la fin normale du script. Une erreur Py4J « ConnectionReset » apparaissait à la fermeture d'un script de contrôle quand l'arrêt était laissé à atexit.

## Étape 4a — Spark ML (40 patients, grille complète, 3 plis) : attentes

- Grille : LR 6 combinaisons, RF 4, GBT 4, chacune sur 3 plis par patient, puis réentraînement et 3 entraînements hors pli pour le seuil. Durée attendue : 1 à 2 h.
- Sur le test (1,55 % de lésion), avec des features locales sur des blocs de 2 mm :
  - AUC ROC élevée (0,90 à 0,97) ;
  - AUC PR modeste (0,3 à 0,5) ;
  - Dice moyen par patient entre 0,2 et 0,5 ;
  - RF et GBT meilleurs que LR.
- Un Dice > 0,7 ou une AUC PR > 0,8 serait suspect pour cette approche bloc par bloc : il faudrait alors chercher une fuite.
- Le seuil hors pli devrait dépasser 0,5 : le train a 25 % de lésion contre 1,5 à 2 % en réalité, donc les probabilités sont surestimées.
- 00 h 40 : pendant l'étape 6, ajout d'un point de reprise par modèle (`models/reprise/<modèle>`). Il contient le modèle, les résultats de test et le bilan de CV, avec une signature (grille, taille du train, plis, graine). Si la surveillance arrête le calcul au bout d'une heure, la relance saute les modèles déjà faits. Le dossier est supprimé à la fin d'un passage complet. Test ajouté : signature différente, donc pas de reprise. Le passage en cours a démarré avec l'ancien code ; la reprise ne servira qu'en cas de relance.

## 03 h 05 — Étape 4a : premier passage de l'étape 6 en échec

- Le script d'attente a fait 22 essais entre 00:30 et 03:01. 21 arrêts par la surveillance (RAM < 1 Go ; SelfHealing `dinov2_probe` occupe 3 à 5 Go par moments). **L'arrêt simplifié a fonctionné à chaque fois**, sans blocage ni processus orphelin.
- Le point de reprise a servi. LogisticRegression a été terminée à l'essai 19 (CV 269 s, AUC PR en CV 0,7306, régularisation 0,001, elasticNet 0,5 ; seuil hors pli 0,704, Dice hors pli 0,3381). Elle a été reprise aux essais 20 à 22 sans être recalculée.
- Essai 22 : échec réel (code 1) dans la CV de RandomForest, `java.lang.OutOfMemoryError: Java heap space`.
- Analyse : en mode local, les 8 tâches construisent chacune des histogrammes de coupure pouvant aller jusqu'à `maxMemoryInMB` (256 Mo par défaut). Cela fait jusqu'à 2 Go en même temps, soit tout le tas du driver.
- Options :
  - (a) driver à 3 ou 4 Go : refusé, c'est ce qui a fait gonfler le fichier d'échange ;
  - (b) réduire la grille : refusé, la grille complète est demandée ;
  - (c) `maxMemoryInMB=64` pour RF et GBT : plus de passes sur les données, mémoire bornée à ~512 Mo. **Choix (c)**, l'option la plus simple et la plus sûre. Le modèle est le même, seul l'ordre de traitement des nœuds change.
- Relance avec le même script d'attente. LR sera reprise depuis le point de reprise : sa signature ne dépend pas de ce réglage, et LR n'est pas concernée.

## 04 h 10 — Étape 4a terminée : Spark ML sur 40 patients

- Relance de 03:05 : 11 essais. 10 arrêts par la surveillance (RAM), tous propres ; **plus aucun OutOfMemoryError** avec `maxMemoryInMB=64`. Essai 11 complet entre 03:33 et 04:07 : CV RF 826 s, seuil hors pli RF 412 s, CV GBT 465 s, seuil GBT 162 s. LR reprise depuis le point de reprise, qui a ensuite été supprimé.
- Résultats sur les 13 patients de test (1,55 % de lésion), seuil réglé hors pli :

| Modèle | AUC PR CV | Seuil hors pli | Dice global | Dice moyen/patient | AUC ROC | AUC PR test |
|---|---|---|---|---|---|---|
| LR | 0,7306 | 0,704 | 0,3126 | 0,1724 | 0,8800 | 0,2940 |
| RF | 0,7848 | 0,701 | 0,4018 | 0,2328 | 0,9070 | 0,3579 |
| GBT | 0,7739 | 0,816 | 0,4064 | 0,2258 | 0,9012 | 0,3734 |

- Modèle retenu : **RandomForest (100 arbres, profondeur 12)**, choisi sur l'AUC PR de validation croisée uniquement. GBT est très légèrement meilleur sur le test (Dice 0,406 contre 0,402) ; le choisir pour ça serait régler sur le test. On garde RF.
- Comparaison avec les attentes : tout est dans les fourchettes prévues (AUC ROC 0,88-0,91 ; AUC PR 0,29-0,37 ; Dice 0,31-0,41). Rien de « trop beau ».
- Écart CV / test sur l'AUC PR (0,78 contre 0,36) : ce n'est pas du surapprentissage. L'AUC PR dépend de la prévalence ; la CV est évaluée sur des plis sous-échantillonnés (25 % de lésion), le test sur la distribution réelle (1,55 %).
- Seuil « corrigé » 1/(1+f) = 0,935 : moins bon pour LR et RF (Dice 0,23 et 0,26), car il suppose des probabilités calibrées, ce que ne sont pas celles d'une forêt. Le seuil hors pli est la bonne méthode, réglé sans jamais voir le test.
- Contrôle des chiffres : Dice moyen par patient recalculé depuis `dice_par_patient.csv` = 0,2328 (RF, hors pli), identique au tableau.
- Dice par patient selon le volume (RF, hors pli) :
  - les 6 patients avec moins de 2 mL de lésion : moyenne 0,0158 ;
  - les 7 patients avec au moins 9,9 mL : moyenne 0,4189 (de 0,136 à 0,771).
  
  Les petites lésions (quelques blocs de 2 mm) ne sont presque pas détectées. C'est la principale limite.
- Importances (RF) : asym_moy6 0,300 ; asym 0,126 ; std6 0,116 ; pos_is 0,110 ; pos_lateral 0,101. L'asymétrie est le signal le plus fort, comme attendu.
- Figures 06 et 07 relues : lisibles, valeurs identiques au CSV.

## Étape 4b — Spark avancé (`src.avance`) : attentes

- Jointure avec la table patients (40 lignes) : en broadcast, pas d'Exchange sur la grande table. Sans broadcast (seuils à -1) : SortMergeJoin avec deux Exchange et un tri, plus lent.
- AQE avec 200 partitions de shuffle : beaucoup moins de tâches qu'avec AQE désactivé (fusion des petites partitions), durée plus courte.
- Élagage de partitions : un filtre sur `patient_id` ne lit qu'un dossier (PartitionFilters dans le plan). Un filtre équivalent via `hash()` lit tout. Écart attendu d'un ordre de grandeur sur le volume lu.
- UDF : fonction native < Pandas UDF < UDF Python ligne à ligne.
- Résultats identiques entre variantes (assertion dans le code).
- D'abord sur 3 patients, puis sur les 40.

## 04 h 15 — Étape 4b : essais sur 3 patients et corrections

Quatre défauts trouvés et corrigés en relisant les essais sur 3 patients :
1. `@pandas_udf("double")` : le type donné en texte est analysé à l'import et demande une session active. Remplacé par `DoubleType()`.
2. Restauration des réglages : `spark.sql.adaptive.autoBroadcastJoinThreshold` n'était pas défini au départ et `conf.set(k, None)` échouait. On fait maintenant `unset`.
3. Variante « filtre_donnees » mal conçue : `hash(patient_id) = constante` ne porte que sur la colonne de partition, donc Spark peut élaguer avec. Remplacée par `patient_id = p OR x < 0` (x < 0 n'arrive jamais) : le prédicat mêle une colonne de données et ne peut plus servir à l'élagage.
4. Comptage des opérateurs faux avec AQE. Après exécution, le plan formaté contient « Final Plan » et « Initial Plan », d'où des Exchange comptés deux fois. On ne compte plus que le plan final. Test ajouté.
- Comparaison des résultats entre variantes : tolérance relative 1e-9 au lieu de l'égalité stricte après arrondi, car l'ordre de sommation change avec le plan. La somme de l'expérience UDF est faite en entiers (millièmes), donc exacte.
- Résultat sur 3 patients (572 938 blocs) : toutes les variantes donnent le même résultat.
  - AQE : 403 tâches sans AQE contre 12 avec, 2,38 s contre 0,36 s.
  - Broadcast : 0,32 s contre 0,50 s en sort-merge.
  - UDF : native 0,09 s, Pandas UDF 3,82 s, UDF Python 3,46 s. À cette petite taille, le démarrage des workers Python domine ; à revoir sur les 40 patients.

## 04 h 14 — Étape 4b terminée : Spark avancé sur 40 patients (7 931 189 blocs)

- Exécuté du premier coup (2 min). Toutes les variantes donnent le même résultat. Comparaison avec les attentes :
  - Broadcast : 1,15 s, 18 tâches, aucun SortMergeJoin. Sort-merge : 2,35 s, 50 tâches, 3 Exchange et 2 Sort. ✔
  - AQE : 27 tâches avec, 408 sans (200 partitions de shuffle) ; 1,18 s contre 5,69 s. ✔
  - Élagage : 3 tâches (le plan contient `PartitionFilters: [... patient_id = sub-r001s014]`) contre 17 pour le prédicat mixte (aucun PartitionFilters). 0,12 s contre 0,35 s. L'écart en temps est faible car la table ne fait que 24 Mo. C'est le nombre de fichiers et de tâches qui montre l'effet. Écart avec l'attente « d'un ordre de grandeur » : vrai pour les tâches, pas pour la durée.
  - UDF : native 0,34 s < Pandas UDF 9,05 s < UDF Python 11,41 s. ✔ Sur 3 patients, la Pandas UDF était plus lente que l'UDF Python, car le démarrage domine. Sur les 40, l'ordre attendu apparaît, mais l'écart Pandas/Python reste modéré (×1,26) : le calcul (log1p) est trivial, la sérialisation domine. La fonction native est 26,6 fois plus rapide que la Pandas UDF.

## Étape 4c — Streaming (`src.streaming`) : attentes

- IRM simulées : 6 sujets hors manifeste, tirés avec la graine 42 (choix vérifié en 11,8 s sans Spark).
  - Dans l'ordre d'arrivée : sub-r048s025 (154,1 mL), sub-soop0381 (64,0), sub-r067s020 (8,9), sub-r005s046 (78,2), sub-r057s043 (42,3), sub-r050s015 (0,3, **en retard**).
  - Heures d'acquisition : 08:00, 08:04, 08:08, 08:12, 08:16, puis 08:01.
- Requête 1 : une IRM par lot (maxFilesPerTrigger = 1), 30 à 90 s par IRM. Dice élevé (0,4 à 0,7) pour les grosses lésions, presque nul pour 0,3 mL.
- Alertes (≥ 50 mL prédits) : attendues pour 154, 78 et 64 mL. Peut-être aussi pour 42 mL, car RF prédit un peu plus de lésion qu'il n'y en a (précision 0,36 < rappel 0,46 sur le test).
- Requête 2 (fenêtres de 10 min, watermark 5 min) : [08:00-08:10) = 3 IRM, [08:10-08:20) = 2 IRM. L'IRM de 08:01 arrive quand le watermark vaut 08:16 - 5 min = 08:11 > 08:10 : elle doit être écartée de l'agrégation (numRowsDroppedByWatermark = 1), mais quand même segmentée par la requête 1.
- Essai d'abord avec 3 IRM. Dans ce cas l'IRM en retard (08:01) arrive avec un watermark à 07:59 et n'est **pas** écartée : comportement attendu, puisque la fenêtre est encore ouverte.

## 04 h 20 — Étape 4c : essais du streaming avec 3 IRM

- Essai 1 : échec au chargement du modèle (`module '__main__' has no attribute 'Ecreteur'`). Lancée par `python -m src.modelisation`, la classe du Transformer personnalisé avait été enregistrée sous `__main__.Ecreteur`. Le test unitaire ne pouvait pas le voir : il tourne dans le module `src.modelisation`.
  - Correction du code : le point d'entrée de `modelisation.py` appelle `src.modelisation.main`.
  - Correction du modèle déjà sauvegardé : relu avec un alias temporaire, réenregistré dans un dossier provisoire, échange des dossiers puis rechargement vérifié (`src.modelisation.Ecreteur`, borne 5,0). Pas de modification à la main : les fichiers `.crc` de Hadoop l'interdisent. Pas de réentraînement, qui aurait pris une heure pour le même modèle.
- Essai 2 : réussi. 3 IRM traitées en 76 s, soit environ 19 s par IRM (lecture NIfTI, features, prédiction).
  - Résultats : sub-r048s025 185,7 mL prédits / 158,4 réels, Dice 0,816 ; sub-soop0381 78,1 / 65,9, Dice 0,611 ; sub-r067s020 22,9 / 9,8, Dice 0,032.
  - 2 alertes, comme attendu (154 et 64 mL). L'IRM en retard n'est pas écartée avec 3 IRM, comme prévu.
- Défaut trouvé à la relecture : fenêtre affichée à 09:00 au lieu de 08:00. `collect()` rend une heure locale naïve (UTC+1 sur cette machine) que `createDataFrame` relit comme UTC (fuseau de la session). Correction : l'heure passe en secondes epoch. Le résultat ne dépend plus du fuseau de la machine.
- Volume réel : 158,4 mL au niveau des blocs (somme des blocs au label 1) contre 154,1 mL dans le masque natif. L'écart vient du seuil de 0,5 sur la fraction de lésion d'un bloc. Le Dice est calculé au niveau des blocs, comme pour l'étape 6.

## 04 h 22 — Étape 4c terminée : streaming avec 6 IRM

- Exécuté du premier coup après la correction du fuseau : 6 IRM traitées en 129 s, sans arrêt par la surveillance.
- Comparaison avec les attentes :
  - fenêtres [08:00-08:10) = 3 IRM et [08:10-08:20) = 2 IRM ✔ ; heures correctes en UTC ✔ ;
  - l'IRM en retard (08:01) arrive au lot 9 de la requête « agregats » avec un watermark à 08:11 : `numRowsDroppedByWatermark = 1` ✔. Elle est quand même segmentée par la requête 1 ✔ ;
  - au lot 8, la fenêtre 08:00 sort de l'état (2 → 1 ligne d'état) quand le watermark dépasse 08:10 ✔.
- Segmentation (modèle RF, seuil 0,701, patients jamais vus) :

| IRM | Réel (mL, blocs) | Prédit (mL) | Dice | Alerte |
|---|---|---|---|---|
| sub-r048s025 | 158,4 | 185,7 | 0,816 | oui |
| sub-soop0381 | 65,9 | 78,1 | 0,611 | oui |
| sub-r067s020 | 9,8 | 22,9 | 0,032 | non |
| sub-r005s046 | 81,1 | 90,1 | 0,618 | oui |
| sub-r057s043 | 43,8 | 51,6 | 0,687 | oui (fausse alerte : réel < 50 mL) |
| sub-r050s015 | 0,3 | 5,3 | 0,000 | non |

- Dice moyen 0,4606. C'est plus que le Dice moyen par patient du test (0,2328), parce que ces IRM ont surtout de grosses lésions (4 sur 6 de plus de 40 mL). Même tendance qu'à l'étape 6 : bon sur les grosses lésions, nul sur les petites. Le modèle surestime le volume de 9 à 27 mL pour les grosses lésions (faux positifs), d'où une fausse alerte à 51,6 mL pour 43,8 mL réels. Avec un seuil d'alerte à 50 mL, c'est le cas limite attendu.
- Le centre manquait dans les alertes : corrigé (le centre est maintenant passé à `alerter`), effet visible au prochain passage.
- Monitoring :
  - 16 lots enregistrés par le listener ;
  - durée médiane d'un lot : 19,7 s pour la segmentation, 9,8 s pour l'agrégation ;
  - 4 lots d'agrégation sans donnée (5,7 à 11,0 s) servent seulement à faire avancer le watermark (`noDataMicroBatches`).
  
  Une agrégation d'une ligne qui prend environ 10 s s'explique par le surcoût fixe d'environ 1 s par job sur cette machine, multiplié par les étapes du lot (state store, 16 partitions).
- Figure 08 relue et corrigée : les étiquettes « 1 ligne » n'apportaient rien. Le lot où la ligne en retard est écartée est maintenant annoté, sans chevauchement.

## Étape 4d — Optimisation (`src.optimisation`) : attentes

- Sur 10 patients (~2 M de blocs), 3 répétitions.
- Cache : sans cache, 3 actions refont 3 fois les fenêtres (~3 × 7 s). Avec persist, un seul calcul plus 3 lectures rapides : gain attendu ×2 à ×3. DISK_ONLY un peu plus lent que MEMORY_AND_DISK.
- Partitions de shuffle sans AQE : 200 partitions donnent beaucoup de petites tâches, donc plus lent que 16. 4 partitions laissent des cœurs inoccupés (8 cœurs). 200 avec AQE devrait être proche de 16.
- Écriture partitionBy : sans repartition, jusqu'à 8 fichiers par patient (8 tâches × 10 patients = 80). Avec repartition(patient_id), 10 fichiers. Durée voisine.
- D'abord un essai sur 3 patients.

### 05 h 50 — Étape 4d — Optimisation : 30 arrêts par la surveillance
- Le benchmark sur 10 patients a été arrêté 30 fois (RAM < 1 Go ; SelfHealing est terminé, mais VS Code occupe 2,5 Go et Spark fait tomber la RAM libre de 2,6 à 0,8–1 Go). L'expérience cache se terminait parfois (~73 s), puis l'expérience partitions (200 partitions sans AQE, ~1000 tâches) était coupée.
- Décision : point de reprise par expérience (CSV dans data/reprise_optimisation, signature patients-blocs-répétitions), supprimé à la fin. Les seuils ne changent pas. Les variantes d'une même expérience restent mesurées dans une seule session, donc la comparaison reste valable.
- L'arrêt d'urgence simplifié a fonctionné à chaque fois (jobs annulés, session arrêtée, code 2, relance par le wrapper).


### 08 h 05 — Étape 4d — Optimisation : relance avec mémoire driver 1g
- La relance avec point de reprise : l'expérience cache est sauvegardée, mais l'expérience partitions (5 réglages x 3 répétitions dans une même session) est coupée 30 fois après 15 à 40 s (RAM libre au départ ~2,55 Go, minimum 0,64–0,97 Go).
- Décision : AVC_DRIVER_MEMORY=1g pour le benchmark seulement. Le tas JVM plafonné limite la consommation du processus, les seuils de surveillance ne changent pas. Conséquence : les temps absolus de l'expérience partitions sont mesurés avec 1 Go de tas (plus de débordement sur disque possible) ; la comparaison entre réglages reste valable car ils partagent la même session. L'expérience cache (déjà sauvegardée) a été mesurée avec 2 Go.


### 09 h 15 — Étape 4d — Optimisation : premier résultat complet et anomalie du cache
- Le benchmark avec la mémoire driver à 1g s'est terminé à 09 h 10 (12 essais, 11 arrêts par la surveillance).
- Partitions : 200 sans AQE 73,33 s (1053 tâches) ; 16 sans AQE 6,03 s ; 4 sans AQE 5,81 s ; 200 avec AQE 8,37 s ; 16 avec AQE 6,01 s. C'est conforme aux attentes, sauf pour 4 partitions : elles ne sont pas plus lentes, car sur 2 M lignes le coût fixe par tâche domine, pas le parallélisme (environ 73 ms par tâche supplémentaire).
- Écriture : 80 fichiers / 13,1 Mo / 8,02 s sans repartition, contre 10 fichiers / 6,7 Mo / 2,91 s avec. C'est conforme (8 partitions x 10 patients).
- Cache : anomalie. Sans cache 6,17 s, MEMORY_AND_DISK 8,46 s (57,6 Mo), DISK_ONLY 7,29 s : le cache ralentit. Cause : r1 (count par label) et r3 (histogramme de int_norm) ne lisent aucune feature de fenêtre, donc Catalyst élague les fenêtres et une seule action les calcule. Le cache force au contraire le calcul de toutes les colonnes, y compris le rayon 2. Ce point est à garder pour le rapport : l'élagage des colonnes peut rendre un cache inutile.
- Correction : les trois actions utilisent maintenant des features de fenêtre (filtre sur contraste6, moyennes, histogramme de moy6). Attente : un gain du cache d'environ x2.
- La RAM libre est remontée à 5,6 Go : relance complète avec la mémoire par défaut (2g), pour avoir les trois expériences dans les mêmes conditions. Le run à 1g est remplacé.


### 09 h 20 — Étape 4d — Optimisation : résultats finaux (2g, une seule session, aucun arrêt)
- Cache : 12,99 s sans cache, 7,91 s MEMORY_AND_DISK, 6,89 s DISK_ONLY. Gain x1,64, plus faible que l'attente (x2) : une partie du coût (lecture Parquet, normalisation) n'est pas répétée de façon coûteuse. L'écart DISK_ONLY / MEMORY_AND_DISK n'est pas significatif (répétitions qui se chevauchent).
- Partitions : 71,75 / 5,63 / 5,16 / 7,35 / 5,28 s, comparable au run à 1g.
- Écriture : 9,40 s pour 80 fichiers contre 2,43 s pour 10 fichiers.
- Résultats identiques entre variantes (assertions passées). Figure 09 relue : lisible, l'orange marque les réglages du code. Section ajoutée à notes_rapport.md. data/bench_ecriture et data/reprise_optimisation sont bien supprimés.


### 09 h 40 — Notebook et run_all
- notebooks/demonstration.ipynb exécuté sans erreur, avec un noyau avc-bigdata enregistré dans le venv (--sys-prefix) : le noyau python3 du poste pointait vers un Python 3.11 hors du venv. La cellule de démonstration montre maintenant un patient de test par classe de volume au lieu du premier patient de test (3 blocs de lésion, Dice 0, peu représentatif). Dice RF : 0,000 / 0,000 / 0,136 / 0,771 pour les classes 0 à 3, avec 2000 à 4000 blocs prédits par patient (faux positifs nombreux sur les petites lésions).
- run_all.py : ajout de --relances N (relance une étape arrêtée avec le code 2, après 60 s et RAM ≥ 2,5 Go). Les étapes longues reprennent depuis leur point de reprise. Les seuils ne changent pas.
- Attentes du run complet : résultats identiques aux runs séparés (graine fixe, mêmes données) : même découpage, mêmes métriques de modèle à l'arrondi près, benchmark proche (temps variables). Les résultats actuels sont copiés dans le scratchpad pour comparaison.



### 11 h 12 — Redémarrage du PC pendant run_all
- Constaté après le redémarrage : RAM libre 5,3 Go sur 15,8 ; disque 21,7 Go libres ; aucun processus java ou python restant.
- Le benchmark de l'étape 10 n'était pas en cours : il était terminé depuis 09 h 20 (benchmark.csv, figure 09 et section de notes_rapport.md à jour, aucun dossier data/reprise_optimisation). Le redémarrage a interrompu `run_all.py --relances 30`, lancé à 09 h 21 : donnees, ingestion, exploration et features réussies ; modelisation arrêtée 6 fois par la surveillance (RAM), puis coupée par le redémarrage vers 11 h 01, après la CV de RandomForest (AUC PR 0,7848, mêmes paramètres qu'à 04 h 07). Le point de reprise de RF n'était pas encore écrit ; seul celui de LR existe (signature identique : grille complète, 471 152 blocs, plis 0-2, graine 42).
- spark_tmp vidé (blockmgr et dossier spark restés du processus tué, 382 Ko).
- Décision : pas de relance séparée de l'étape 10, qui remplacerait des résultats valides alors que run_all la refait. Relance complète de run_all (les 4 premières étapes prennent environ 5 min, ce qui donne une vraie exécution de bout en bout). LR sera reprise depuis son point de reprise. Si l'expérience des partitions est coupée, une session par réglage.
- Attentes : mêmes résultats qu'à 04 h 07 pour les modèles (graine fixe) ; benchmark proche de celui de 09 h 20 (les temps varient) ; tous les tests verts.


### 11 h 46 — Extinction brutale du PC pendant run_all
- run_all (relancé à 11 h 12) en était à l'étape modelisation : LR reprise depuis son point de reprise ; RF refait et sauvegardé (CV 826 s, AUC PR 0,7848, mêmes paramètres ; seuil hors pli 0,701, Dice hors pli 0,4215, en 497 s : identiques au passage de 04 h 07). Coupure pendant la CV de GBT, commencée à 11 h 40 ; dernière ligne du journal à 11 h 41.
- Après redémarrage : RAM disponible 6,0 Go, disque 23 Go libres, aucun processus java ou python restant ; spark_tmp vidé (320 Ko). Points de reprise présents : models/reprise/lr et models/reprise/rf (signature : grille complète, 471 152 blocs, plis 0-2, graine 42).
- Relance : `run_all.py --depuis modelisation --relances 30`, journal ajouté à la suite de logs/run_all.log. LR et RF doivent être repris sans calcul ; GBT est refait (environ 8 min de CV + 3 min de seuil), puis avance, streaming, optimisation et tests.
- Les étapes donnees à features de ce même passage (11 h 12-11 h 17) ont réussi ; l'exécution « de bout en bout » est donc faite en deux morceaux, avec reprise.
- Les corrections demandées (écriture idempotente du streaming, cache des fenêtres) attendent la fin de run_all : run_all relit src/ au lancement de chaque étape, et une deuxième session Spark en parallèle ferait arrêter l'étape en cours par la surveillance.


### 12 h 15 — Fin de run_all (repris à 11 h 46)
- Toutes les étapes réussies, sans arrêt par la surveillance : modelisation 13,2 min (LR et RF repris, GBT refait : AUC PR en CV 0,7739, maxDepth 6, maxIter 60, seuil hors pli 0,816), avance 2,1 min, streaming 2,9 min, optimisation 6,4 min, tests 7,6 min (46 réussis).
- Modèles : métriques de test identiques à celles de 04 h 07 (RF Dice 0,4018, Dice moyen par patient 0,2328, AUC ROC 0,907 ; GBT Dice 0,4064). RF reste retenu sur l'AUC PR de CV.
- Benchmark (étape 10) refait par run_all : mêmes conclusions qu'à 09 h 20, durées différentes. Cache 14,87 → 7,73 s (x1,92) ; 200 partitions sans AQE 53,84 s contre 4,67 s avec le réglage du projet ; écriture 5,01 s (80 fichiers) contre 2,00 s (10 fichiers). Figure 09 régénérée. Ces valeurs sont désormais celles des fiches de soutenance et de notes_rapport.md.

### 12 h 20 — Correction 1 : les fenêtres des features étaient-elles calculées deux fois ?
- Méthode : écriture `noop` des features des 40 patients, puis lecture du plan réellement exécuté (texte du plan final AQE dans l'API REST de l'interface Spark), et comptage avec `compter_operateurs`.
- Constat sans cache : 6 Window, c'est-à-dire les 3 fenêtres dans chacune des deux branches de l'auto-jointure de symétrie. Les opérateurs sont différents (21, 26, 30 et 52, 58, 64), et chacun a son propre shuffle. Seul le shuffle de départ est réutilisé (`ReusedExchange`). Le voisinage était donc bien calculé deux fois.
- Correction dans `src/features.py` :
  - `construire_features` est découpée en `calculer_voisinage` et `completer_features` ;
  - nouveau gestionnaire de contexte `features_en_cache`, qui met le voisinage en cache (`persist(MEMORY_AND_DISK)`) avant les repères et la symétrie, puis le libère à la sortie du bloc `with` ;
  - il est utilisé par l'étape 5 et par le streaming ;
  - `features_complet.txt` garde le plan sans cache, `features_complet_cache.txt` contient le plan utilisé, et `avance.rappel_fenetres` affiche les deux.
- Avec cache : les 3 Window sont dans le sous-plan en cache, avec les mêmes numéros sous chaque lecture, donc calculées une fois. Les deux branches lisent `TableCacheQueryStage`.
- Mesure (40 patients, 3 fois à tour de rôle) : 45,6 s sans cache contre 36,6 s avec (x1,25), résultat identique (somme de chaque feature et nombre de lignes). Plus de tâches avec le cache (616 contre 382). Détails : `reports/cache_voisinage.csv` et `reports/plans/features_execute_*.txt`.
- Étape features relancée : 92,8 s avec l'écriture Parquet (84 à 111 s avant, selon le passage). Découpage et train identiques (471 152 blocs, 117 606 lésions). Les modèles ne sont donc pas à refaire.
- En streaming (une IRM par lot), pas de gain mesurable : 22,9 s de médiane par lot contre 21,7 s juste avant. Le surcoût fixe des jobs domine à cette taille.

### 12 h 30 — Correction 2 : écriture idempotente du streaming
- Problème : avec `foreachBatch`, un lot non validé dans le checkpoint est rejoué après une panne, avec le même `batchId`. Les écritures en `append` l'auraient écrit deux fois.
- Pourquoi pas « un dossier par batchId, écrasé » pour les résultats : ce dossier est la source fichiers de la requête « agregats ». Spark donne de nouveaux noms de fichiers à chaque écriture, et la source ne retient que les chemins déjà lus. Le lot rejoué aurait donc été relu, et compté deux fois.
- Correction :
  - `ecrire_lot` : Spark écrit le lot dans `data/streaming/_provisoire/`, puis le fichier unique est mis en place sous le nom fixe `lot_<batchId>.parquet` avec `os.replace`, qui remplace l'ancien. C'est utilisé pour les résultats et pour les fenêtres ;
  - les voxels vont dans `voxels/lot_<batchId>`, en mode overwrite ;
  - le segmenteur saute un lot dont le résultat existe déjà ;
  - `monitoring.alerter` n'écrit pas deux fois l'alerte d'une même IRM (même patient, même heure d'acquisition).
- Tests ajoutés :
  - une vraie reprise sur checkpoint : une requête `availableNow` écrit un lot de 2 lignes, et une requête en aval lit la sortie comme source fichiers. On efface ensuite le commit du lot 0, puis on relance. Résultat : `batchId` reçus `[0, 0]`, un seul fichier, 2 lignes, et chaque ligne vue une seule fois en aval ;
  - un lot déjà écrit est sauté ;
  - une alerte rejouée n'est pas dupliquée.
- `test_features.py` + `test_streaming.py` : 22 tests réussis. L'ingestion n'a pas été modifiée.
- Streaming relancé : 6 IRM en 144 s. Segmentations, fenêtres et alertes identiques (Dice moyen 0,46, 4 alertes, IRM de 08:01 écartée par le watermark au lot 10 de l'agrégation). Fichiers `lot_000000` à `lot_000005` dans `segmentations`, 11 dans `agregats`, et `_provisoire` vide.
- Fiches de soutenance, textes d'oral (et leurs PDF) et notes_rapport.md mis à jour avec ces résultats et les numéros de ligne.

### 13 h 00 — Notebook, tests, nettoyage
- Notebook `demonstration.ipynb` ré-exécuté sans erreur (noyau avc-bigdata). Il affiche maintenant les rapports finaux (spark_avance.md, streaming, benchmark.md). La démonstration est inchangée : Dice 0 / 0 / 0,136 / 0,771 par classe de volume.
- Suite de tests complète : 50 réussis (`logs/tests_final.log`).
- Nettoyage :
  - `data/spark_tmp` vide ;
  - aucun point de reprise restant (`models/reprise`, `data/reprise_optimisation`) ;
  - `data/streaming/_provisoire` vide ;
  - les fichiers de lancement de l'incident du 15 au soir (`data/features_40.*`, `lancer_features.ps1`) sont rangés dans `logs/incident_features_15dec/` ;
  - référence corrigée dans notes_rapport.md : la source des features est `logs/projet.log` (le fichier `logs/features_40_nuit.log` cité n'existait pas).
- Textes d'oral régénérés : toutes les lignes sont couvertes, les numéros de ligne correspondent au code corrigé, et les chiffres sont ceux des derniers passages. PDF refaits : Fayfa 59 pages, Yosra 48, Anas 52.
