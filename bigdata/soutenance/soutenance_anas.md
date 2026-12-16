# Soutenance : partie d'Anas

**Fichiers** : `src/avance.py`, `src/simulateur.py`, `src/streaming.py`, `src/monitoring.py`,
`src/optimisation.py`, `notebooks/demonstration.ipynb`, `tests/test_streaming.py`.

**Ton histoire** : « le modèle en service : mesurer Spark, segmenter en continu, surveiller, optimiser ».

## 1. Rôle de ta partie dans le pipeline (5 lignes)

1. Tu reçois la table de blocs (Fayfa), le code des features et le modèle RF avec son seuil 0,701 (Yosra).
2. `avance.py` mesure quatre techniques Spark (broadcast, AQE, élagage, UDF) : même résultat, plan `explain()` et temps médian.
3. `simulateur.py` et `streaming.py` segmentent en continu des IRM jamais vues qui arrivent dans un dossier, puis agrègent les résultats par fenêtre de temps avec un watermark.
4. `monitoring.py` enregistre la progression de chaque lot et déclenche des alertes ; `optimisation.py` mesure cache, partitions de shuffle et écriture partitionnée.
5. Le notebook relit tous les résultats et refait une segmentation courte pour la démonstration.

---

## 2. `src/avance.py` : techniques Spark mesurées

### `mesurer` (l. 35-66) : la méthode de mesure (à savoir justifier)
- Les variantes sont exécutées **à tour de rôle** (A, B, A, B, A, B), 3 répétitions, et on garde la
  **médiane**. Si on mesurait A trois fois puis B trois fois, la JVM chaude ou le cache disque favoriseraient B.
- `reglages` : pour chaque variante, des réglages Spark sont posés (`spark.conf.set`), puis **remis
  comme avant**. Si un réglage n'existait pas au départ, on fait `spark.conf.unset` (bug corrigé :
  `conf.set(k, None)` échouait).
- `setJobGroup(groupe, nom)` : étiquette les jobs de la mesure, pour compter ensuite leurs tâches.
- `df.collect()` : l'action mesurée ; les résultats sont toujours petits (agrégats).
- `plan_physique(df)` **après** exécution : avec AQE, on obtient le plan final réellement exécuté.
- `System.gc()` sur la JVM : libère les fichiers de shuffle de la mesure précédente.

### `nombre_taches` (l. 69-78)
`statusTracker()` → jobs du groupe → stages → `numTasks`. Le nombre de tâches est la preuve la plus
claire de l'effet d'AQE et de l'élagage.

### `memes_resultats` (l. 81-95)
Compare les résultats des variantes avec une tolérance relative de 1e-9 sur les flottants : l'ordre
des additions change avec le plan, donc les derniers chiffres aussi. Une assertion arrête le script
si deux variantes ne donnent pas le même résultat.

### Expérience 1 : `exp_jointure` (l. 117-128), broadcast contre sort-merge
- Requête : voxels (7,9 M lignes) ⋈ patients (40 lignes), puis `groupBy("site")`.
- Variante sort-merge : `autoBroadcastJoinThreshold = -1` **et** `spark.sql.adaptive.autoBroadcastJoinThreshold = -1`.
  Il faut les deux : sinon AQE repasse en broadcast pendant l'exécution.
- Résultat : **broadcast 1,14 s, 18 tâches, 0 Sort** ; **sort-merge 2,99 s, 50 tâches, 3 Exchange, 2 Sort**.
- Explication : en broadcast, la petite table est copiée dans chaque tâche, et la grande table n'est
  ni échangée ni triée.

### Expérience 2 : `exp_aqe` (l. 131-141)
- Deux `groupBy` successifs avec 200 partitions de shuffle.
- **AQE activé : 27 tâches, 1,31 s ; désactivé : 408 tâches, 6,30 s.**
- Explication : après le shuffle, AQE voit que les 200 partitions sont minuscules et les fusionne
  (`AQEShuffleRead coalesced` dans le plan). Sans AQE, 200 tâches presque vides par étape, chacune avec son coût fixe.

### Expérience 3 : `exp_elagage` (l. 144-156)
- `filter(patient_id == p)` sur la colonne de partitionnement → le plan contient
  `PartitionFilters: [isnotnull(patient_id), (patient_id = sub-r001s014)]` : un seul dossier lu.
- Variante sans élagage : `patient_id == p OR x < 0` (x < 0 n'arrive jamais). Même résultat, mais le
  prédicat mélange une colonne de données : Spark ne peut plus choisir les dossiers à l'avance.
- **3 tâches et 0,12 s contre 17 tâches et 0,25 s.** Le gain en temps est faible car la table ne fait que 24 Mo.
- Défaut trouvé : la première version utilisait `hash(patient_id) = constante`, qui ne porte que sur
  la colonne de partition, donc Spark élaguait quand même. La comparaison ne montrait rien.
- `main` passe ici une table **non filtrée** (`spark.read.parquet(...)`), pour que l'option `--limite` ne fausse pas l'expérience.

### Expérience 4 : `exp_udf` (l. 159-182)
- Même calcul (`log1p` de l'intensité) de trois façons :
  - **native** `F.log1p` : expression Catalyst, compilée dans la JVM → **0,34 s** ;
  - **Pandas UDF** `@pandas_udf(DoubleType())` : lots Arrow envoyés à Python, calcul numpy → **9,64 s** ;
  - **UDF Python** `@udf(DoubleType())` : une ligne à la fois, sérialisation pickle → **12,42 s**.
- La native est **28 fois** plus rapide que la Pandas UDF.
- Sur 3 patients seulement, la Pandas UDF était plus lente que l'UDF Python (3,82 s contre 3,46 s) :
  le démarrage des workers Python domine sur un petit volume.
- `DoubleType()` (objet) et pas `"double"` (texte) : le texte est analysé à l'import et demande une session déjà démarrée.
- La somme est faite en **entiers** (`floor(v × 1000)`) : exacte, quel que soit l'ordre des additions.
- Leçon : une UDF ne se justifie que pour ce que Spark ne sait pas faire, comme la lecture des NIfTI (`mapInPandas` de Fayfa).

### `rappel_fenetres` et rapport (l. 185-218)
Reprend la comparaison du voisinage de Yosra et le plan des features dans le même rapport
(`reports/spark_avance.md`). Les plans complets sont dans `reports/plans/avance_*.txt`.

---

## 3. `src/simulateur.py` : faire arriver des IRM

- `choisir_irm(n)` : sujets ATLAS **hors des 40 du manifeste** (jamais vus par le modèle), mélangés
  avec la graine 42. On écarte les volumes de plus de 16 M voxels (SOOP, ~800 Mo en mémoire) et les
  sujets sans lésion. Au moins une lésion ≥ 50 mL est placée en 2e position, pour montrer l'alerte.
- `horodatages(n)` : heures d'acquisition (temps de l'**événement**) 08:00, 08:04, 08:08, 08:12, 08:16,
  et la dernière IRM est datée de **08:01** : elle arrive en dernier, mais en retard.
- `deposer` : **écriture atomique**. Le JSON est écrit dans un dossier temporaire, puis déplacé
  (`os.replace`) dans `data/incoming`. Le streaming ne lit jamais un fichier à moitié écrit (testé).
- `simuler` : un fichier toutes les 8 s (temps réel). Il tourne dans un fil séparé, lancé par `streaming.py`.
- IRM choisies : sub-r048s025 (154,1 mL), sub-soop0381 (64,0), sub-r067s020 (8,9), sub-r005s046 (78,2),
  sub-r057s043 (42,3), sub-r050s015 (0,3, en retard).

---

## 4. `src/streaming.py` : deux requêtes Structured Streaming

### Requête 1 « segmentation » (l. 246-250)
```python
spark.readStream.schema(SCHEMA_IRM).option("maxFilesPerTrigger", 1).json(INCOMING_DIR)
     .writeStream.queryName("segmentation").foreachBatch(segmenteur)
     .option("checkpointLocation", ...).trigger(processingTime="5 seconds").start()
```
- **Source fichiers JSON** : chaque nouveau fichier du dossier est une nouvelle ligne. Un schéma est
  obligatoire pour une source fichiers en streaming (Spark ne le devine pas).
- `maxFilesPerTrigger = 1` : une IRM par micro-lot. Plus lisible pour la démonstration et la mémoire
  (une seule IRM lue à la fois).
- `trigger(processingTime="5 seconds")` : un micro-lot au plus toutes les 5 s.
- `checkpointLocation` : Spark y note les fichiers déjà traités. Après une panne, il reprend sans
  oublier un fichier ; un lot commencé mais pas validé est **rejoué** avec le même `batchId`, d'où
  l'écriture idempotente ci-dessous.
- **`foreachBatch`** : chaque micro-lot est passé à notre fonction comme un **DataFrame batch
  ordinaire**. **Pourquoi** : le traitement utilise des fenêtres sans notion de temps (voisins), que
  Spark n'accepte pas sur un DataFrame de streaming, ainsi qu'un `mapInPandas`, un modèle et plusieurs
  écritures. Avec `foreachBatch`, on réutilise **exactement le code batch**.

### Écriture idempotente : `fichier_lot` et `ecrire_lot` (l. 54-76)
- **Problème** : après une panne, Spark rejoue le dernier lot non validé avec le **même `batchId`**.
  Avec des écritures en `append`, ses lignes auraient été écrites deux fois.
- `fichier_lot(dossier, lot_id)` : un nom fixe, `lot_<batchId>.parquet`. Le même lot donne toujours le même fichier.
- `ecrire_lot` : Spark écrit le lot (`coalesce(1)`) dans `data/streaming/_provisoire/`, **hors** des
  dossiers lus par les requêtes, puis on met le fichier en place avec `os.replace`, qui **remplace**
  l'ancien s'il existe. Un lot rejoué remplace donc son fichier : rien en double.
- **Pourquoi pas simplement « un dossier par lot, écrasé »** : Spark donne de **nouveaux noms** aux
  fichiers à chaque écriture. La requête 2 lit ce dossier comme source fichiers, et une source
  fichiers retient les **chemins** déjà lus : elle aurait relu le lot rejoué sous un nouveau nom, donc
  en double. Avec un nom fixe, le chemin est déjà connu et n'est pas relu.
- Utilisée par les deux requêtes : résultats par IRM (`Segmenteur`) et fenêtres (`ecrire_agregats`, l. 176-179).

### `Segmenteur.__call__(lot, lot_id)` (l. 115-162) : ce qui se passe pour chaque IRM
0. **Lot déjà écrit** : si `lot_<batchId>.parquet` existe déjà dans les résultats, le lot est rejoué
   après une reprise et son résultat est complet (le fichier est mis en place en dernier) : on ne refait rien.
1. `lot.collect()` : quelques lignes de **métadonnées** (identifiant, chemins, heure), jamais des
   voxels. L'heure est convertie en **secondes epoch** avant le `collect`. Bug corrigé : `collect()`
   rendait une heure locale sans fuseau, que Spark relisait comme UTC, d'où un décalage d'une heure.
2. **Ingestion** avec le code de Fayfa (`manifeste_spark` + `mapInPandas(_udf_voxels)`), écrite en
   Parquet dans un dossier **par lot** (`voxels/lot_<batchId>`, `mode("overwrite")` : un lot rejoué
   n'ajoute pas de blocs en double), puis relue. **Pourquoi écrire puis relire** : sinon chaque action
   suivante relancerait la lecture du NIfTI (Spark recalcule toute la lignée à chaque action).
3. `infos_entete` : orientation et taille des blocs lues dans l'**en-tête** NIfTI seulement.
4. **Features** avec le code de Yosra (`with features_en_cache(...)`) : identiques à l'entraînement, voisinage en cache pendant le bloc puis libéré.
5. **Prédiction** : `modele.transform` (pipeline rechargé, Ecreteur compris), puis
   `p_lesion >= 0,701` (le seuil hors pli sauvegardé dans `meilleur_modele.json`).
6. `bilan_segmentation` : un `groupBy` par IRM → blocs réels, prédits, vrais positifs, Dice, volumes
   (nombre de blocs × volume d'un bloc). `.toPandas()` : **une ligne par IRM**.
7. `monitoring.alerter` si le volume prédit est ≥ 50 mL (sans doublon si le lot est rejoué) ; résultat
   écrit par `ecrire_lot` dans `data/streaming/segmentations/lot_<batchId>.parquet`.

### `ecrire_infos_patients` (l. 165-173)
Table **statique** des 1 453 sujets ATLAS (centre, jours depuis l'AVC), écrite une fois. Elle sert à la jointure stream-statique.

### Requête 2 « agregats » (l. 176-201), ligne par ligne
```python
resultats = spark.readStream.schema(SCHEMA_RESULTAT).parquet(RESULTATS_STREAMING_DIR)
enrichi = resultats.join(F.broadcast(infos), "patient_id", "left")       # stream-statique
agregats = (enrichi.withWatermark("horodatage", "5 minutes")
            .groupBy(F.window("horodatage", "10 minutes"))
            .agg(count, approx_count_distinct("site"), avg/max du volume, nb d'alertes, Dice moyen, ...))
agregats.writeStream.outputMode("update").foreachBatch(ecrire_agregats).option("checkpointLocation", ...)
```
- La sortie de la requête 1 devient la **source** de la requête 2 (chaînage par fichiers Parquet).
- **Jointure stream-statique** : chaque micro-lot est joint à la table fixe des sujets (diffusée).
- `F.window("horodatage", "10 minutes")` : fenêtres **sur l'heure de l'acquisition** (temps de
  l'événement), pas sur l'heure d'arrivée.
- **Watermark de 5 min** : Spark suit la plus grande heure vue. Watermark = cette heure − 5 min.
  Une fenêtre dont la fin est avant le watermark est **fermée** : son état est supprimé et une ligne
  qui arriverait pour elle est **écartée**. Sans watermark, l'état grossirait sans fin.
- `approx_count_distinct` et pas `countDistinct` : Spark n'accepte pas les agrégations distinctes exactes en streaming.
- `outputMode("update")` : à chaque lot, on écrit les fenêtres **modifiées**. On voit donc les
  résultats tout de suite. En mode `append`, une fenêtre ne sortirait qu'une fois fermée par le watermark.
- `foreachBatch(ecrire_agregats)` : le sink fichier de Spark n'accepte que le mode append, donc on écrit
  nous-mêmes chaque lot en Parquet, avec la même écriture idempotente (`ecrire_lot`).

### Ce qui s'est passé (6 IRM, 144 s)
- Lots de la requête 2 : [08:00, 08:10) = 3 IRM, [08:10, 08:20) = 2 IRM.
- Quand l'IRM de 08:16 est traitée, le watermark devient 08:16 − 5 min = **08:11**, après la fin de la
  fenêtre 08:10 : la fenêtre sort de l'état (2 → 1 ligne d'état).
- L'IRM de **08:01** arrive ensuite (lot 10) : elle est **écartée** (`numRowsDroppedByWatermark = 1`).
  Elle est quand même **segmentée** par la requête 1 : le watermark ne concerne que l'agrégation.

| IRM | Réel (mL) | Prédit (mL) | Dice | Alerte |
|---|---|---|---|---|
| sub-r048s025 | 158,4 | 185,7 | 0,816 | oui |
| sub-soop0381 | 65,9 | 78,1 | 0,611 | oui |
| sub-r067s020 | 9,8 | 22,9 | 0,032 | non |
| sub-r005s046 | 81,1 | 90,1 | 0,618 | oui |
| sub-r057s043 | 43,8 | 51,6 | 0,687 | oui (fausse alerte) |
| sub-r050s015 | 0,3 | 5,3 | 0,000 | non |

- Volumes « réels » calculés sur les blocs (158,4 mL contre 154,1 mL dans le masque d'origine) : le Dice est calculé au même niveau que la prédiction.
- Dice moyen 0,46, plus haut que sur le test (0,23 par patient) **parce que 4 IRM sur 6 ont une grosse lésion**, pas parce que le modèle est meilleur.
- Le modèle surestime les grosses lésions de 9 à 27 mL (faux positifs). D'où la fausse alerte à 51,6 mL pour 43,8 mL réels.

### `main` (l. 226-278)
1. Lit le seuil dans `meilleur_modele.json` et choisit les IRM **avant** de démarrer Spark (nibabel seul).
2. `reinitialiser()` : vide le dossier surveillé, les sorties et **les checkpoints**. C'est voulu pour
   une démonstration reproductible. En production, on garderait les checkpoints pour reprendre après
   une panne, et l'écriture idempotente rend cette reprise sans doublon.
3. `addListener(JournalProgression())`, rechargement du modèle, démarrage des deux requêtes, puis du simulateur dans un fil.
4. Boucle : attend que toutes les IRM soient traitées, vérifie `q.exception()` (une requête en
   échec arrête tout) et un délai maximal (30 min).
5. `q2.processAllAvailable()` : agrège les derniers résultats, puis `stop()` des deux requêtes.
6. `etat_final` : en mode update, une fenêtre est réécrite à chaque lot ; on garde sa **dernière** version.

---

## 5. `src/monitoring.py`

- `JournalProgression(StreamingQueryListener)` : Spark l'appelle à chaque lot (`onQueryProgress`).
  On écrit le `progress` complet en JSON (une ligne par lot) dans `logs/streaming_progression.jsonl`.
  Il contient : lignes en entrée, débit, durées, watermark, taille de l'état, lignes écartées.
- `alerter` : volume prédit ≥ 50 mL → avertissement dans le journal et ligne dans `logs/alertes.jsonl`.
  `deja_alerte` : si cette IRM (même patient, même heure d'acquisition) a déjà une alerte, par exemple
  parce que son lot est rejoué, on ne l'écrit pas une deuxième fois.
  Le centre a été ajouté après coup (il manquait dans le premier passage, d'où la colonne vide dans `monitoring.md`).
- `lire_progression` / `rapport_monitoring` : tableau par requête et figure 08.
- Résultats : 17 lots enregistrés (6 de segmentation, 11 d'agrégation) ; durée médiane d'un lot :
  **22,9 s** (segmentation) et **9,6 s** (agrégation) ; 5 lots d'agrégation sans donnée (6,7 à 12,1 s),
  qui servent seulement à faire avancer le watermark.
- Une agrégation d'une ligne qui prend ~10 s s'explique par le surcoût fixe d'environ 1 s par job sur cette machine, multiplié par les étapes du lot (state store, 16 partitions).
- La surveillance RAM/disque de Fayfa tourne aussi pendant le streaming (RAM minimale : 1,95 Go).

---

## 6. `src/optimisation.py` : mesures avant / après

10 patients (2 001 820 blocs), 3 répétitions, médiane.

### Cache (`exp_cache`, l. 64-87)
- Trois actions (`actions_repetees`) sur le même DataFrame de features : sans cache, chacune refait
  la lecture, la normalisation et les fenêtres.
- `persist(StorageLevel.MEMORY_AND_DISK)` (= `cache()`) et `DISK_ONLY` ; taille du cache lue dans le BlockManager (`getRDDStorageInfo`).
- **14,87 s sans cache → 7,73 s avec cache (×1,92)** ; DISK_ONLY 8,11 s, très proche : l'écart avec
  MEMORY_AND_DISK n'est pas significatif. 57,6 Mo en cache.
- **Piège découvert** : dans la première version, deux actions ne lisaient que `label` ou `int_norm`.
  Catalyst supprimait alors les fenêtres inutiles (élagage des colonnes) et le cache **ralentissait**
  (6,17 s sans contre 8,46 s avec), car il force le calcul de toutes les colonnes. D'où la règle
  écrite dans le code : les trois actions utilisent des features de fenêtre.

### Partitions de shuffle (`exp_partitions`, l. 90-106)
| Réglage | Durée | Tâches |
|---|---|---|
| 200, AQE désactivé | 53,84 s | 1 053 |
| 16, AQE désactivé | 4,48 s | 133 |
| 4, AQE désactivé | 4,40 s | 73 |
| 200, AQE activé | 6,82 s | 157 |
| **16, AQE activé (notre réglage)** | **4,67 s** | 189 |
- Environ 54 ms par tâche supplémentaire : (53,84 − 4,48) / (1 053 − 133).
- 4 partitions ne sont pas plus lentes : sur 2 M lignes, ce sont les tâches qui coûtent, pas le manque de parallélisme.

### Écriture partitionnée (`exp_ecriture`, l. 114-131)
- `repartition(8)` imite un DataFrame mélangé. Sans `repartition("patient_id")`, chacune des
  8 tâches écrit un fichier par patient rencontré : **80 fichiers, 13,1 Mo, 5,01 s**.
- Avec `repartition("patient_id")` : un fichier par patient, **10 fichiers, 6,5 Mo, 2,00 s**
  (2,5 fois plus rapide ; la compression est meilleure sur des fichiers plus gros).

### Robustesse (l. 182-203)
Point de reprise **par expérience** (CSV avec une signature patients-blocs-répétitions). Pendant la nuit, la
surveillance a arrêté ce benchmark 71 fois (RAM prise par d'autres programmes). Les variantes d'une
**même expérience** sont toujours mesurées dans la même session, donc comparables entre elles.

---

## 7. `notebooks/demonstration.ipynb`

- Noyau `avc-bigdata` installé dans le venv (le noyau `python3` du poste pointait vers un autre Python).
- Relit les résultats des scripts sans relancer les calculs longs : schéma de la table et requête
  Spark SQL (patients, blocs, % de lésion), contrôle de l'ingestion, figures, bilan du découpage,
  tableau des modèles, Spark avancé, streaming, benchmark.
- Cellule de démonstration : recharge le modèle RF depuis le disque et segmente **un patient de test
  par classe de volume**. Dice : 0,000 / 0,000 / 0,136 / 0,771 pour les classes 0 à 3. On voit en direct la limite sur les petites lésions.
- Exécution : `jupyter nbconvert --to notebook --execute --inplace notebooks/demonstration.ipynb`.

## 8. `tests/test_streaming.py`
Horodatages (croissants puis un retard de plus de 5 min), dépôt atomique, alerte seulement au-dessus
du seuil, lecture du fichier de progression, `vers_markdown`, `bilan_segmentation` (Dice 0,5 et 1
quand rien n'est à trouver), `memes_resultats`, comptage des opérateurs sur le plan final AQE uniquement.

Tests de l'écriture idempotente :
- `test_alerte_pas_de_doublon_si_lot_rejoue` : la même alerte enregistrée deux fois n'est écrite qu'une fois.
- `test_lot_rejoue_sur_checkpoint_n_ecrit_rien_en_double` : **vraie reprise**. Une requête
  (`trigger(availableNow=True)`) écrit un lot de 2 lignes avec `ecrire_lot` ; une 2e requête lit la
  sortie comme source fichiers (comme la requête « agregats »). On efface ensuite le commit du lot 0
  dans le checkpoint (panne simulée entre l'écriture et la validation) et on relance : Spark rejoue
  le lot 0 (`batchId` reçus : `[0, 0]`), mais il reste **un seul fichier**, **2 lignes**, et la
  requête en aval n'a vu **chaque ligne qu'une fois**.
- `test_segmenteur_saute_un_lot_deja_ecrit` : un lot dont le résultat existe est compté sans être
  recalculé (le segmenteur n'a même pas de modèle).

---

## 9. Commandes Spark de ta partie

| Commande | Type | Shuffle ? | Ce qu'on voit |
|---|---|---|---|
| `spark.conf.set / unset` | réglage de session | - | onglet Environment / SQL |
| `setJobGroup` + `statusTracker()` | suivi | - | jobs regroupés ; nombre de tâches |
| `F.broadcast(df)` + `join` | transformation | non pour la grande table | `BroadcastExchange` + `BroadcastHashJoin` |
| `join` avec seuils de diffusion à -1 | transformation | oui, des deux côtés | `SortMergeJoin` + 3 `Exchange` + 2 `Sort` |
| `groupBy(...).agg(...)` | transformation large | oui | `HashAggregate → Exchange → HashAggregate` ; avec AQE : `AQEShuffleRead coalesced` |
| `filter(col == valeur)` sur la colonne de partition | transformation étroite | non | `PartitionFilters` dans `Scan parquet` |
| `F.log1p` | expression native | non | `Project` (code généré, `*`) |
| `@pandas_udf` | transformation étroite | non | `ArrowEvalPython` |
| `@udf` | transformation étroite | non | `BatchEvalPython` |
| `persist(StorageLevel...)` / `unpersist(blocking=True)` | paresseux / libération | - | `InMemoryTableScan` ; onglet Storage |
| `repartition("patient_id")` | transformation large | **oui** | `Exchange hashpartitioning(patient_id)` |
| `repartition(8)` | transformation large | oui | `Exchange RoundRobinPartitioning(8)` |
| `coalesce(1)` | transformation étroite | **non** | `Coalesce 1` |
| `readStream.schema(...).json(dossier)` | source de streaming | - | onglet Structured Streaming |
| `option("maxFilesPerTrigger", 1)` | réglage de source | - | une ligne par lot (`numInputRows`) |
| `writeStream.foreachBatch(f)` | sink | - | chaque lot = un DataFrame batch |
| `option("checkpointLocation", …)` | tolérance aux pannes | - | dossiers `offsets/`, `commits/`, `state/` |
| `trigger(processingTime="5 seconds")` | rythme | - | un lot au plus toutes les 5 s |
| `withWatermark("horodatage", "5 minutes")` | transformation | - | `EventTimeWatermark` ; `watermark` dans la progression |
| `groupBy(F.window(...))` en streaming | agrégation **avec état** | oui | `StateStoreRestore` / `StateStoreSave` ; `numRowsTotal`, `numRowsDroppedByWatermark` |
| `outputMode("update")` | mode de sortie | - | seules les fenêtres modifiées sortent |
| `start()` / `processAllAvailable()` / `stop()` | contrôle de requête | - | - |
| `streams.addListener` | monitoring | - | `onQueryProgress` à chaque lot |
| `_jvm.System.gc()` | GC de la JVM | - | laisse Spark supprimer les vieux fichiers de shuffle |

---

## 10. Questions probables de la prof

**Q : Micro-lots ou continu ?**
R : Micro-lots (le mode par défaut), déclenchés toutes les 5 s. Notre traitement prend environ 23 s par IRM (médiane 22,9 s) :
le mode continu (latence de l'ordre de la milliseconde) n'apporterait rien et ne prend pas en charge `foreachBatch` ni les agrégations.

**Q : Pourquoi `foreachBatch` ?**
R : Le traitement d'une IRM a besoin de fenêtres sans notion de temps (voisins), d'un `mapInPandas`,
du modèle et de plusieurs écritures. Spark refuse les fenêtres sans notion de temps sur un DataFrame
de streaming. Avec `foreachBatch`, chaque lot est un DataFrame batch, donc on réutilise **le même code
qu'à l'entraînement**. Pour la requête 2, le sink fichier n'accepte pas le mode update.

**Q : Expliquez le watermark avec votre exemple.**
R : Watermark = plus grande heure vue − 5 min. Après l'IRM de 08:16, il vaut 08:11. La fenêtre
[08:00, 08:10) est fermée et son état est supprimé. L'IRM de 08:01 arrive ensuite : elle est écartée
de l'agrégation (`numRowsDroppedByWatermark = 1`), mais la requête 1 la segmente quand même.
Avec 3 IRM seulement, le watermark n'était qu'à 07:59 : la même IRM n'était pas écartée, comme prévu.

**Q : Que se passe-t-il si le programme plante en plein streaming ?**
R : Grâce au checkpoint, la requête reprend au dernier lot validé, sans retraiter ni perdre de fichier.
Notre `main` vide les checkpoints au démarrage pour une démonstration reproductible ; en production, on les garderait.

**Q : Exactly-once ?**
R : La source fichiers et le checkpoint garantissent que chaque fichier est lu, mais avec `foreachBatch`,
Spark garantit seulement « au moins une fois » : un lot non validé est rejoué avec le même `batchId`.
Nos écritures sont donc **idempotentes** : chaque lot est écrit dans un fichier au nom fixe,
`lot_<batchId>.parquet`, remplacé s'il existe ; les blocs vont dans un dossier par lot, écrasé ; les
alertes déjà enregistrées ne sont pas réécrites. Résultat : un lot rejoué n'écrit rien en double. C'est
testé par une vraie reprise sur checkpoint (`test_lot_rejoue_sur_checkpoint_n_ecrit_rien_en_double`).

**Q (piège) : Pourquoi ne pas écrire chaque lot dans un dossier `lot_<batchId>` en mode overwrite ?**
R : Pour les voxels, c'est ce qu'on fait. Mais pour les résultats, ce dossier est la **source** de la
requête 2. Spark donne de nouveaux noms de fichiers (`part-…`) à chaque écriture, et la source fichiers
ne retient que les chemins déjà lus : le lot rejoué serait relu sous un nouveau nom, donc compté deux
fois dans les agrégats. D'où un nom de fichier fixe, mis en place avec `os.replace`.

**Q : Pourquoi environ 23 s par IRM ? Où est le goulot ?**
R : Lecture du NIfTI, features (3 fenêtres + jointure de symétrie) et prédiction, plus le surcoût fixe
d'environ 1 s par job Spark sur cette machine. Les détails sont dans `streaming_progression.jsonl` (`addBatch`).

**Q : Le Dice du streaming (0,46) est meilleur que celui du test (0,23). Le modèle s'est amélioré ?**
R : Non. 4 IRM sur 6 ont une grosse lésion, et le modèle marche bien sur les grosses lésions. Même tendance qu'au test.

**Q : Vous utilisez le masque en streaming. En vrai, on ne l'aurait pas.**
R : Exact. Le masque sert à calculer le Dice (évaluation) et, à l'ingestion, à garder les blocs hors
cerveau qui contiennent de la lésion (1 589 blocs sur 7,9 M pour les 40 patients, effet faible). En
production, on supprimerait le Dice et on garderait les blocs sur le seul critère du cerveau.

**Q : Pourquoi la native est-elle 28 fois plus rapide que la Pandas UDF ?**
R : La fonction native reste dans la JVM, en code généré. Une UDF doit envoyer les données à un
processus Python et les récupérer. Même avec Arrow (par lots), cette sérialisation domine quand le
calcul est trivial. L'UDF Python ligne à ligne est encore plus lente (pickle, une ligne à la fois).

**Q : Pourquoi AQE va-t-il plus vite ?**
R : Avec 200 partitions de shuffle pour un petit résultat, il y a 200 tâches presque vides par étape,
chacune avec son coût fixe. AQE regarde la taille réelle après le shuffle et fusionne : 27 tâches au
lieu de 408, 1,31 s au lieu de 6,30 s.

**Q : Le cache accélère toujours ?**
R : Non, et nous l'avons mesuré : quand les actions suivantes ne lisent pas les colonnes coûteuses,
Catalyst les supprime de lui-même, et le cache force à les calculer (8,46 s avec cache contre 6,17 s
sans). Le cache n'aide que si le calcul coûteux est vraiment réutilisé (×1,92 dans ce cas).

**Q : Pourquoi 16 partitions de shuffle ?**
R : 8 cœurs, des tables de quelques millions de lignes. 200 (le défaut) sans AQE : 53,84 s, 11,5 fois
plus lent. 16 avec AQE : 4,67 s. Le plus important est AQE, qui corrige un mauvais réglage.

**Q : Vos mesures sont-elles fiables ?**
R : Médiane de 3 répétitions, variantes à tour de rôle, mêmes données, même session pour les
variantes d'une expérience, résultat identique vérifié par assertion. Limites : 3 répétitions
seulement, une seule machine chargée par d'autres programmes, et le cache disque de Windows qui peut
favoriser une relecture (cas de DISK_ONLY).

**Q : Pourquoi l'écriture sans repartition fait 80 fichiers ?**
R : `partitionBy` ne déplace pas les données : chaque tâche écrit un fichier par valeur de
`patient_id` qu'elle contient. 8 tâches × 10 patients = 80 petits fichiers. `repartition("patient_id")`
met chaque patient dans une seule tâche → 10 fichiers. Ça coûte un shuffle, mais c'est 2,5 fois plus rapide au total (2,00 s contre 5,01 s).

**Q : Pourquoi un StreamingQueryListener alors que l'interface Spark montre déjà tout ?**
R : L'interface disparaît à l'arrêt de la session. Le listener garde une trace écrite de chaque lot
(JSON), qu'on peut analyser après coup : tableau, figure 08, preuve du watermark.

**Q : Que fait l'alerte, et le seuil de 50 mL ?**
R : Au-dessus de 50 mL prédits : ligne dans `logs/alertes.jsonl` et avertissement dans le journal.
C'est un seuil de démonstration. Comme le modèle surestime les grosses lésions, il produit des
fausses alertes près du seuil (51,6 mL prédits pour 43,8 réels).
