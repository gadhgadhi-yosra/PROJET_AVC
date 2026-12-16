# Soutenance : partie de Fayfa

**Fichiers** : `src/config.py`, `run_all.py`, `src/donnees.py`, `src/ingestion.py`,
`src/exploration.py`, `src/outils.py`, `tests/conftest.py`, `tests/test_config.py`,
`tests/test_donnees.py`, `tests/test_ingestion.py`, `tests/test_exploration.py`,
`pytest.ini`, `requirements.txt`.

**Ton histoire** : « des IRM brutes à une table de blocs fiable et explorée, sur une machine fragile ».

## 1. Rôle de ta partie dans le pipeline (5 lignes)

1. `config.py` fournit à tout le projet la session Spark unique, ses réglages et la surveillance de la RAM et du disque.
2. `donnees.py` tire 40 patients parmi les 1 453 sujets ATLAS et écrit un manifeste (les IRM ne sont pas copiées).
3. `ingestion.py` lit les NIfTI en parallèle (mapInPandas + nibabel), les ramène en blocs de ~2 mm et écrit une table Parquet partitionnée par patient, puis vérifie qu'aucune lésion n'est perdue.
4. `exploration.py` mesure en Spark SQL le déséquilibre, la taille des lésions et les écarts d'intensité entre centres. C'est ce qui justifie la normalisation par patient faite ensuite par Yosra.
5. `run_all.py` et les tests enchaînent et vérifient tout le projet.

---

## 2. `src/config.py` : le centre de contrôle

### Bloc « Chemins » (l. 16-46)
- `PROJET_DIR = Path(__file__).resolve().parents[1]` : le dossier `bigdata/` est retrouvé à partir
  de l'emplacement du fichier. **Pourquoi** : le code marche quel que soit le dossier d'où on le lance,
  sans chemin écrit en dur.
- `_chemin_env(nom, defaut)` : lit un chemin dans une variable d'environnement, sinon la valeur par
  défaut. **Pourquoi** : changer l'emplacement des données (`AVC_ATLAS_DIR`) sans toucher au code.
- `ATLAS_DIR = …/data/ATLAS3_Training_Raw` : les IRM sont **lues sur place, jamais copiées**.
- Un chemin par sortie (`VOXELS_DIR`, `FEATURES_DIR`, `CHECKPOINT_DIR`…) : chaque étape sait où lire et écrire.
- `SPARK_TMP_DIR = data/spark_tmp` : fichiers de shuffle et de débordement (spill) dans le projet,
  pas dans `%TEMP%`. **Pourquoi** : on peut les mesurer et les supprimer nous-mêmes.

### Bloc « Paramètres des expériences » (l. 48-92)
- `SEED = 42` partout : reproductibilité.
- `TAILLE_BLOC_MM = 2.0`, `SEUIL_LESION = 0.5`, `SEUIL_CERVEAU = 0.5` : taille des blocs et règles d'étiquetage (voir l'ingestion).
- `PARALLELISME_NIFTI = 2` : nombre de NIfTI lus en même temps. Mesuré : avec 8 lectures
  simultanées, un worker Python a été tué faute de mémoire ; avec 4, la RAM libre est descendue
  à 0,94 Go. On est passé à 2 après l'incident du fichier d'échange. Ingestion des 40 patients
  avec 2 : **45,3 s**.
- `MIN_DISQUE_GO = 8`, `MIN_RAM_GO = 1`, `SURVEILLANCE_PERIODE_S = 5` : seuils de la surveillance.
- `PART_TEST = 0.3`, `N_FOLDS = 3`, `RATIO_SAIN_LESION = 3.0`, `VOISINAGE_METHODE = "fenetres"` : utilisés par Yosra.
- Paramètres du streaming (fenêtre de 10 min, watermark de 5 min, déclenchement toutes les 5 s, alerte à 50 mL) : utilisés par Anas.
- Motifs des fichiers ATLAS (`MOTIF_T1`, `SUFFIXE_MASQUE`…) : structure BIDS `<centre>/sub-*/ses-*/anat/`.

### Bloc « Paramètres Spark » (l. 94-115), ligne par ligne
| Réglage | Valeur | Pourquoi |
|---|---|---|
| `SPARK_MASTER` | `local[*]` | Une seule machine, 8 cœurs. En local, driver et exécuteurs sont dans **la même JVM**. |
| `spark.driver.memory` | `2g` | En local, c'est la mémoire de tout Spark. Avec 6g puis 4g, la RAM libre est tombée à 0,03 Go, Windows a agrandi son fichier d'échange jusqu'à 27,6 Go et le disque s'est rempli. |
| `spark.sql.shuffle.partitions` | `16` | Défaut 200 : beaucoup trop de petites tâches pour 8 cœurs et quelques millions de lignes. Mesuré par Anas : 53,84 s avec 200 sans AQE, 4,67 s avec 16 et AQE. |
| `spark.sql.adaptive.enabled` + `coalescePartitions.enabled` | `true` | AQE fusionne les petites partitions après un shuffle. Mesuré : 27 tâches au lieu de 408. |
| `spark.sql.execution.arrow.pyspark.enabled` | `true` | `toPandas()` et `createDataFrame(pandas)` passent par Arrow (format colonne) : bien plus rapide que la sérialisation ligne par ligne. |
| `arrow.maxRecordsPerBatch` | `20000` | Taille des lots Arrow envoyés aux workers Python (le défaut est 10 000). Aucune mesure dédiée : si on te le demande, dis-le. |
| `spark.sql.session.timeZone` | `UTC` | Corrige un bug réel du streaming : une heure locale relue en UTC donnait un décalage d'une heure. |
| `spark.sql.warehouse.dir` | `data/spark-warehouse` | Rien n'est écrit hors du projet. |
| `spark.ui.showConsoleProgress` | `false` | Journaux lisibles (pas de barres de progression). |
| `…faulthandler.enabled` | `true` | Trace Python complète si un worker plante. Le premier plantage de l'ingestion n'en avait aucune. |

### `get_logger` (l. 119-134)
Un logger avec deux sorties : console et `logs/projet.log`. `if logger.handlers: return logger`
évite d'ajouter les sorties deux fois (sinon chaque ligne serait écrite en double).
`propagate = False` : pas de double affichage par le logger racine.

### `configurer_environnement` (l. 138-153)
- `PYSPARK_PYTHON = sys.executable` : les workers Python utilisent **le même Python que le driver**
  (celui du venv, avec nibabel). Sinon, un worker pourrait démarrer avec un autre Python sans nibabel.
- `SPARK_LOCAL_DIRS = spark_tmp` : où Spark écrit ses fichiers temporaires.
- Sous Windows, `HADOOP_HOME` doit contenir `bin/winutils.exe` : Spark écrit ses fichiers avec les
  bibliothèques Hadoop, qui en ont besoin sous Windows. Sans lui, on s'arrête avec un message clair.

### Contrôle des ressources (l. 156-182)
- `RessourcesInsuffisantes(SystemExit)` : un arrêt volontaire, pas un plantage.
- `ressources_libres()` : espace libre du disque du projet (`shutil.disk_usage`) et RAM disponible (`psutil`).
- `verifier_ressources()` : appelée **avant** de démarrer Spark. Sous les seuils → message clair et arrêt.

### Classe `Surveillance` (l. 185-230) : le fil de surveillance
- Un fil (`threading.Thread`, `daemon=True` : il ne bloque pas la sortie du programme) qui mesure
  toutes les 5 s le disque et la RAM.
- `self._stop.wait(self.periode_s)` sert d'attente **interruptible** : `arreter()` réveille le fil tout de suite.
- `controler()` garde les **minimums** observés (journalisés à la fin) et appelle `action` si un seuil est franchi.
- `action` et `mesure` peuvent être remplacées : c'est ce qui permet de la tester sans vraie machine pleine (`test_config.py`).

### `_arret_urgence` et `lancer` (l. 233-262)
- `_arret_urgence` : `cancelAllJobs()` puis `stop()`. Le fil principal, qui attendait un résultat
  Spark, reçoit une erreur (job annulé) ; `lancer` transforme cette erreur en message clair et en
  **code de sortie 2**.
- **Alternative écartée** : interrompre le fil principal (`_thread.interrupt_main`). L'interruption
  tombait au milieu d'un échange Py4J (Python ↔ JVM) et donnait des erreurs confuses (« reentrant call »).
- `lancer(main)` : si l'erreur ne vient pas de la surveillance (`_alerte_surveillance is None`), on la
  relance telle quelle (`raise`). Les vrais bugs ne sont jamais masqués (testé).
- Le code 2 sert à `run_all.py --relances` : « arrêt par la surveillance, on peut relancer ».

### `nettoyer_spark_tmp`, `get_spark`, `stop_spark` (l. 265-330)
- `get_spark()` renvoie **toujours la même session** (variable globale `_spark`). Ordre important :
  1. vérifier les ressources, 2. fixer l'environnement, 3. vider les restes de `spark_tmp`,
  4. `atexit.register(stop_spark)` (arrêt même si le script plante), 5. créer la session avec tous
  les réglages, 6. `setLogLevel("ERROR")`, 7. démarrer la surveillance.
- `getOrCreate()` : réutilise une session existante si besoin.
- `stop_spark()` : arrête la surveillance, journalise les minimums, arrête Spark, vide `spark_tmp`.
  Un appel explicite à la fin évite une erreur Py4J « ConnectionReset » vue quand l'arrêt était laissé à `atexit`.

---

## 3. `run_all.py` : tout enchaîner

- `ETAPES` : (nom, module, accepte `--limite`). Ordre : donnees → ingestion → exploration → features → modelisation → avance → streaming → optimisation.
- `executer` : chaque étape tourne dans **son propre processus** (`subprocess.call([python, "-m", module])`).
  **Pourquoi** : une session Spark à la fois, et la mémoire de la JVM est rendue au système entre deux étapes.
- `executer_avec_relances` : si le code de sortie est 2 (surveillance), attendre 60 s, puis que la
  RAM remonte à 2,5 Go (`attendre_ram`), et relancer. Les étapes longues reprennent depuis leur point de reprise.
- Options : `--rapide` (3 patients, grille réduite), `--depuis`, `--seulement`, `--sans-tests`, `--relances N`.
- On s'arrête à la première étape en échec. Les tests (pytest) tournent à la fin. Un résumé donne la durée de chaque étape.

Commande : `python run_all.py --relances 30`.

---

## 4. `src/donnees.py` : choisir les patients

- `@dataclass Patient` : identifiant, centre, chemins **relatifs** à `ATLAS_DIR`, délai depuis l'AVC, dimensions.
- `decouvrir_patients` : `atlas_dir.glob(MOTIF_T1)` trouve chaque IRM T1. On en déduit le nom du
  masque (`prefixe + SUFFIXE_MASQUE`). **Sujet sans masque → ignoré** (avec un avertissement).
  Le centre vient du CSV de métadonnées, sinon du nom du dossier.
  `patient_id = prefixe.split("_")[0]` → `sub-r001s001`.
- `selectionner` : `sorted(...)` **puis** `random.Random(seed).sample(...)`. **Pourquoi trier
  d'abord** : `glob` ne garantit pas l'ordre des fichiers ; après tri, le tirage ne dépend que de la
  graine (testé avec une liste inversée).
- `verifier_entetes` : `nib.load` ne lit que l'**en-tête** (le volume n'est chargé que si on accède
  aux données). On exclut un patient si l'IRM et le masque n'ont pas les mêmes dimensions.
- `ecrire_manifeste` / `lire_manifeste` : un CSV de 40 lignes.
- Résultat : 1 453 sujets complets dans 55 centres → 40 patients de 22 centres.
- **Pas de Spark ici** : 1 453 petits fichiers d'en-tête, Python suffit.

---

## 5. `src/ingestion.py` : des NIfTI à la table de blocs

### Pourquoi des blocs ?
Les 40 patients ont 123,4 millions de voxels de cerveau. Un modèle voxel par voxel serait énorme,
et les tailles de voxel diffèrent selon le centre (1 mm, 0,5 mm pour SOOP, un axe à 3 mm pour R032).
On ramène tout sur une grille commune d'environ 2 mm : **7 931 189 blocs**.

### `taille_bloc(zooms)` (l. 37-39)
`round(2.0 / taille_du_voxel)` sur chaque axe, au minimum 1. Exemples réels : 1 mm → 2×2×2 ;
SOOP 0,5 mm → 4×4×4 ; R032 → 2×1×2 ; R046 → 3 sur un axe.

### `_blocs(tranche, bloc, n_blocs)` (l. 42-48), ligne importante
```python
t.reshape(nx, bx, ny, by, bz).mean(axis=(1, 3, 4))
```
Moyenne par blocs **vectorisée** avec numpy. On complète d'abord avec des zéros (`np.pad`) pour que
les dimensions soient des multiples de la taille du bloc. Aucune boucle Python sur les voxels.

### `agreger_volume` (l. 51-83) : le cœur de l'ingestion
- On lit le volume **tranche par tranche** le long de z (`bz` coupes à la fois). **Pourquoi** : un
  volume SOOP (370×528×528 en float64) fait environ 780 Mo en mémoire, avec ~3 Go libres sur la machine.
- Pour chaque bloc : `intensite` = moyenne ; `frac_cerveau` = part de voxels non nuls (l'IRM fournie
  a déjà le crâne retiré, donc 0 = hors cerveau) ; `frac_lesion` = part de voxels du masque.
- `garde = (frac_cerveau >= 0.5) | (frac_lesion > 0)` : on retire les blocs hors cerveau, **sauf
  s'ils contiennent de la lésion**. Pourquoi : ne perdre aucun voxel de lésion (le contrôle le vérifie).
  Limite à connaître (fuite faible) : voir la section Questions.
- `label = frac_lesion >= 0.5 - 1e-6` : la petite tolérance absorbe les erreurs d'arrondi des flottants (4/8 doit donner exactement 0,5).

### `lire_patient` (l. 86-96)
`nib.load(..., keep_file_open=True)` puis `t1.dataobj[:, :, z0:z1]` : on lit seulement les coupes
demandées. `keep_file_open` garde le fichier gzip ouvert, pour ne pas le relire depuis le début à chaque tranche.

### `_udf_voxels(lots)` (l. 99-106) : la fonction exécutée par les workers
Reçoit un **itérateur de DataFrames pandas** (lots de lignes du manifeste) et **produit** (`yield`)
un DataFrame pandas de blocs par patient. `del df` libère le patient avant de lire le suivant.

### `_udf_controle` (l. 109-124)
Pour chaque patient, compte dans le volume d'origine les voxels de lésion et de cerveau (par
tranches de 32 coupes), et donne l'orientation (`aff2axcodes`, par ex. « LAS »).

### `manifeste_spark` (l. 127-139), ligne par ligne
```python
groupes = [lignes[k::n] for k in range(n)]
rdd = spark.sparkContext.parallelize(range(n), numSlices=n).flatMap(lambda k: groupes[k])
```
- On crée exactement `n = PARALLELISME_NIFTI` partitions : au plus `n` NIfTI lus en même temps.
- `lignes[k::n]` distribue les patients **en alternance**. Dans le manifeste, les gros volumes d'un
  même centre (SOOP) se suivent. Un découpage en morceaux contigus les aurait mis dans la même
  partition. Testé : 10 patients, 4 partitions → `[p0,p4,p8] [p1,p5,p9] [p2,p6] [p3,p7]`.
- **Alternative écartée** : `createDataFrame(liste).repartition(n)`. Elle ajoute un shuffle, et la
  répartition par hash ne garantit pas l'équilibre.

### `ingerer` (l. 142-149)
```python
voxels = manifeste.mapInPandas(_udf_voxels, SCHEMA_VOXELS)
voxels.write.mode("overwrite").partitionBy("patient_id").parquet(...)
```
- `mapInPandas` : transformation étroite, sans shuffle. Spark envoie les lignes au worker Python
  en lots Arrow et récupère des DataFrames pandas. **Pourquoi** : Spark ne sait pas lire le NIfTI,
  nibabel oui. Le schéma est donné à l'avance (`SCHEMA_VOXELS`) : Spark n'a pas à le deviner.
- **Alternative écartée** : `sc.binaryFiles`, qui charge chaque fichier entier en mémoire sous forme
  d'octets. Impossible avec un SOOP de 780 Mo une fois décompressé.
- `write.partitionBy("patient_id")` : **action**. Un dossier par patient (`patient_id=sub-…`).
  **Pourquoi** : presque toutes les requêtes suivantes travaillent par patient, et un filtre sur
  `patient_id` ne lit qu'un dossier (élagage mesuré par Anas : 3 tâches au lieu de 17).
- **Parquet plutôt que CSV** : format colonne compressé, typé, qui garde le schéma et permet de ne
  lire que les colonnes utiles. Résultat : 24 Mo pour 7,9 M blocs.

### `controler_lesions` (l. 152-189) : la preuve qu'on ne perd rien
- Les comptes d'origine (`_udf_controle` via `mapInPandas`) et la table de blocs sont enregistrés
  comme **vues temporaires** (`createOrReplaceTempView`), puis une requête **Spark SQL** avec une CTE (`WITH agrege AS …`).
- `lesion_reconstituee = ROUND(SUM(frac_lesion) × voxels_par_bloc)` : doit être **égal** au nombre de voxels de lésion d'origine.
- `LEFT JOIN` : un patient absent de la table de blocs apparaît quand même (avec des `COALESCE(…, 0)`).
- Statut : `PERTE` (écart ≠ 0 → le script s'arrête avec une erreur), `DISPARUE au seuil` (lésion
  présente mais aucun bloc à label 1 → avertissement), `ok`.
- Résultat sur 40 patients : **écart nul partout, aucune lésion disparue**. La plus petite (28 voxels, sub-r009s035) garde 3 blocs.
- `.toPandas()` : 40 lignes seulement.

### `orientation(axcodes)` (l. 192-204)
Pour chaque direction anatomique (gauche-droite, avant-arrière, bas-haut), donne l'axe de la grille
et le sens. Exemple : `"LAS"` → axe gauche-droite = 0, avant-arrière = 1 vers l'avant, bas-haut = 2
vers le haut. **Pourquoi** : les centres n'enregistrent pas les volumes dans la même orientation
(RAS ou LAS ici). Yosra en a besoin pour la symétrie gauche-droite et les positions.

### `ecrire_table_patients` (l. 207-217)
Table statique de 40 lignes (centre, délai, orientation, taille et volume des blocs, volume de
lésion) construite en pandas, puis `coalesce(1)` : un seul fichier Parquet, sans shuffle.

### `main` (l. 220-259)
Lit le manifeste → ingestion (45,3 s) → `count()` et `distinct().count()` (contrôle : 7 931 189
blocs, 40 patients) → contrôle des lésions → table patients → erreur si PERTE.

---

## 6. `src/exploration.py` : comprendre les données (Spark SQL)

- `enregistrer_vues` : vues `voxels`, `patients`, et `cerveau` (blocs de cerveau + centre, par une jointure SQL).
- `desequilibre` : `GROUP BY label` (2 lignes) et une ligne par patient avec `AVG(label)` = part de lésion.
  Résultat : **2,01 %**, 49 sains pour 1 ; de 0,001 % à 23,35 % selon le patient.
- `classes_taille` : `CASE WHEN` sur le volume → 4 classes (9 / 12 / 14 / 5 patients). Ces classes servent à stratifier le découpage de Yosra.
- `intensite_par_patient` : `percentile_approx(intensite, array(0.05, …, 0.95), 2000)`.
  **Pourquoi approché** : un quantile exact demande de trier toutes les valeurs. L'approximation
  (précision réglée par 2000) se calcule en une passe.
- `cerveau_zscore` : statistiques par patient (`groupBy` → 40 lignes) jointes **en broadcast**
  (`F.broadcast(stats)`) : la grande table n'est pas déplacée. C'est un aperçu de la normalisation de Yosra.
- `histogramme(df, valeur, largeur, groupe)` : `floor(valeur / largeur)` donne la classe, puis
  `groupBy(groupe, bin).count()`. **Seuls les comptes reviennent au driver**, jamais les 7,9 M lignes.
  La densité est calculée ensuite en pandas.
- `rapport_inter_intra` : écart-type des médianes entre patients / largeur moyenne P25-P75 dans un patient.
  **1,75 en brut → 0,06 après z-score**. Les écarts entre patients deviennent négligeables.
- Résultats clés : médiane d'intensité de 43,8 (R032) à 2 540 (R001), **facteur 58** ; après z-score,
  les lésions sont plus sombres (z moyen −0,51 contre +0,01 pour le sain), ce qu'on attend en T1.
- Figures 01 à 05 (`matplotlib.use("Agg")` : pas de fenêtre, on écrit seulement des PNG). Durée : 39 s.
- `style_axes` et les couleurs sont réutilisés par les autres modules pour un style commun.

## 7. `src/outils.py`
`vers_markdown(df)` : tableau markdown sans dépendance de plus (`tabulate` n'est pas nécessaire).
Booléens → oui/non, flottants arrondis, `|` échappé.

## 8. Tests (ta partie)

- `pytest.ini` : `pythonpath = .` (pour `import src`), marqueur `spark`.
- `conftest.py` :
  - tout test qui utilise la fixture `spark` est marqué `spark` (`pytest -m "not spark"` = tests rapides) ;
  - la fixture `spark` (portée session) démarre **une** session pour tous les tests, avec 2 partitions de shuffle (petites tables) ;
  - `pytest_sessionfinish` : si la surveillance a arrêté Spark, pytest sort avec le code 2 (comme les scripts), ce qui permet la relance automatique.
- `test_config.py` : seuils (arrêt), surveillance avec des mesures simulées, arrêt d'urgence avec une
  fausse session (`cancelAllJobs` puis `stop`), `lancer` → code 2, et les vraies erreurs passent.
- `test_donnees.py` : fausse arborescence ATLAS : sujet sans masque ignoré, tirage indépendant de l'ordre, dimensions incohérentes exclues.
- `test_ingestion.py` : taille des blocs ; moyenne et label d'un bloc calculés à la main ; **conservation
  de la lésion** (somme des fractions × 8 = voxels d'origine) ; seuil ; répartition en alternance ;
  ingestion Spark de bout en bout avec un cas « DISPARUE au seuil » construit exprès.
- `test_exploration.py` : densité d'histogramme (aire = 1), z-score identique pour deux patients d'échelles ×100.

---

## 9. Commandes Spark de ta partie

| Commande | Type | Shuffle ? | Dans `explain()` / l'interface |
|---|---|---|---|
| `SparkSession.builder…getOrCreate()` | création de la session | - | onglet Environment : nos réglages |
| `sparkContext.parallelize(range(n), n).flatMap(...)` | transformation (RDD) | non | n partitions, une tâche par partition |
| `createDataFrame(rdd ou pandas, schéma)` | transformation | non | `Scan ExistingRDD` / `LocalTableScan` |
| `mapInPandas(fn, schéma)` | transformation étroite | non | opérateur `MapInPandas` (workers Python, Arrow) |
| `write.mode("overwrite").partitionBy("patient_id").parquet()` | **action** | non (une tâche écrit un fichier par patient rencontré) | job d'écriture ; un dossier par patient |
| `spark.read.parquet()` | transformation (lit seulement le schéma) | non | `Scan parquet`, avec `PartitionFilters` / `PushedFilters` |
| `count()` | **action** | petit : agrégat partiel puis final | `HashAggregate → Exchange SinglePartition → HashAggregate` |
| `select("patient_id").distinct().count()` | **action** | oui | `HashAggregate` + `Exchange hashpartitioning` |
| `createOrReplaceTempView` | rien n'est calculé | - | - |
| `spark.sql("… GROUP BY …")` | transformation | oui | `HashAggregate (partiel) → Exchange → HashAggregate (final)` |
| `LEFT JOIN` de la vue natif (40 lignes) avec l'agrégat | transformation | Spark diffuse la petite table si elle passe sous le seuil | `BroadcastHashJoin` ou `SortMergeJoin` |
| `percentile_approx` | agrégat | oui | `ObjectHashAggregate` |
| `F.broadcast(stats)` + `join` | transformation | **pas de shuffle de la grande table** | `BroadcastExchange` + `BroadcastHashJoin` |
| `withColumn("bin", floor(...))` | transformation étroite | non | `Project` |
| `toPandas()` / `collect()` | **action** | - | rapatrie le résultat au driver (toujours un petit agrégat chez nous) |
| `coalesce(1)` | transformation étroite | **non** (fusionne des partitions sans redistribuer) | `Coalesce 1` |
| `cancelAllJobs()` / `stop()` | arrêt | - | jobs « cancelled » dans l'interface |

---

## 10. Questions probables de la prof

**Q : Pourquoi `local[*]` et pas un cluster ?**
R : Une seule machine disponible. Le code ne dépend pas du mode : `AVC_SPARK_MASTER` permet de
pointer vers un cluster sans rien changer d'autre.

**Q : Pourquoi seulement 2 Go pour le driver alors que la machine a 15,8 Go ?**
R : Seuls ~3 Go sont libres au repos. Avec 6 Go puis 4 Go, la RAM libre est tombée à 0,03 Go,
Windows a agrandi son fichier d'échange jusqu'à 27,6 Go et le disque s'est rempli. Avec 2 Go,
Spark déborde sur disque (`spark_tmp`) au lieu de mettre le système en danger.

**Q : À quoi sert la surveillance ? Spark ne gère pas déjà la mémoire ?**
R : Spark gère son tas Java, pas la RAM des autres programmes ni le fichier d'échange. Cas réel :
un autre programme a pris 4,9 Go pendant nos calculs. La surveillance a annulé les jobs proprement
et le script a été relancé quand la RAM est remontée.

**Q : Pourquoi le code de sortie 2 ?**
R : Pour distinguer « arrêté par manque de ressources, on peut relancer » (2) d'un vrai bug (1).
`run_all.py --relances` ne relance que le code 2.

**Q : Pourquoi des blocs de 2 mm et pas les voxels ?**
R : 123 M voxels de cerveau rien que pour 40 patients, avec des tailles de voxel différentes selon
les centres. Les blocs donnent une grille commune et une table de 7,9 M lignes. Le prix : une
lésion plus petite qu'un demi-bloc ne donne aucun bloc à label 1. Ce cas est contrôlé, et il
n'arrive jamais sur nos 40 patients.

**Q : Pourquoi le seuil de lésion à 0,5 ?**
R : C'est le vote majoritaire : un bloc est « lésion » si au moins la moitié de ses voxels le sont.
Le contrôle montre qu'aucune lésion ne disparaît à ce seuil (la plus petite, 28 voxels, garde 3 blocs).
Un seuil plus bas gonflerait le volume des lésions.

**Q : Pourquoi `mapInPandas` et pas une UDF ?**
R : Il faut lire un fichier entier par patient et produire des milliers de lignes : c'est une
transformation « 1 ligne → N lignes », que `mapInPandas` fait directement. Une UDF renvoie une
valeur par ligne. Anas a aussi mesuré qu'une UDF Python est environ 37 fois plus lente qu'une fonction
native (12,42 s contre 0,34 s) : on n'en utilise que pour ce que Spark ne sait pas faire (lire du NIfTI).

**Q : Comment savez-vous que l'agrégation ne perd rien ?**
R : `controler_lesions` : somme des fractions de lésion × voxels par bloc = voxels de lésion
d'origine, pour chacun des 40 patients (écart nul). Un test unitaire le vérifie aussi sur des données aléatoires.

**Q (piège) : L'ingestion utilise le masque pour choisir les blocs. N'est-ce pas une fuite ?**
R : Oui, un peu, et nous l'avons mesurée. Un bloc hors cerveau (`frac_cerveau < 0,5`) est gardé
s'il contient de la lésion : 1 589 blocs sur 7,9 M sont dans ce cas, dont 638 étiquetés lésion
(0,4 % des blocs de lésion). L'effet sur le modèle est faible (importance de `frac_cerveau` : 0,004
dans la forêt). Pour un déploiement sans masque, il faudrait garder les blocs sur le seul critère
du cerveau. C'est un changement d'une ligne (`garde`).

**Q : Pourquoi partitionner par `patient_id` ?**
R : Toutes les étapes travaillent par patient (normalisation, voisins, découpage). Un filtre sur un
patient ne lit qu'un dossier : 3 tâches contre 17 (mesuré). Il y a 40 valeurs, donc ni trop de petits fichiers ni trop peu de dossiers.

**Q : Pourquoi trier avant de tirer les patients ?**
R : L'ordre de `glob` dépend du système de fichiers. Après tri, seule la graine décide (testé avec une liste inversée).

**Q : Pourquoi `percentile_approx` ?**
R : Un quantile exact trie toute la colonne. L'approximation se calcule en une passe avec une
précision réglable (2000), largement suffisante pour une figure.

**Q : Que montre l'exploration et à quoi sert-elle ?**
R : Le déséquilibre (2 % de lésion, d'où le sous-échantillonnage et l'AUC PR chez Yosra) et un
facteur 58 sur l'intensité médiane entre patients (d'où le z-score par patient : rapport de
dispersion 1,75 → 0,06).

**Q : Pourquoi chaque étape dans un processus séparé ?**
R : Une session Spark à la fois, et la JVM rend sa mémoire au système entre deux étapes. Si une
étape échoue, on reprend avec `--depuis` sans tout refaire.

**Q : Qu'est-ce que `winutils.exe` ?**
R : Spark écrit ses fichiers avec les bibliothèques Hadoop, qui ont besoin de cet utilitaire sous
Windows. Sans lui, l'écriture Parquet échoue. Le code vérifie sa présence et s'arrête avec un message clair.
