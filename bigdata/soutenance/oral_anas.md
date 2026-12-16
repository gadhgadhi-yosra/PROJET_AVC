# Texte d'oral : Anas (Spark avancé, streaming, monitoring, optimisation, notebook)

Pour chaque bloc : la ligne de code, puis la phrase à dire. Ordre de passage : `avance.py`, `simulateur.py`, `streaming.py`, `monitoring.py`, `optimisation.py`, le notebook, puis les tests.

**À dire (ouverture) :** « Yosra a produit un modèle et son seuil. Je présente les mesures des techniques Spark avancées, la segmentation en continu d'IRM qui arrivent, le monitoring, et les mesures d'optimisation. »


## `src/avance.py`

**À dire (introduction) :** « Ce fichier sert à mesurer quatre techniques Spark : broadcast, exécution adaptative, élagage de partitions et UDF. Pour chacune, on compare des variantes qui donnent le même résultat, avec leur plan et leur temps. »

*lignes 1 à 14*

```python
"""Étape 7 : techniques Spark avancées, mesurées et documentées.

Chaque expérience compare deux (ou trois) variantes d'une même requête : même résultat,
plan physique (explain) et temps médian sur plusieurs mesures exécutées à tour de rôle.

1. Broadcast join contre sort-merge join (jointure voxels x infos patients)
2. Adaptive Query Execution activée ou non (nombre de tâches, fusion des partitions)
3. Élagage des partitions Parquet (filtre sur patient_id, colonne de partitionnement)
4. Pandas UDF contre UDF Python ligne à ligne contre fonction native
5. Fonctions de fenêtre : rappel des mesures de l'étape 5 (plans enregistrés)

Résultats : reports/spark_avance.csv, reports/spark_avance.md, plans dans reports/plans/.

Usage : python -m src.avance [--limite N]
```

**À dire :** « Ici, on liste les expériences et on rappelle la méthode : même résultat, plan physique, et temps médian sur des mesures faites à tour de rôle. »

*lignes 31 à 32*

```python
log = config.get_logger("avance")
PLANS_DIR = config.REPORTS_DIR / "plans"
```

**À dire :** « Ici, le logger et le dossier où on enregistre les plans. »

*lignes 35 à 40*

```python
def mesurer(spark, variantes: dict, repetitions: int = 3, reglages: dict | None = None) -> dict:
    """Exécute chaque variante à tour de rôle ; renvoie durées, résultat et plan final (après exécution).

    variantes : nom -> fonction sans argument qui renvoie un DataFrame (petit résultat)
    reglages  : nom -> {clé de configuration: valeur} appliqués pendant la variante
    """
```

**À dire :** « Cette fonction mesure des variantes. Chaque variante est une fonction qui renvoie un DataFrame, avec éventuellement des réglages Spark propres. »

*lignes 41 à 42*

```python
reglages = reglages or {}
res = {nom: {"durees": [], "taches": []} for nom in variantes}
```

**À dire :** « Ici, on prépare les durées et les nombres de tâches de chaque variante. »

*lignes 43 à 44*

```python
for rep in range(repetitions):
    for nom, fabrique in variantes.items():
```

**À dire :** « Ici, on exécute les variantes à tour de rôle, A, B, A, B, pour qu'aucune ne profite d'une machine plus chaude. »

*lignes 45 à 47*

```python
anciens = {k: spark.conf.get(k) for k in reglages.get(nom, {})}
for k, v in reglages.get(nom, {}).items():
    spark.conf.set(k, v)
```

**À dire :** « Ici, on garde les anciens réglages et on applique ceux de la variante. »

*lignes 48 à 49*

```python
groupe = f"mesure-{nom}-{rep}"
spark.sparkContext.setJobGroup(groupe, nom)
```

**À dire :** « Ici, on étiquette les jobs de cette mesure, pour compter leurs tâches ensuite. »

*lignes 50 à 53*

```python
df = fabrique()
debut = time.perf_counter()
lignes = df.collect()   # résultats agrégés : quelques lignes
res[nom]["durees"].append(time.perf_counter() - debut)
```

**À dire :** « Ici, on construit la requête et on chronomètre le collect. Les résultats sont toujours de petits agrégats. »

*ligne 54*

```python
res[nom]["taches"].append(nombre_taches(spark, groupe))
```

**À dire :** « Ici, on compte les tâches lancées. »

*lignes 55 à 58*

```python
if rep == 0:
    res[nom]["resultat"] = sorted(tuple(v for v in r)
                                  for r in lignes)
    res[nom]["plan"] = plan_physique(df)   # plan final (AQE) après exécution
```

**À dire :** « Ici, à la première répétition, on garde le résultat et le plan après exécution, c'est-à-dire le plan final de l'exécution adaptative. »

*lignes 59 à 63*

```python
for k, v in anciens.items():
    if v is None:
        spark.conf.unset(k)   # réglage absent au départ : on revient à la valeur par défaut
    else:
        spark.conf.set(k, v)
```

**À dire :** « Ici, on remet les réglages comme avant, avec unset s'ils n'existaient pas au départ : c'était un bug qu'on a corrigé. »

*ligne 64*

```python
spark.sparkContext._jvm.System.gc()
```

**À dire :** « Ici, on demande un passage du ramasse-miettes Java, pour libérer les fichiers de shuffle de la mesure. »

*lignes 65 à 66*

```python
spark.sparkContext.setJobGroup("", "")
return res
```

**À dire :** « Ici, on enlève l'étiquette et on renvoie les mesures. »

*lignes 69 à 70*

```python
def nombre_taches(spark, groupe: str) -> int:
    """Nombre total de tâches lancées par les jobs d'un groupe (via le statusTracker)."""
```

**À dire :** « Cette fonction compte les tâches d'un groupe de jobs. »

*lignes 71 à 72*

```python
suivi = spark.sparkContext.statusTracker()
total = 0
```

**À dire :** « Ici, on prend le suivi des jobs de Spark. »

*lignes 73 à 77*

```python
for job_id in suivi.getJobIdsForGroup(groupe):
    job = suivi.getJobInfo(job_id)
    for stage_id in (job.stageIds if job else []):
        stage = suivi.getStageInfo(stage_id)
        total += stage.numTasks if stage else 0
```

**À dire :** « Ici, pour chaque job du groupe, on additionne le nombre de tâches de chacune de ses étapes. C'est la preuve la plus claire de l'effet de l'exécution adaptative et de l'élagage. »

*ligne 78*

```python
return total
```

**À dire :** « Ici, on renvoie le total. »

*lignes 81 à 83*

```python
def memes_resultats(a: list, b: list, tol: float = 1e-9) -> bool:
    """Égalité des lignes de résultat, à une tolérance relative près pour les flottants
    (l'ordre de sommation change avec le plan, donc les derniers chiffres aussi)."""
```

**À dire :** « Cette fonction vérifie que deux variantes donnent le même résultat, avec une petite tolérance sur les nombres à virgule, parce que l'ordre des additions change avec le plan. »

*lignes 84 à 85*

```python
if len(a) != len(b):
    return False
```

**À dire :** « Ici, des nombres de lignes différents, c'est un résultat différent. »

*lignes 86 à 88*

```python
for la, lb in zip(a, b):
    if len(la) != len(lb):
        return False
```

**À dire :** « Ici, on compare ligne à ligne. »

*lignes 89 à 92*

```python
for va, vb in zip(la, lb):
    if isinstance(va, float) and isinstance(vb, float):
        if abs(va - vb) > tol * max(1.0, abs(va), abs(vb)):
            return False
```

**À dire :** « Ici, pour les nombres à virgule, on tolère un écart relatif d'un milliardième. »

*lignes 93 à 95*

```python
        elif va != vb:
            return False
return True
```

**À dire :** « Ici, les autres valeurs doivent être strictement égales. »

*lignes 98 à 101*

```python
def bilan(experience: str, res: dict, commentaire: dict | None = None) -> list[dict]:
    lignes = []
    reference = None
    for nom, r in res.items():
```

**À dire :** « Cette fonction met en forme les résultats d'une expérience, en prenant la première variante comme référence. »

*lignes 102 à 103*

```python
fichier = PLANS_DIR / f"avance_{experience}_{nom}.txt".replace(" ", "_")
fichier.write_text(r["plan"], encoding="utf-8")
```

**À dire :** « Ici, on enregistre le plan de chaque variante dans un fichier. »

*lignes 104 à 105*

```python
if reference is None:
    reference = r["resultat"]
```

**À dire :** « Ici, on garde le résultat de référence. »

*lignes 106 à 112*

```python
lignes.append({"experience": experience, "variante": nom,
               "duree_mediane_s": round(float(np.median(r["durees"])), 2),
               "durees_s": " / ".join(f"{d:.2f}" for d in r["durees"]),
               "taches": int(np.median(r["taches"])),
               "meme_resultat": memes_resultats(r["resultat"], reference),
               **compter_operateurs(r["plan"]), "plan": fichier.name,
               "commentaire": (commentaire or {}).get(nom, "")})
```

**À dire :** « Ici, une ligne par variante : durée médiane, nombre de tâches, même résultat ou non, et nombre d'opérateurs du plan. »

*ligne 113*

```python
return lignes
```

**À dire :** « Ici, on renvoie les lignes. »

*lignes 117 à 118*

```python
def exp_jointure(spark, voxels, patients) -> list[dict]:
    """La table patients (40 lignes) est diffusée à chaque tâche : pas de shuffle de la grande table."""
```

**À dire :** « Cette expérience compare broadcast et sort-merge pour joindre les 7,9 millions de blocs à la table des 40 patients. »

*lignes 119 à 122*

```python
def requete(diffuser: bool):
    p = F.broadcast(patients) if diffuser else patients
    return voxels.join(p, "patient_id").groupBy("site").agg(F.count("*").alias("n"),
                                                             F.avg("intensite").alias("moyenne"))
```

**À dire :** « Ici, la requête : jointure, puis comptage et moyenne par centre, avec ou sans l'indice broadcast. »

*lignes 123 à 124*

```python
sans_broadcast = {"spark.sql.autoBroadcastJoinThreshold": "-1",
                  "spark.sql.adaptive.autoBroadcastJoinThreshold": "-1"}
```

**À dire :** « Ici, pour forcer le sort-merge, on met les deux seuils de diffusion à -1. Sinon l'exécution adaptative repasserait en broadcast. »

*lignes 125 à 126*

```python
res = mesurer(spark, {"broadcast": lambda: requete(True), "sort_merge": lambda: requete(False)},
              reglages={"sort_merge": sans_broadcast})
```

**À dire :** « Ici, on mesure les deux variantes. »

*lignes 127 à 128*

```python
return bilan("jointure", res, {"broadcast": "indice F.broadcast",
                               "sort_merge": "diffusion désactivée (seuils à -1)"})
```

**À dire :** « Ici, le résultat : 1,14 seconde et 18 tâches en broadcast, contre 3 secondes, 50 tâches et 2 tris en sort-merge. En broadcast, la grande table n'est ni échangée ni triée. »

*lignes 131 à 132*

```python
def exp_aqe(spark, voxels) -> list[dict]:
    """Agrégation avec 200 partitions de shuffle : AQE fusionne les petites partitions."""
```

**À dire :** « Cette expérience mesure l'exécution adaptative, avec 200 partitions de shuffle. »

*lignes 133 à 135*

```python
def requete():
    return (voxels.groupBy("patient_id", "z").agg(F.avg("intensite").alias("m"))
            .groupBy("patient_id").agg(F.round(F.avg("m"), 3).alias("moyenne_coupes")))
```

**À dire :** « Ici, la requête : deux groupBy successifs, donc deux shuffles. »

*lignes 136 à 139*

```python
base = {"spark.sql.shuffle.partitions": "200"}
res = mesurer(spark, {"aqe_active": requete, "aqe_inactive": requete},
              reglages={"aqe_active": {**base, "spark.sql.adaptive.enabled": "true"},
                        "aqe_inactive": {**base, "spark.sql.adaptive.enabled": "false"}})
```

**À dire :** « Ici, les deux variantes ont 200 partitions, l'une avec l'exécution adaptative, l'autre sans. »

*lignes 140 à 141*

```python
return bilan("aqe", res, {"aqe_active": "200 partitions de shuffle, fusion à l'exécution",
                          "aqe_inactive": "200 partitions de shuffle, toutes exécutées"})
```

**À dire :** « Ici, le résultat : 27 tâches et 1,3 seconde avec, contre 408 tâches et 6,3 secondes sans. Spark fusionne les petites partitions après le shuffle. »

*lignes 144 à 145*

```python
def exp_elagage(spark, voxels, patient_id: str) -> list[dict]:
    """Filtre sur la colonne de partitionnement : un seul dossier lu au lieu de tous."""
```

**À dire :** « Cette expérience mesure l'élagage : un filtre sur la colonne de partitionnement ne lit qu'un dossier. »

*ligne 146*

```python
n = voxels.filter(F.col("patient_id") == patient_id).count()
```

**À dire :** « Ici, on compte les blocs du patient. »

*lignes 147 à 153*

```python
# même sélection, mais le prédicat mélange colonne de partition et colonne de données
# (x < 0 n'arrive jamais) : il ne peut pas servir à l'élagage, tous les fichiers sont ouverts
res = mesurer(spark, {
    "filtre_partition": lambda: voxels.filter(F.col("patient_id") == patient_id).agg(F.count("*").alias("n")),
    "filtre_mixte": lambda: voxels.filter((F.col("patient_id") == patient_id) | (F.col("x") < 0))
                                  .agg(F.count("*").alias("n")),
})
```

**À dire :** « Ici, deux filtres qui donnent le même résultat : un sur le patient seul, et un qui ajoute « ou x négatif », qui n'arrive jamais. Le second mélange une colonne de données, donc Spark ne peut plus choisir les dossiers à l'avance. »

*ligne 154*

```python
log.info("Élagage : %d blocs pour %s", n, patient_id)
```

**À dire :** « Ici, on note le nombre de blocs. »

*lignes 155 à 156*

```python
return bilan("elagage", res, {"filtre_partition": "PartitionFilters dans le plan",
                              "filtre_mixte": "patient_id = p OR x < 0 : pas d'élagage"})
```

**À dire :** « Ici, le résultat : 3 tâches contre 17. Le gain en temps est faible, 0,12 contre 0,25 seconde, parce que la table ne fait que 24 Mo. »

*lignes 159 à 161*

```python
@pandas_udf(DoubleType())   # type objet : pas besoin de session active à l'import
def _log1p_pandas(v: pd.Series) -> pd.Series:
    return np.log1p(v.clip(lower=0))
```

**À dire :** « Ici, une Pandas UDF : Spark envoie des lots Arrow à Python, qui calcule avec numpy. On donne le type comme objet, sinon il faut une session active dès l'import. »

*lignes 164 à 166*

```python
@udf(DoubleType())
def _log1p_python(v):
    return float(np.log1p(max(v, 0.0))) if v is not None else None
```

**À dire :** « Ici, une UDF Python classique, qui traite une ligne à la fois. »

*lignes 169 à 170*

```python
def exp_udf(spark, voxels) -> list[dict]:
    """Même calcul (log1p de l'intensité) : fonction native, Pandas UDF (Arrow, par lots), UDF Python."""
```

**À dire :** « Cette expérience compare le même calcul, le logarithme de l'intensité, de trois façons. »

*lignes 171 à 174*

```python
def requete(colonne):
    # somme entière (millièmes) : exacte et indépendante de l'ordre de sommation, donc comparable
    return voxels.select(colonne.alias("v")).agg(F.sum(F.floor(F.col("v") * 1000)).alias("somme_milliemes"),
                                                F.count("v").alias("n"))
```

**À dire :** « Ici, on fait la somme en entiers, en millièmes, pour qu'elle soit exacte quel que soit l'ordre des additions. »

*lignes 175 à 179*

```python
res = mesurer(spark, {
    "native": lambda: requete(F.log1p(F.greatest(F.col("intensite"), F.lit(0.0)))),
    "pandas_udf": lambda: requete(_log1p_pandas(F.col("intensite").cast("double"))),
    "udf_python": lambda: requete(_log1p_python(F.col("intensite").cast("double"))),
})
```

**À dire :** « Ici, les trois variantes : la fonction native de Spark, la Pandas UDF et l'UDF Python. »

*lignes 180 à 182*

```python
return bilan("udf", res, {"native": "expression Catalyst, sans Python",
                          "pandas_udf": "lots Arrow, calcul vectorisé numpy",
                          "udf_python": "une ligne à la fois, sérialisation pickle"})
```

**À dire :** « Ici, le résultat : 0,34 seconde en natif, 9,6 secondes en Pandas UDF et 12,4 secondes en UDF Python. Le natif est 28 fois plus rapide que la Pandas UDF : une UDF ne se justifie que pour ce que Spark ne sait pas faire, comme lire le NIfTI. »

*lignes 185 à 186*

```python
def rappel_fenetres() -> list[dict]:
    """Opérateurs du plan des features (étape 5) et mesures de la comparaison du voisinage."""
```

**À dire :** « Cette fonction reprend les mesures des fenêtres faites par Yosra. »

*lignes 187 à 192*

```python
lignes = []
plan = PLANS_DIR / "features_complet.txt"
if plan.exists():
    ops = compter_operateurs(plan.read_text(encoding="utf-8"))
    lignes.append({"experience": "fenetres", "variante": "plan des features complètes, sans cache", **ops,
                   "plan": plan.name, "commentaire": "3 fenêtres (une par axe) dans chaque branche de la symétrie"})
```

**À dire :** « Ici, on compte les opérateurs du plan des features sans cache : 6 Window, parce que les 3 fenêtres sont dans les deux branches de la symétrie. »

*lignes 193 à 197*

```python
plan = PLANS_DIR / "features_complet_cache.txt"
if plan.exists():
    ops = compter_operateurs(plan.read_text(encoding="utf-8"))
    lignes.append({"experience": "fenetres", "variante": "plan des features complètes, voisinage en cache", **ops,
                   "plan": plan.name, "commentaire": "3 fenêtres calculées une fois, dans le sous-plan en cache"})
```

**À dire :** « Ici, on compte aussi le plan avec le voisinage en cache : plus aucune Window hors du cache, parce que les fenêtres ne sont calculées qu'une fois. »

*lignes 198 à 204*

```python
comp = config.REPORTS_DIR / "comparaison_voisinage.csv"
if comp.exists():
    for r in pd.read_csv(comp).itertuples():
        lignes.append({"experience": "fenetres", "variante": r.methode, "duree_mediane_s": r.duree_mediane_s,
                       "durees_s": r.durees_s, "exchange": r.exchange, "sort": r.sort, "window": r.window,
                       "sort_merge_join": r.sort_merge_join, "plan": r.plan,
                       "commentaire": f"comparaison du voisinage, {r.n_patients} patients"})
```

**À dire :** « Ici, on reprend la comparaison des méthodes de voisinage. »

*ligne 205*

```python
return lignes
```

**À dire :** « Ici, on renvoie ces lignes. »

*lignes 209 à 213*

```python
def ecrire_markdown(tableau: pd.DataFrame, chemin, n_blocs: int, n_patients: int) -> None:
    colonnes = ["variante", "duree_mediane_s", "taches", "exchange", "sort", "broadcast_join", "sort_merge_join",
                "meme_resultat", "commentaire"]
    morceaux = [f"# Techniques Spark avancées : mesures\n\nTable de voxels : {n_blocs} blocs, {n_patients} patients. "
                "Durées : médiane de 3 mesures exécutées à tour de rôle. Plans complets dans `reports/plans/`.\n"]
```

**À dire :** « Cette fonction écrit le rapport markdown, en commençant par la taille des données. »

*lignes 214 à 216*

```python
titres = {"jointure": "Broadcast join contre sort-merge join", "aqe": "Adaptive Query Execution",
          "elagage": "Élagage des partitions Parquet", "udf": "Pandas UDF, UDF Python et fonction native",
          "fenetres": "Fonctions de fenêtre (rappel de l'étape 5)"}
```

**À dire :** « Ici, un titre par expérience. »

*lignes 217 à 222*

```python
for exp, titre in titres.items():
    d = tableau[tableau.experience == exp]
    if d.empty:
        continue
    cols = [c for c in colonnes if c in d.columns and d[c].notna().any()]
    morceaux.append(f"\n## {titre}\n\n" + vers_markdown(d[cols]) + "\n")
```

**À dire :** « Ici, un tableau par expérience, avec seulement les colonnes remplies. »

*ligne 223*

```python
chemin.write_text("".join(morceaux), encoding="utf-8")
```

**À dire :** « Ici, on écrit le fichier. »

*lignes 226 à 230*

```python
def main() -> None:
    parser = argparse.ArgumentParser(description="Techniques Spark avancées : mesures et plans")
    parser.add_argument("--limite", type=int, default=None, help="ne garder que les N premiers patients")
    args = parser.parse_args()
    PLANS_DIR.mkdir(parents=True, exist_ok=True)
```

**À dire :** « Ici, le programme accepte une limite de patients et crée le dossier des plans. »

*lignes 232 à 234*

```python
spark = config.get_spark()
voxels = spark.read.parquet(str(config.VOXELS_DIR))
patients = spark.read.parquet(str(config.PATIENTS_DIR)).select("patient_id", "site")
```

**À dire :** « Ici, on démarre Spark et on lit les voxels et les patients. »

*ligne 235*

```python
ids = [r.patient_id for r in patients.select("patient_id").orderBy("patient_id").collect()]   # 40 lignes
```

**À dire :** « Ici, on prend la liste des 40 patients. »

*lignes 236 à 239*

```python
if args.limite:
    ids = ids[:args.limite]
    voxels = voxels.filter(F.col("patient_id").isin(ids))
    patients = patients.filter(F.col("patient_id").isin(ids))
```

**À dire :** « Ici, avec une limite, on garde seulement les premiers patients. »

*lignes 240 à 241*

```python
n_blocs = voxels.count()
log.info("Données : %d blocs, %d patients", n_blocs, len(ids))
```

**À dire :** « Ici, on compte les blocs : 7 931 189. »

*ligne 243*

```python
lignes = []
```

**À dire :** « Ici, on prépare les résultats. »

*lignes 244 à 247*

```python
for nom, exp in [("jointure", lambda: exp_jointure(spark, voxels, patients)),
                 ("aqe", lambda: exp_aqe(spark, voxels)),
                 ("elagage", lambda: exp_elagage(spark, spark.read.parquet(str(config.VOXELS_DIR)), ids[0])),
                 ("udf", lambda: exp_udf(spark, voxels))]:
```

**À dire :** « Ici, on liste les quatre expériences. Pour l'élagage, on relit la table complète, pour que la limite ne fausse pas l'expérience. »

*lignes 248 à 253*

```python
debut = time.perf_counter()
resultat = exp()
lignes += resultat
log.info("Expérience %s (%.0f s) :\n%s", nom, time.perf_counter() - debut,
         pd.DataFrame(resultat)[["variante", "duree_mediane_s", "taches", "exchange", "meme_resultat"]]
         .to_string(index=False))
```

**À dire :** « Ici, on lance chaque expérience et on affiche ses résultats. »

*lignes 254 à 255*

```python
if not all(r["meme_resultat"] for r in resultat):
    raise AssertionError(f"Les variantes de l'expérience {nom} ne donnent pas le même résultat")
```

**À dire :** « Ici, si deux variantes ne donnent pas le même résultat, on s'arrête avec une erreur. »

*ligne 256*

```python
lignes += rappel_fenetres()
```

**À dire :** « Ici, on ajoute le rappel des fenêtres. »

*lignes 258 à 261*

```python
tableau = pd.DataFrame(lignes)
tableau.to_csv(config.REPORTS_DIR / "spark_avance.csv", index=False)
ecrire_markdown(tableau, config.REPORTS_DIR / "spark_avance.md", n_blocs, len(ids))
log.info("Mesures écrites dans %s", config.REPORTS_DIR / "spark_avance.md")
```

**À dire :** « Ici, on écrit le tableau en CSV et en markdown. »

*ligne 262*

```python
config.stop_spark()
```

**À dire :** « Ici, on arrête Spark. »

*lignes 265 à 266*

```python
if __name__ == "__main__":
    config.lancer(main)
```

**À dire :** « Ici, on lance le script par config.lancer. »

**À dire (fin du fichier) :** « Ces mesures expliquent nos réglages : broadcast pour les petites tables, exécution adaptative activée, partitionnement par patient, et pas d'UDF quand une fonction native existe. »


## `src/simulateur.py`

**À dire (introduction) :** « Ce fichier sert à simuler l'arrivée d'IRM : il dépose un petit fichier JSON par IRM dans le dossier surveillé par le streaming. »

*lignes 1 à 13*

```python
"""Simulateur d'arrivée d'IRM pour l'étape 8.

Dépose dans data/incoming un petit fichier JSON par IRM « reçue » : identifiant, centre,
chemins des NIfTI (relatifs à ATLAS_DIR) et heure d'acquisition (temps d'événement).
Les patients envoyés ne font pas partie des 40 patients du manifeste : le modèle ne les a jamais vus.

- l'heure d'acquisition avance de ECART_EVENEMENTS_MIN minutes à chaque IRM ;
- la dernière IRM arrive en retard (heure d'acquisition ancienne) pour montrer le watermark ;
- au moins une IRM a une lésion d'au moins SEUIL_ALERTE_ML (pour montrer l'alerte) ;
- chaque fichier est écrit dans un dossier temporaire puis renommé : le streaming ne lit
  jamais un fichier à moitié écrit.

Usage : python -m src.simulateur [--n 6] [--intervalle 8]
```

**À dire :** « Ici, on résume : des patients jamais vus par le modèle, une heure d'acquisition qui avance de 4 minutes, une dernière IRM en retard pour montrer le watermark, au moins une grosse lésion pour montrer l'alerte, et une écriture atomique. »

*ligne 31*

```python
log = config.get_logger("simulateur")
```

**À dire :** « Ici, on récupère le logger. »

*ligne 33*

```python
T0 = datetime(2026, 1, 5, 8, 0, tzinfo=timezone.utc)   # début fictif de la journée d'acquisition
```

**À dire :** « Ici, l'heure de départ fictive : 8 heures, en UTC. »

*ligne 34*

```python
MAX_VOXELS = 16_000_000   # on écarte les très gros volumes (SOOP, ~800 Mo en mémoire) pour la démo
```

**À dire :** « Ici, on écarte les volumes de plus de 16 millions de voxels, environ 800 Mo en mémoire. »

*lignes 37 à 41*

```python
def volume_lesion_ml(masque_path: Path) -> float:
    """Volume de lésion du masque d'origine, lu par tranches."""
    img = nib.load(str(masque_path), keep_file_open=True)
    n = sum(int(np.count_nonzero(np.asarray(img.dataobj[:, :, z:z + 32]) > 0)) for z in range(0, img.shape[2], 32))
    return n * float(np.prod(img.header.get_zooms()[:3])) / 1000
```

**À dire :** « Cette fonction calcule le volume de lésion d'un masque, en le lisant par paquets de 32 coupes. »

*lignes 44 à 46*

```python
def choisir_irm(n: int = config.N_IRM_STREAMING, seed: int = config.SEED,
                seuil_ml: float = config.SEUIL_ALERTE_ML, atlas_dir: Path = config.ATLAS_DIR) -> list[dict]:
    """n patients hors manifeste, tirés au hasard (graine fixe), dont au moins un gros volume de lésion."""
```

**À dire :** « Cette fonction choisit les IRM à envoyer. »

*lignes 47 à 48*

```python
deja_vus = {p["patient_id"] for p in lire_manifeste()}
candidats = [p for p in decouvrir_patients(atlas_dir) if p.patient_id not in deja_vus]
```

**À dire :** « Ici, on ne garde que les sujets qui ne font pas partie des 40 du projet : le modèle ne les a jamais vus. »

*ligne 49*

```python
random.Random(seed).shuffle(candidats)
```

**À dire :** « Ici, on les mélange avec la graine 42. »

*ligne 50*

```python
choisis, gros = [], None
```

**À dire :** « Ici, on prépare la liste et la place de la grosse lésion. »

*lignes 51 à 54*

```python
for p in candidats:
    img = nib.load(str(atlas_dir / p.t1_rel))
    if int(np.prod(img.shape[:3])) > MAX_VOXELS:
        continue
```

**À dire :** « Ici, on écarte les volumes trop gros. »

*lignes 55 à 57*

```python
vol = volume_lesion_ml(atlas_dir / p.masque_rel)
if vol == 0:
    continue
```

**À dire :** « Ici, on calcule le volume de lésion et on écarte les sujets sans lésion. »

*lignes 58 à 59*

```python
info = {"patient_id": p.patient_id, "site": p.site, "t1_rel": p.t1_rel, "masque_rel": p.masque_rel,
        "vol_lesion_reel_ml": round(vol, 2)}
```

**À dire :** « Ici, on prépare les informations à envoyer. »

*lignes 60 à 61*

```python
if vol >= seuil_ml and gros is None:
    gros = info
```

**À dire :** « Ici, la première lésion d'au moins 50 mL devient la grosse lésion. »

*lignes 62 à 63*

```python
elif len(choisis) < n - 1:
    choisis.append(info)
```

**À dire :** « Ici, les autres remplissent la liste. »

*lignes 64 à 65*

```python
if gros is not None and len(choisis) == n - 1:
    break
```

**À dire :** « Ici, on s'arrête dès qu'on a tout ce qu'il faut. »

*lignes 66 à 67*

```python
if gros is None:
    raise RuntimeError(f"aucun patient hors manifeste avec une lésion >= {seuil_ml} mL")
```

**À dire :** « Ici, s'il n'y a aucune grosse lésion, on s'arrête avec une erreur. »

*lignes 68 à 69*

```python
choisis.insert(1, gros)   # la grosse lésion arrive en 2e position
return choisis[:n]
```

**À dire :** « Ici, on met la grosse lésion en deuxième position et on renvoie la liste. »

*lignes 72 à 73*

```python
def horodatages(n: int, ecart_min: float = config.ECART_EVENEMENTS_MIN) -> list[datetime]:
    """Heures d'acquisition croissantes ; la dernière IRM est en retard (acquise juste après la première)."""
```

**À dire :** « Cette fonction donne les heures d'acquisition. »

*ligne 74*

```python
heures = [T0 + timedelta(minutes=i * ecart_min) for i in range(n)]
```

**À dire :** « Ici, 8 h 00, 8 h 04, 8 h 08, et ainsi de suite. »

*lignes 75 à 76*

```python
if n >= 3:
    heures[-1] = T0 + timedelta(minutes=1)
```

**À dire :** « Ici, la dernière IRM est datée de 8 h 01 : elle arrive en dernier, mais en retard. »

*ligne 77*

```python
return heures
```

**À dire :** « Ici, on renvoie les heures. »

*lignes 80 à 81*

```python
def deposer(irm: dict, dossier: Path, tmp: Path) -> Path:
    """Écriture atomique : fichier temporaire puis renommage dans le dossier surveillé."""
```

**À dire :** « Cette fonction dépose un fichier de façon atomique. »

*lignes 82 à 83*

```python
tmp.mkdir(parents=True, exist_ok=True)
dossier.mkdir(parents=True, exist_ok=True)
```

**À dire :** « Ici, on crée le dossier provisoire et le dossier surveillé. »

*ligne 84*

```python
nom = f"irm_{irm['horodatage'].replace(':', '').replace('-', '')}_{irm['patient_id']}.json"
```

**À dire :** « Ici, le nom du fichier contient l'heure et le patient. »

*lignes 85 à 86*

```python
provisoire = tmp / nom
provisoire.write_text(json.dumps(irm, ensure_ascii=False), encoding="utf-8")
```

**À dire :** « Ici, on écrit d'abord le fichier dans le dossier provisoire. »

*ligne 87*

```python
os.replace(provisoire, dossier / nom)
```

**À dire :** « Ici, on le déplace d'un coup dans le dossier surveillé. Le streaming ne lit donc jamais un fichier à moitié écrit. »

*ligne 88*

```python
return dossier / nom
```

**À dire :** « Ici, on renvoie le chemin. »

*lignes 91 à 93*

```python
def simuler(irms: list[dict], intervalle_s: float = config.INTERVALLE_ARRIVEE_S,
            dossier: Path = config.INCOMING_DIR, arret=None) -> list[Path]:
    """Dépose les IRM une par une, à intervalle_s secondes d'écart (temps réel)."""
```

**À dire :** « Cette fonction dépose les IRM une par une, à intervalle régulier. »

*ligne 94*

```python
fichiers = []
```

**À dire :** « Ici, on prépare la liste des fichiers. »

*ligne 95*

```python
for i, (irm, h) in enumerate(zip(irms, horodatages(len(irms)))):
```

**À dire :** « Ici, on associe chaque IRM à son heure d'acquisition. »

*lignes 96 à 97*

```python
if arret is not None and arret.is_set():
    break
```

**À dire :** « Ici, on s'arrête si on nous le demande. »

*lignes 98 à 99*

```python
message = {k: irm[k] for k in ("patient_id", "site", "t1_rel", "masque_rel")}
message["horodatage"] = h.isoformat()
```

**À dire :** « Ici, le message contient le patient, le centre, les chemins et l'heure. »

*ligne 100*

```python
fichiers.append(deposer(message, dossier, config.STREAMING_DIR / "_tmp_simulateur"))
```

**À dire :** « Ici, on dépose le fichier. »

*lignes 101 à 102*

```python
log.info("IRM %d/%d déposée : %s (acquise à %s)%s", i + 1, len(irms), irm["patient_id"],
         h.strftime("%H:%M"), " — en retard" if i == len(irms) - 1 and len(irms) >= 3 else "")
```

**À dire :** « Ici, on note le dépôt, en signalant l'IRM en retard. »

*lignes 103 à 104*

```python
if i < len(irms) - 1:
    time.sleep(intervalle_s)
```

**À dire :** « Ici, on attend 8 secondes entre deux dépôts. »

*ligne 105*

```python
return fichiers
```

**À dire :** « Ici, on renvoie les fichiers déposés. »

*lignes 108 à 114*

```python
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=config.N_IRM_STREAMING)
    parser.add_argument("--intervalle", type=float, default=config.INTERVALLE_ARRIVEE_S)
    args = parser.parse_args()
    irms = choisir_irm(args.n)
    simuler(irms, args.intervalle)
```

**À dire :** « Ici, on peut lancer le simulateur seul, avec le nombre d'IRM et l'intervalle. »

*lignes 117 à 118*

```python
if __name__ == "__main__":
    main()
```

**À dire :** « Ici, le point d'entrée du script. »

**À dire (fin du fichier) :** « Les 6 IRM choisies vont de 0,3 à 154 mL de lésion, et la dernière arrive en retard. »


## `src/streaming.py`

**À dire (introduction) :** « Ce fichier sert à segmenter en continu les IRM qui arrivent, avec deux requêtes Structured Streaming : une qui segmente chaque IRM, une qui agrège les résultats par fenêtre de temps. »

*lignes 1 à 20*

```python
"""Étape 8 : Structured Streaming.

Deux requêtes dans la même session :

1. « segmentation » : source fichiers JSON (data/incoming, une IRM par fichier) ; pour chaque
   micro-lot (foreachBatch) : lecture des NIfTI et agrégation en blocs (même code que l'ingestion),
   features (même code que l'étape 5, voisinage en cache), segmentation avec le modèle sauvegardé
   et son seuil, volume prédit, Dice contre le masque, alerte si grosse lésion. Résultat écrit
   dans data/streaming/segmentations, un fichier Parquet par lot (lot_<batchId>.parquet).
2. « agregats » : source Parquet sur ces résultats, jointure stream-statique avec la table
   des infos patients (tous les sujets ATLAS), watermark sur l'heure d'acquisition et agrégation
   par fenêtre de temps. Les lignes trop en retard sont écartées par le watermark.

Chaque requête a son checkpoint. Les écritures sont idempotentes : un lot rejoué après une
reprise sur checkpoint (même batchId) remplace son propre fichier au lieu d'ajouter des lignes
en double. Le simulateur tourne dans un thread. Le script s'arrête quand toutes les IRM
envoyées ont été traitées (ou après --delai-max secondes).

Usage : python -m src.streaming [--n 6] [--intervalle 8] [--delai-max 1800]
"""
```

**À dire :** « Ici, on résume les deux requêtes : la segmentation, qui réutilise exactement le code de l'ingestion et des features, et l'agrégation, avec une jointure stream-statique, un watermark et des fenêtres de temps. Chaque requête a son checkpoint, et nos écritures sont idempotentes : un lot rejoué n'écrit rien en double. »

*ligne 44*

```python
log = config.get_logger("streaming")
```

**À dire :** « Ici, on récupère le logger. »

*ligne 46*

```python
SCHEMA_IRM = "patient_id string, site string, t1_rel string, masque_rel string, horodatage timestamp"
```

**À dire :** « Ici, le schéma d'un message d'IRM. En streaming, une source fichiers a besoin d'un schéma donné à l'avance. »

*lignes 47 à 49*

```python
SCHEMA_RESULTAT = ("patient_id string, horodatage timestamp, lot long, n_blocs long, n_blocs_lesion_reel long, "
                   "n_blocs_lesion_predit long, vrais_positifs long, vol_lesion_reel_ml double, "
                   "vol_lesion_predit_ml double, dice double, alerte boolean, duree_s double")
```

**À dire :** « Ici, le schéma d'un résultat : une ligne par IRM segmentée. »

*ligne 50*

```python
VOXELS_STREAMING_DIR = config.STREAMING_DIR / "voxels"
```

**À dire :** « Ici, le dossier où on écrit les blocs des IRM reçues. »

*ligne 51*

```python
PROVISOIRE_STREAMING_DIR = config.STREAMING_DIR / "_provisoire"   # hors des dossiers lus par les requêtes
```

**À dire :** « Ici, un dossier provisoire, placé en dehors des dossiers que les requêtes lisent. »

*lignes 54 à 56*

```python
def fichier_lot(dossier: Path, lot_id: int) -> Path:
    """Nom fixe du fichier d'un micro-lot : le même batchId donne toujours le même fichier."""
    return dossier / f"lot_{lot_id:06d}.parquet"
```

**À dire :** « Cette fonction donne le nom du fichier d'un lot. Le nom dépend seulement du numéro de lot, le batchId : un lot rejoué retombe donc sur le même fichier. »

*lignes 59 à 66*

```python
def ecrire_lot(df: DataFrame, dossier: Path, lot_id: int) -> Path | None:
    """Écrit un micro-lot dans un seul fichier lot_<batchId>.parquet, remplacé s'il existe.

    Spark écrit d'abord dans un dossier provisoire, hors du dossier lu par la requête suivante,
    puis le fichier est mis en place d'un coup (os.replace). Un lot rejoué remplace donc son
    fichier : rien en double, et la source fichiers, qui retient les chemins déjà lus, ne le
    relit pas. Renvoie None si Spark n'a écrit aucun fichier (lot vide).
    """
```

**À dire :** « Cette fonction rend l'écriture idempotente. Si Spark redémarre sur son checkpoint, il peut rejouer un lot déjà écrit, avec le même batchId : on remplace alors son fichier au lieu d'ajouter des lignes en double. »

*lignes 67 à 68*

```python
provisoire = PROVISOIRE_STREAMING_DIR / f"{dossier.name}_lot_{lot_id:06d}"
df.coalesce(1).write.mode("overwrite").parquet(str(provisoire))
```

**À dire :** « Ici, Spark écrit le lot dans un dossier provisoire, en un seul fichier grâce à coalesce de 1. »

*lignes 69 à 74*

```python
morceaux = sorted(provisoire.glob("part-*.parquet"))
cible = None
if morceaux:
    dossier.mkdir(parents=True, exist_ok=True)
    cible = fichier_lot(dossier, lot_id)
    os.replace(morceaux[0], cible)
```

**À dire :** « Ici, on met ce fichier en place d'un coup, sous son nom fixe, avec os.replace, qui remplace l'ancien s'il existe. On ne réécrit pas tout un dossier, parce que Spark donne de nouveaux noms aux fichiers à chaque écriture, et la deuxième requête, qui retient les chemins déjà lus, relirait alors le lot en double. »

*lignes 75 à 76*

```python
shutil.rmtree(provisoire, ignore_errors=True)
return cible
```

**À dire :** « Ici, on supprime le dossier provisoire et on renvoie le chemin du fichier. »

*lignes 79 à 80*

```python
def infos_entete(irm: dict, atlas_dir: Path = config.ATLAS_DIR) -> dict:
    """Orientation et taille des blocs à partir de l'en-tête NIfTI seul (pas de lecture du volume)."""
```

**À dire :** « Cette fonction lit l'orientation et la taille des blocs dans l'en-tête de l'IRM, sans lire le volume. »

*lignes 81 à 83*

```python
img = nib.load(str(atlas_dir / irm["t1_rel"]))
zooms = img.header.get_zooms()[:3]
bloc = taille_bloc(zooms)
```

**À dire :** « Ici, on lit l'en-tête et on calcule la taille des blocs. »

*lignes 84 à 85*

```python
return {"patient_id": irm["patient_id"], "vol_bloc_mm3": float(np.prod(zooms)) * int(np.prod(bloc)),
        **orientation("".join(nib.aff2axcodes(img.affine)))}
```

**À dire :** « Ici, on renvoie le volume d'un bloc et l'orientation. »

*lignes 88 à 89*

```python
def bilan_segmentation(predictions: DataFrame) -> DataFrame:
    """Une ligne par patient : blocs réels et prédits, vrais positifs, Dice (1 si les deux sont vides)."""
```

**À dire :** « Cette fonction fait le bilan par IRM : blocs réels, blocs prédits, vrais positifs et Dice. »

*ligne 90*

```python
pred = F.col("prediction_seuil")
```

**À dire :** « Ici, la colonne de prédiction. »

*lignes 91 à 95*

```python
agg = (predictions.groupBy("patient_id", "vol_bloc_mm3")
       .agg(F.count("*").alias("n_blocs"),
            F.sum("label").alias("n_blocs_lesion_reel"),
            F.sum(pred).alias("n_blocs_lesion_predit"),
            F.sum(F.col("label") * pred).alias("vrais_positifs")))
```

**À dire :** « Ici, un groupBy par patient compte les blocs, les vrais, les prédits et les vrais positifs. »

*ligne 96*

```python
denom = F.col("n_blocs_lesion_reel") + F.col("n_blocs_lesion_predit")
```

**À dire :** « Ici, le dénominateur du Dice. »

*lignes 97 à 99*

```python
return (agg.withColumn("dice", F.when(denom > 0, 2 * F.col("vrais_positifs") / denom).otherwise(F.lit(1.0)))
           .withColumn("vol_lesion_reel_ml", F.col("n_blocs_lesion_reel") * F.col("vol_bloc_mm3") / 1000)
           .withColumn("vol_lesion_predit_ml", F.col("n_blocs_lesion_predit") * F.col("vol_bloc_mm3") / 1000))
```

**À dire :** « Ici, le Dice, qui vaut 1 si rien n'est à trouver et rien n'est prédit, puis les volumes réel et prédit en millilitres. »

*lignes 102 à 103*

```python
class Segmenteur:
    """Traitement d'un micro-lot de la requête « segmentation » (appelé par foreachBatch)."""
```

**À dire :** « Cette classe traite un micro-lot de la requête de segmentation. Spark l'appelle pour chaque lot, grâce à foreachBatch. »

*lignes 105 à 113*

```python
def __init__(self, spark, modele: PipelineModel, seuil: float, atlas_dir: Path = config.ATLAS_DIR,
             sortie: Path = config.RESULTATS_STREAMING_DIR, voxels_dir: Path = VOXELS_STREAMING_DIR):
    self.spark = spark
    self.modele = modele
    self.seuil = seuil
    self.atlas_dir = atlas_dir
    self.sortie = sortie
    self.voxels_dir = voxels_dir
    self.n_traitees = 0
```

**À dire :** « Ici, on garde la session, le modèle, le seuil, le dossier ATLAS, les dossiers de sortie, et un compteur d'IRM traitées. »

*lignes 115 à 116*

```python
def __call__(self, lot: DataFrame, lot_id: int) -> None:
    debut = time.perf_counter()
```

**À dire :** « Ici, Spark nous donne le micro-lot comme un DataFrame normal, avec son numéro, le batchId. »

*lignes 117 à 122*

```python
if fichier_lot(self.sortie, lot_id).exists():
    # lot rejoué après une reprise sur checkpoint : son résultat est déjà écrit en entier
    n = lot.count()
    log.info("Lot %d déjà écrit (%d IRM) : rejoué sans rien refaire", lot_id, n)
    self.n_traitees += n
    return
```

**À dire :** « Ici, si le fichier de résultat de ce lot existe déjà, c'est un lot rejoué après une reprise : son résultat est déjà écrit en entier, donc on ne refait rien. »

*lignes 123 à 126*

```python
# quelques lignes de métadonnées, pas des voxels. L'heure passe en secondes epoch : collect()
# rendrait une heure locale naïve, relue ensuite comme UTC (fuseau de la session) -> décalage
irms = [r.asDict() for r in lot.withColumn("t_epoch", F.col("horodatage").cast("double"))
                               .drop("horodatage").collect()]
```

**À dire :** « Ici, on ramène seulement les métadonnées, jamais les voxels. On convertit l'heure en secondes avant le collect : sinon elle revenait en heure locale et on avait un décalage d'une heure. »

*lignes 127 à 128*

```python
if not irms:
    return
```

**À dire :** « Ici, un lot vide ne fait rien. »

*lignes 129 à 130*

```python
ids = [i["patient_id"] for i in irms]
log.info("Lot %d : %d IRM reçue(s) : %s", lot_id, len(irms), ", ".join(ids))
```

**À dire :** « Ici, on note les IRM reçues. »

*lignes 132 à 137*

```python
# 1. blocs de voxels, écrits sur disque pour ne lire chaque NIfTI qu'une fois ;
#    un dossier par lot, écrasé : un lot rejoué n'ajoute pas de blocs en double
manifeste = manifeste_spark(self.spark, irms, self.atlas_dir)
voxels_lot = self.voxels_dir / f"lot_{lot_id:06d}"
(manifeste.mapInPandas(_udf_voxels, SCHEMA_VOXELS)
    .write.mode("overwrite").partitionBy("patient_id").parquet(str(voxels_lot)))
```

**À dire :** « Ici, on lit les IRM avec le même code que l'ingestion, et on écrit les blocs en Parquet, dans un dossier propre à ce lot, écrasé s'il existe : un lot rejoué n'ajoute pas de blocs en double. »

*ligne 138*

```python
voxels = self.spark.read.parquet(str(voxels_lot))
```

**À dire :** « Ici, on relit les blocs. Écrire puis relire évite de relire le NIfTI à chaque action, parce que Spark recalcule toute la chaîne à chaque action. »

*lignes 140 à 141*

```python
# 2. features (même code qu'en batch, voisinage en cache) puis segmentation
entetes = self.spark.createDataFrame(pd.DataFrame([infos_entete(i, self.atlas_dir) for i in irms]))
```

**À dire :** « Ici, on prépare l'orientation des IRM reçues. »

*ligne 142*

```python
with features_en_cache(voxels, entetes) as features:
```

**À dire :** « Ici, on calcule les features avec exactement le même code qu'à l'entraînement, avec le voisinage en cache pendant le bloc with, comme dans l'étape de Yosra. »

*lignes 143 à 145*

```python
predictions = (avec_probabilite(self.modele.transform(features))
               .withColumn("prediction_seuil", (F.col("p_lesion") >= self.seuil).cast("int"))
               .join(F.broadcast(entetes.select("patient_id", "vol_bloc_mm3")), "patient_id"))
```

**À dire :** « Ici, on applique le modèle rechargé, puis le seuil 0,701, et on joint le volume d'un bloc en broadcast. »

*ligne 146*

```python
bilan = bilan_segmentation(predictions).toPandas()   # une ligne par IRM
```

**À dire :** « Ici, on fait le bilan : une ligne par IRM revient en pandas. Après cette action, on sort du bloc with et le cache est libéré. »

*lignes 148 à 149*

```python
# 3. résultats et alertes
heures = {i["patient_id"]: pd.Timestamp(i["t_epoch"], unit="s") for i in irms}   # UTC naïf
```

**À dire :** « Ici, on remet l'heure d'acquisition de chaque IRM. »

*lignes 150 à 152*

```python
bilan["horodatage"] = bilan["patient_id"].map(heures)
bilan["lot"] = lot_id
bilan["duree_s"] = round(time.perf_counter() - debut, 1)
```

**À dire :** « Ici, on ajoute le numéro du lot et la durée du traitement. »

*lignes 153 à 155*

```python
sites = {i["patient_id"]: i["site"] for i in irms}
bilan["alerte"] = [monitoring.alerter(r.patient_id, r.vol_lesion_predit_ml, r.horodatage, sites[r.patient_id])
                   for r in bilan.itertuples()]
```

**À dire :** « Ici, on déclenche une alerte si le volume prédit dépasse 50 mL. »

*lignes 156 à 157*

```python
colonnes = [c.split()[0] for c in SCHEMA_RESULTAT.split(", ")]
ecrire_lot(self.spark.createDataFrame(bilan[colonnes], SCHEMA_RESULTAT), self.sortie, lot_id)
```

**À dire :** « Ici, on écrit le résultat avec ecrire_lot : un fichier par lot, nommé par son batchId. Ce dossier est la source de la deuxième requête. »

*ligne 158*

```python
self.n_traitees += len(irms)
```

**À dire :** « Ici, on compte les IRM traitées. »

*lignes 159 à 161*

```python
for r in bilan.itertuples():
    log.info("  %s : %.1f mL prédits / %.1f mL réels, Dice %.3f", r.patient_id,
             r.vol_lesion_predit_ml, r.vol_lesion_reel_ml, r.dice)
```

**À dire :** « Ici, on note le volume prédit, le volume réel et le Dice de chaque IRM. »

*ligne 162*

```python
log.info("Lot %d traité en %.1f s", lot_id, time.perf_counter() - debut)
```

**À dire :** « Ici, on note la durée du lot : environ 23 secondes par IRM (médiane 22,9 s). »

*lignes 165 à 166*

```python
def ecrire_infos_patients(spark, sortie: Path = config.INFOS_PATIENTS_DIR) -> DataFrame:
    """Table statique : tous les sujets ATLAS (centre, délai depuis l'AVC). Sert à la jointure stream-statique."""
```

**À dire :** « Cette fonction écrit une table statique de tous les sujets ATLAS, pour la jointure stream-statique. »

*lignes 167 à 172*

```python
if not sortie.exists():
    sujets = pd.DataFrame([{"patient_id": p.patient_id, "site": p.site, "jours_post_avc": p.jours_post_avc}
                           for p in decouvrir_patients(config.ATLAS_DIR)])
    sujets["jours_post_avc"] = pd.to_numeric(sujets["jours_post_avc"], errors="coerce")
    spark.createDataFrame(sujets).coalesce(1).write.mode("overwrite").parquet(str(sortie))
    log.info("Table des infos patients écrite : %d sujets", len(sujets))
```

**À dire :** « Ici, si elle n'existe pas encore, on liste les 1 453 sujets avec leur centre et leur délai depuis l'AVC, et on l'écrit. »

*ligne 173*

```python
return spark.read.parquet(str(sortie))
```

**À dire :** « Ici, on la relit. »

*lignes 176 à 177*

```python
def ecrire_agregats(lot: DataFrame, lot_id: int, sortie: Path = config.AGREGATS_STREAMING_DIR) -> None:
    """foreachBatch de la requête « agregats » : un fichier par lot, remplacé si le lot est rejoué."""
```

**À dire :** « Cette fonction est le foreachBatch de la deuxième requête. »

*lignes 178 à 179*

```python
ecrire_lot(lot.select(F.col("fenetre.start").alias("debut"), F.col("fenetre.end").alias("fin"), "*")
              .drop("fenetre").withColumn("lot", F.lit(lot_id)), sortie, lot_id)
```

**À dire :** « Ici, on écrit les fenêtres avec leur début, leur fin et le numéro du lot, avec la même écriture idempotente : un fichier par lot, remplacé si le lot est rejoué. »

*lignes 182 à 183*

```python
def requete_agregats(spark, infos: DataFrame):
    """Stream-statique + watermark + fenêtre de temps, en mode update."""
```

**À dire :** « Cette fonction crée la deuxième requête : jointure stream-statique, watermark et fenêtre de temps. »

*lignes 184 à 185*

```python
resultats = (spark.readStream.schema(SCHEMA_RESULTAT)
             .parquet(str(config.RESULTATS_STREAMING_DIR)))
```

**À dire :** « Ici, la source est le dossier des résultats de la première requête. »

*ligne 186*

```python
enrichi = resultats.join(F.broadcast(infos), "patient_id", "left")
```

**À dire :** « Ici, on joint chaque lot à la table fixe des sujets, en broadcast. »

*lignes 187 à 195*

```python
agregats = (enrichi.withWatermark("horodatage", config.WATERMARK_STREAMING)
            .groupBy(F.window("horodatage", config.FENETRE_STREAMING).alias("fenetre"))
            .agg(F.count("*").alias("n_irm"),
                 F.approx_count_distinct("site").alias("n_centres"),
                 F.round(F.avg("vol_lesion_predit_ml"), 2).alias("vol_predit_moyen_ml"),
                 F.round(F.max("vol_lesion_predit_ml"), 2).alias("vol_predit_max_ml"),
                 F.sum(F.col("alerte").cast("int")).alias("n_alertes"),
                 F.round(F.avg("dice"), 3).alias("dice_moyen"),
                 F.round(F.avg("jours_post_avc"), 0).alias("jours_post_avc_moyen")))
```

**À dire :** « Ici, le watermark tolère 5 minutes de retard sur l'heure d'acquisition, et on regroupe par fenêtres de 10 minutes. On compte les IRM, les centres, les alertes, et on calcule les volumes et le Dice moyens. On utilise approx_count_distinct parce que Spark n'accepte pas de comptage distinct exact en streaming. »

*lignes 197 à 201*

```python
return (agregats.writeStream.queryName("agregats").outputMode("update")
        .foreachBatch(ecrire_agregats)
        .option("checkpointLocation", str(config.CHECKPOINT_DIR / "agregats"))
        .trigger(processingTime=config.DECLENCHEMENT_STREAMING)
        .start())
```

**À dire :** « Ici, on démarre la requête en mode update : à chaque lot, on écrit les fenêtres qui ont changé. On passe par foreachBatch parce que la sortie fichier de Spark n'accepte pas ce mode. Checkpoint dédié, et un lot toutes les 5 secondes. »

*lignes 204 à 205*

```python
def reinitialiser() -> None:
    """Repart d'un état vide : dossier surveillé, sorties et checkpoints (rien des données d'origine)."""
```

**À dire :** « Cette fonction repart d'un état vide avant une démonstration. »

*lignes 206 à 208*

```python
for d in (config.INCOMING_DIR, config.STREAMING_DIR):
    if d.exists():
        shutil.rmtree(d)
```

**À dire :** « Ici, on supprime le dossier surveillé, les sorties et les checkpoints. En production, on garderait les checkpoints pour reprendre après une panne, et nos écritures idempotentes le permettent sans doublon. »

*lignes 209 à 210*

```python
for f in (config.PROGRESSION_PATH, config.ALERTES_PATH):
    f.unlink(missing_ok=True)
```

**À dire :** « Ici, on supprime les journaux de progression et d'alertes. »

*lignes 211 à 212*

```python
config.INCOMING_DIR.mkdir(parents=True)
config.RESULTATS_STREAMING_DIR.mkdir(parents=True)
```

**À dire :** « Ici, on recrée les dossiers vides. »

*lignes 215 à 216*

```python
def etat_final(spark) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Résultats par IRM et dernier état de chaque fenêtre (le mode update réécrit une fenêtre à chaque lot)."""
```

**À dire :** « Cette fonction relit les résultats à la fin. »

*ligne 217*

```python
res = spark.read.parquet(str(config.RESULTATS_STREAMING_DIR)).orderBy("lot", "patient_id").toPandas()
```

**À dire :** « Ici, une ligne par IRM. »

*lignes 218 à 220*

```python
if config.AGREGATS_STREAMING_DIR.exists():
    agg = spark.read.parquet(str(config.AGREGATS_STREAMING_DIR)).toPandas()
    agg = agg.sort_values("lot").groupby("debut").tail(1).sort_values("debut").reset_index(drop=True)
```

**À dire :** « Ici, en mode update, une fenêtre est réécrite à chaque lot : on garde sa dernière version. »

*lignes 221 à 223*

```python
else:
    agg = pd.DataFrame()
return res, agg
```

**À dire :** « Ici, s'il n'y a pas d'agrégat, on renvoie un tableau vide. »

*lignes 226 à 231*

```python
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=config.N_IRM_STREAMING)
    parser.add_argument("--intervalle", type=float, default=config.INTERVALLE_ARRIVEE_S)
    parser.add_argument("--delai-max", type=float, default=1800)
    args = parser.parse_args()
```

**À dire :** « Ici, on déclare les options : nombre d'IRM, intervalle et délai maximal. »

*lignes 233 à 234*

```python
meta = json.loads((config.MODELS_DIR / "meilleur_modele.json").read_text(encoding="utf-8"))
seuil = float(meta["seuil"])
```

**À dire :** « Ici, on lit le seuil sauvegardé avec le modèle : 0,701. »

*lignes 235 à 236*

```python
irms = simulateur.choisir_irm(args.n)   # avant Spark : lecture des masques par nibabel
log.info("IRM simulées : %s", ", ".join(f"{i['patient_id']} ({i['vol_lesion_reel_ml']} mL)" for i in irms))
```

**À dire :** « Ici, on choisit les IRM avant de démarrer Spark. »

*ligne 238*

```python
reinitialiser()
```

**À dire :** « Ici, on repart d'un état vide. »

*lignes 239 à 240*

```python
spark = config.get_spark()
spark.streams.addListener(monitoring.JournalProgression())
```

**À dire :** « Ici, on démarre Spark et on branche notre listener, qui enregistre chaque lot. »

*lignes 241 à 242*

```python
modele = PipelineModel.load(str(MODELE_DIR))
log.info("Modèle %s chargé, seuil %.3f (%s)", meta.get("modele"), seuil, meta.get("origine_seuil"))
```

**À dire :** « Ici, on recharge le modèle, avec son Transformer personnalisé. »

*ligne 243*

```python
infos = ecrire_infos_patients(spark)
```

**À dire :** « Ici, on prépare la table statique des sujets. »

*ligne 245*

```python
segmenteur = Segmenteur(spark, modele, seuil)
```

**À dire :** « Ici, on crée le segmenteur. »

*lignes 246 à 250*

```python
q1 = (spark.readStream.schema(SCHEMA_IRM).option("maxFilesPerTrigger", 1).json(str(config.INCOMING_DIR))
      .writeStream.queryName("segmentation").foreachBatch(segmenteur)
      .option("checkpointLocation", str(config.CHECKPOINT_DIR / "segmentation"))
      .trigger(processingTime=config.DECLENCHEMENT_STREAMING)
      .start())
```

**À dire :** « Ici, la première requête : source fichiers JSON, une IRM par lot avec maxFilesPerTrigger à 1, traitement par foreachBatch, checkpoint, et un lot au plus toutes les 5 secondes. »

*ligne 251*

```python
q2 = requete_agregats(spark, infos)
```

**À dire :** « Ici, on démarre la deuxième requête. »

*lignes 253 à 256*

```python
arret = threading.Event()
fil = threading.Thread(target=simulateur.simuler, args=(irms, args.intervalle), kwargs={"arret": arret},
                       daemon=True)
fil.start()
```

**À dire :** « Ici, on lance le simulateur dans un fil séparé. »

*ligne 257*

```python
debut = time.time()
```

**À dire :** « Ici, on note l'heure de départ. »

*lignes 258 à 265*

```python
try:
    while segmenteur.n_traitees < len(irms):
        if time.time() - debut > args.delai_max:
            raise TimeoutError(f"{segmenteur.n_traitees}/{len(irms)} IRM traitées après {args.delai_max:.0f} s")
        for q in (q1, q2):
            if q.exception() is not None:
                raise RuntimeError(f"requête {q.name} en échec : {q.exception()}")
        time.sleep(2)
```

**À dire :** « Ici, on attend que toutes les IRM soient traitées. On s'arrête si une requête est en échec, ou après le délai maximal. »

*ligne 266*

```python
q2.processAllAvailable()   # dernières lignes de résultats agrégées
```

**À dire :** « Ici, on laisse la deuxième requête agréger les derniers résultats. »

*lignes 267 à 270*

```python
finally:
    arret.set()
    for q in (q1, q2):
        q.stop()
```

**À dire :** « Ici, dans tous les cas, on arrête le simulateur et les deux requêtes. »

*ligne 271*

```python
time.sleep(3)   # les événements du listener arrivent de façon asynchrone
```

**À dire :** « Ici, on attend un peu : les événements du listener arrivent en décalé. »

*ligne 272*

```python
log.info("%d IRM traitées en %.0f s", segmenteur.n_traitees, time.time() - debut)
```

**À dire :** « Ici, on note le total : 6 IRM en 144 secondes. »

*lignes 274 à 276*

```python
res, agg = etat_final(spark)
res.to_csv(config.REPORTS_DIR / "streaming_segmentations.csv", index=False)
agg.to_csv(config.REPORTS_DIR / "streaming_fenetres.csv", index=False)
```

**À dire :** « Ici, on écrit les résultats par IRM et par fenêtre en CSV. »

*ligne 277*

```python
log.info("Fenêtres agrégées :\n%s", agg.to_string(index=False))
```

**À dire :** « Ici, on affiche les fenêtres : 3 IRM de 8 h 00 à 8 h 10, 2 IRM de 8 h 10 à 8 h 20. L'IRM de 8 h 01, arrivée quand le watermark valait 8 h 11, a été écartée de l'agrégation, mais elle a quand même été segmentée. »

*ligne 278*

```python
monitoring.rapport_monitoring()
```

**À dire :** « Ici, on écrit le rapport de monitoring. »

*lignes 281 à 282*

```python
if __name__ == "__main__":
    config.lancer(main)
```

**À dire :** « Ici, on lance le script par config.lancer. »

**À dire (fin du fichier) :** « Résultat : un Dice moyen de 0,46 sur 6 IRM jamais vues, parce que 4 sur 6 ont une grosse lésion, et 4 alertes dont une fausse, 51,6 mL prédits pour 43,8 réels. »


## `src/monitoring.py`

**À dire (introduction) :** « Ce fichier sert à surveiller le streaming : enregistrer la progression de chaque lot, déclencher les alertes et produire un rapport. »

*lignes 1 à 10*

```python
"""Étape 9 : monitoring du streaming.

- JournalProgression : StreamingQueryListener qui écrit chaque lastProgress (JSON) dans
  logs/streaming_progression.jsonl et résume chaque lot dans le journal ;
- alerter : alerte quand une lésion prédite dépasse SEUIL_ALERTE_ML (journal + logs/alertes.jsonl) ;
- rapport_monitoring : tableau et figure des lots à partir du fichier de progression.

La surveillance des ressources de la machine (disque, RAM) est dans config.Surveillance.

Usage (rapport seul, après un passage du streaming) : python -m src.monitoring
```

**À dire :** « Ici, on liste les trois rôles du fichier, et on rappelle que la surveillance de la RAM et du disque est dans la configuration. »

*lignes 18 à 19*

```python
import matplotlib
matplotlib.use("Agg")
```

**À dire :** « Ici, on écrit les figures sans fenêtre. »

*ligne 28*

```python
log = config.get_logger("monitoring")
```

**À dire :** « Ici, on récupère le logger. »

*lignes 31 à 32*

```python
class JournalProgression(StreamingQueryListener):
    """Écrit la progression de chaque lot de chaque requête de streaming."""
```

**À dire :** « Cette classe est un StreamingQueryListener : Spark l'appelle à chaque événement des requêtes. »

*lignes 34 à 37*

```python
def __init__(self, chemin: Path = config.PROGRESSION_PATH):
    super().__init__()
    self.chemin = chemin
    self.chemin.parent.mkdir(parents=True, exist_ok=True)
```

**À dire :** « Ici, on garde le chemin du journal de progression. »

*lignes 39 à 40*

```python
def onQueryStarted(self, event) -> None:
    log.info("Requête de streaming « %s » démarrée (id %s)", event.name, event.id)
```

**À dire :** « Ici, on note le démarrage d'une requête. »

*lignes 42 à 45*

```python
def onQueryProgress(self, event) -> None:
    p = event.progress
    with self.chemin.open("a", encoding="utf-8") as f:
        f.write(json.dumps(json.loads(p.json), ensure_ascii=False) + "\n")
```

**À dire :** « Ici, à chaque lot, on écrit toute la progression en JSON : lignes lues, durées, watermark, état, lignes écartées. »

*lignes 46 à 49*

```python
duree = p.durationMs.get("triggerExecution", 0) if p.durationMs else 0
if p.numInputRows:
    log.info("[%s] lot %d : %d ligne(s) en entrée, %.2f lignes/s traitées, %d ms",
             p.name, p.batchId, p.numInputRows, p.processedRowsPerSecond or 0.0, duree)
```

**À dire :** « Ici, pour les lots non vides, on note le débit et la durée. »

*lignes 51 à 52*

```python
def onQueryIdle(self, event) -> None:
    pass
```

**À dire :** « Ici, on ne fait rien quand une requête attend. »

*lignes 54 à 58*

```python
def onQueryTerminated(self, event) -> None:
    if event.exception:
        log.error("Requête %s arrêtée sur une erreur : %s", event.id, event.exception)
    else:
        log.info("Requête %s arrêtée", event.id)
```

**À dire :** « Ici, on note l'arrêt d'une requête, avec l'erreur s'il y en a une. »

*lignes 61 à 62*

```python
def deja_alerte(patient_id: str, horodatage, chemin: Path = config.ALERTES_PATH) -> bool:
    """Vrai si une alerte existe déjà pour cette IRM (même patient, même heure d'acquisition)."""
```

**À dire :** « Cette fonction dit si une alerte existe déjà pour cette IRM : même patient, même heure d'acquisition. »

*lignes 63 à 70*

```python
if not chemin.exists():
    return False
for texte in chemin.read_text(encoding="utf-8").splitlines():
    if texte.strip():
        a = json.loads(texte)
        if a["patient_id"] == patient_id and a["horodatage_irm"] == str(horodatage):
            return True
return False
```

**À dire :** « Ici, on relit le fichier d'alertes et on cherche cette IRM. »

*lignes 73 à 75*

```python
def alerter(patient_id: str, vol_ml: float, horodatage, site: str | None = None,
            seuil_ml: float = config.SEUIL_ALERTE_ML, chemin: Path = config.ALERTES_PATH) -> bool:
    """Enregistre une alerte si le volume de lésion prédit dépasse le seuil. Renvoie True si alerte."""
```

**À dire :** « Cette fonction enregistre une alerte si le volume prédit dépasse le seuil. »

*lignes 76 à 77*

```python
if vol_ml is None or vol_ml < seuil_ml:
    return False
```

**À dire :** « Ici, sous le seuil, pas d'alerte. »

*lignes 78 à 81*

```python
if deja_alerte(patient_id, horodatage, chemin):
    # lot rejoué après une reprise : l'alerte de cette IRM est déjà enregistrée
    log.info("Alerte déjà enregistrée pour %s (%s) : pas de doublon", patient_id, horodatage)
    return True
```

**À dire :** « Ici, si l'alerte de cette IRM est déjà enregistrée, par exemple parce que le lot a été rejoué après une reprise, on ne l'écrit pas une deuxième fois. »

*lignes 82 à 84*

```python
alerte = {"date_alerte": datetime.now(timezone.utc).isoformat(timespec="seconds"),
          "patient_id": patient_id, "site": site, "horodatage_irm": str(horodatage),
          "vol_lesion_predit_ml": round(float(vol_ml), 2), "seuil_ml": seuil_ml}
```

**À dire :** « Ici, on prépare l'alerte : date, patient, centre, heure de l'IRM, volume et seuil. »

*lignes 85 à 87*

```python
chemin.parent.mkdir(parents=True, exist_ok=True)
with chemin.open("a", encoding="utf-8") as f:
    f.write(json.dumps(alerte, ensure_ascii=False) + "\n")
```

**À dire :** « Ici, on l'ajoute au fichier d'alertes, une ligne JSON par alerte. »

*lignes 88 à 89*

```python
log.warning("ALERTE grosse lésion : %s, %.1f mL prédits (seuil %.0f mL)", patient_id, vol_ml, seuil_ml)
return True
```

**À dire :** « Ici, on l'écrit aussi dans le journal, et on renvoie vrai. »

*lignes 92 à 93*

```python
def lire_progression(chemin: Path = config.PROGRESSION_PATH) -> pd.DataFrame:
    """Une ligne par lot et par requête, avec les mesures utiles."""
```

**À dire :** « Cette fonction relit le journal de progression : une ligne par lot. »

*lignes 94 à 95*

```python
if not chemin.exists():
    return pd.DataFrame()
```

**À dire :** « Ici, s'il n'existe pas, on renvoie un tableau vide. »

*lignes 96 à 100*

```python
lignes = []
for texte in chemin.read_text(encoding="utf-8").splitlines():
    if not texte.strip():
        continue
    p = json.loads(texte)
```

**À dire :** « Ici, on lit chaque ligne non vide. »

*lignes 101 à 110*

```python
duree = p.get("durationMs", {})
lignes.append({"requete": p.get("name"), "lot": p.get("batchId"), "horodatage": p.get("timestamp"),
               "lignes_entree": p.get("numInputRows", 0),
               "lignes_par_s_traitees": p.get("processedRowsPerSecond", 0.0),
               "duree_lot_ms": duree.get("triggerExecution", 0),
               "duree_addBatch_ms": duree.get("addBatch", 0),
               "watermark": (p.get("eventTime") or {}).get("watermark"),
               "lignes_etat": sum(o.get("numRowsTotal", 0) for o in p.get("stateOperators", [])),
               "lignes_tardives_ecartees": sum(o.get("numRowsDroppedByWatermark", 0)
                                               for o in p.get("stateOperators", []))})
```

**À dire :** « Ici, on garde les mesures utiles : lignes en entrée, débit, durée, watermark, lignes dans l'état et lignes écartées par le watermark. »

*ligne 111*

```python
return pd.DataFrame(lignes)
```

**À dire :** « Ici, on renvoie le tableau. »

*lignes 114 à 115*

```python
def fig_progression(prog: pd.DataFrame, chemin: Path) -> None:
    """Durée de chaque lot non vide, pour chaque requête."""
```

**À dire :** « Cette figure montre la durée des lots non vides, pour chaque requête. »

*lignes 116 à 118*

```python
d = prog[prog.lignes_entree > 0]
requetes = list(dict.fromkeys(d.requete))
fig, axes = plt.subplots(1, max(len(requetes), 1), figsize=(11, 4), squeeze=False)
```

**À dire :** « Ici, on garde les lots non vides et on fait un graphique par requête. »

*lignes 119 à 121*

```python
for ax, (req, couleur) in zip(axes[0], zip(requetes, [BLEU, ORANGE])):
    r = d[d.requete == req]
    ax.bar(r.lot.astype(str), r.duree_lot_ms / 1000, color=couleur, width=0.6)
```

**À dire :** « Ici, une barre par lot. »

*lignes 122 à 127*

```python
for x, (s, tard, wm) in enumerate(zip(r.duree_lot_ms / 1000, r.lignes_tardives_ecartees, r.watermark)):
    if tard:
        ax.annotate(f"{tard} ligne en retard écartée\n(watermark {str(wm)[11:16]})", (x, s),
                    xytext=(x, r.duree_lot_ms.max() / 1000 * 1.12), textcoords="data", ha="right", va="center",
                    fontsize=8, color=TEXTE,
                    arrowprops={"arrowstyle": "-", "color": TEXTE_2, "lw": 0.8})
```

**À dire :** « Ici, on annote le lot où une ligne en retard a été écartée, avec la valeur du watermark. »

*lignes 128 à 132*

```python
ax.set_xlabel("Numéro de lot", color=TEXTE)
ax.set_ylabel("Durée du lot (s)", color=TEXTE)
ax.set_title(f"Requête « {req} »", color=TEXTE, loc="left")
style_axes(ax)
ax.set_ylim(0, r.duree_lot_ms.max() / 1000 * 1.25)
```

**À dire :** « Ici, les titres et les échelles. »

*lignes 133 à 134*

```python
fig.suptitle("Streaming : durée des lots non vides, une IRM par lot (StreamingQueryListener)", color=TEXTE,
             x=0.01, ha="left")
```

**À dire :** « Ici, un titre général. »

*lignes 135 à 137*

```python
fig.tight_layout()
fig.savefig(chemin, dpi=150)
plt.close(fig)
```

**À dire :** « Ici, on enregistre. »

*ligne 140*

```python
def rapport_monitoring() -> pd.DataFrame:
```

**À dire :** « Cette fonction écrit le rapport de monitoring. »

*lignes 141 à 144*

```python
prog = lire_progression()
if prog.empty:
    log.warning("Aucune progression enregistrée dans %s", config.PROGRESSION_PATH)
    return prog
```

**À dire :** « Ici, on lit la progression, et on s'arrête s'il n'y a rien. »

*lignes 145 à 146*

```python
prog.to_csv(config.REPORTS_DIR / "streaming_progression.csv", index=False)
fig_progression(prog, config.FIGURES_DIR / "08_streaming_lots.png")
```

**À dire :** « Ici, on écrit le tableau en CSV et la figure 8. »

*lignes 147 à 152*

```python
resume = (prog.groupby("requete")
          .agg(lots=("lot", "nunique"), lots_non_vides=("lignes_entree", lambda s: int((s > 0).sum())),
               lignes=("lignes_entree", "sum"),
               duree_mediane_lot_s=("duree_lot_ms", lambda s: round(float(s[s > 0].median()) / 1000, 2)),
               lignes_tardives_ecartees=("lignes_tardives_ecartees", "max"))
          .reset_index())
```

**À dire :** « Ici, on résume par requête : nombre de lots, lots non vides, lignes, durée médiane d'un lot et lignes écartées. Résultat : 22,9 secondes par lot pour la segmentation, 9,6 pour l'agrégation. »

*lignes 153 à 154*

```python
alertes = (pd.read_json(config.ALERTES_PATH, lines=True) if config.ALERTES_PATH.exists()
           and config.ALERTES_PATH.stat().st_size else pd.DataFrame())
```

**À dire :** « Ici, on relit les alertes. »

*lignes 155 à 160*

```python
texte = ["# Monitoring du streaming\n",
         f"Progression de chaque lot : `{config.PROGRESSION_PATH.name}` "
         "(une ligne JSON par lot, écrite par le StreamingQueryListener).\n",
         "\n## Résumé par requête\n\n", vers_markdown(resume), "\n",
         f"\n## Alertes (lésion prédite >= {config.SEUIL_ALERTE_ML:g} mL)\n\n",
         vers_markdown(alertes) if not alertes.empty else "Aucune alerte.", "\n"]
```

**À dire :** « Ici, on prépare le texte du rapport avec les deux tableaux. »

*lignes 161 à 163*

```python
(config.REPORTS_DIR / "monitoring.md").write_text("".join(texte), encoding="utf-8")
log.info("Rapport de monitoring : %d lots, %d alerte(s)", len(prog), len(alertes))
return resume
```

**À dire :** « Ici, on l'écrit et on note le nombre de lots et d'alertes. »

*lignes 166 à 167*

```python
if __name__ == "__main__":
    rapport_monitoring()
```

**À dire :** « Ici, on peut refaire le rapport seul, après un passage du streaming. »

**À dire (fin du fichier) :** « Grâce au listener, on garde une trace écrite de chaque lot, même après l'arrêt de Spark, ce qui n'est pas le cas de l'interface web. »


## `src/optimisation.py`

**À dire (introduction) :** « Ce fichier sert à mesurer trois optimisations, avant et après : le cache, le nombre de partitions de shuffle et l'écriture partitionnée. »

*lignes 1 à 15*

```python
"""Étape 10 : optimisation, mesures avant / après.

Trois expériences sur un sous-ensemble de patients (10 par défaut), 3 répétitions, médiane :

1. cache / persist : trois actions sur le même DataFrame de features (normalisation + voisinage) ;
   sans cache, chaque action recalcule les fenêtres ;
2. spark.sql.shuffle.partitions : 200 (défaut Spark), 16 (notre réglage) et 4, AQE désactivé
   pour voir l'effet brut du réglage, puis 200 avec AQE ;
3. écriture partitionBy(patient_id) : sans repartition, chaque tâche écrit un fichier par
   patient rencontré ; avec repartition("patient_id"), un fichier par patient.

La partie mémoire (spark.driver.memory, PARALLELISME_NIFTI) vient des incidents mesurés
pendant l'ingestion et le calcul des features : voir reports/notes_rapport.md.

Usage : python -m src.optimisation [--limite 10] [--repetitions 3]
```

**À dire :** « Ici, on décrit les trois expériences, sur 10 patients, avec 3 répétitions et la médiane. »

*lignes 24 à 26*

```python
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
```

**À dire :** « Ici, on écrit les figures sans fenêtre. »

*ligne 38*

```python
log = config.get_logger("optimisation")
```

**À dire :** « Ici, on récupère le logger. »

*lignes 40 à 41*

```python
BENCH_DIR = config.DATA_DIR / "bench_ecriture"
REPRISE_DIR = config.DATA_DIR / "reprise_optimisation"
```

**À dire :** « Ici, le dossier temporaire des écritures et le dossier des points de reprise. »

*lignes 44 à 49*

```python
def actions_repetees(df: DataFrame) -> list:
    """Trois actions typiques d'une exploration : comptes, moyennes par classe, histogramme.

    Les trois utilisent des features de fenêtre : si une action ne lit que label ou int_norm,
    Catalyst supprime les fenêtres inutiles (élagage des colonnes) et le cache n'a rien à épargner.
    """
```

**À dire :** « Cette fonction fait trois actions sur le même DataFrame. Elles utilisent toutes des features de fenêtre : sinon Spark supprime les colonnes inutiles et le cache n'a rien à épargner. »

*lignes 50 à 52*

```python
r1 = df.filter(F.col("contraste6") > 0).groupBy("label").count().collect()
r2 = df.groupBy("label").agg(F.avg("moy6"), F.avg("contraste6"), F.avg("std6")).collect()
r3 = df.groupBy(F.floor(F.col("moy6") * 2).alias("b")).count().collect()
```

**À dire :** « Ici, un comptage filtré, des moyennes par classe et un histogramme. »

*ligne 53*

```python
return [sorted(tuple(r) for r in x) for x in (r1, r2, r3)]
```

**À dire :** « Ici, on renvoie les résultats triés pour les comparer. »

*lignes 56 à 57*

```python
def taille_cache(spark) -> tuple[float, float]:
    """Mémoire et disque occupés par les données en cache (Mo), d'après le BlockManager."""
```

**À dire :** « Cette fonction lit la taille des données en cache. »

*lignes 58 à 60*

```python
infos = spark.sparkContext._jsc.sc().getRDDStorageInfo()
memoire = sum(i.memSize() for i in infos) / 1e6
disque = sum(i.diskSize() for i in infos) / 1e6
```

**À dire :** « Ici, on additionne la mémoire et le disque utilisés. »

*ligne 61*

```python
return memoire, disque
```

**À dire :** « Ici, on renvoie les deux tailles. »

*ligne 64*

```python
def exp_cache(spark, base, repetitions: int) -> list[dict]:
```

**À dire :** « Cette expérience mesure le cache. »

*lignes 65 à 66*

```python
variantes = {"sans cache": None, "persist MEMORY_AND_DISK": StorageLevel.MEMORY_AND_DISK,
             "persist DISK_ONLY": StorageLevel.DISK_ONLY}
```

**À dire :** « Ici, trois variantes : sans cache, cache en mémoire et disque, cache sur disque seulement. »

*lignes 67 à 68*

```python
mesures = {nom: [] for nom in variantes}
resultats, tailles = {}, {}
```

**À dire :** « Ici, on prépare les mesures. »

*lignes 69 à 70*

```python
for rep in range(repetitions):
    for nom, niveau in variantes.items():
```

**À dire :** « Ici, on alterne les variantes à chaque répétition. »

*ligne 71*

```python
df = voisinage_fenetres(normaliser(base()), rayon2=True)
```

**À dire :** « Ici, on reconstruit les features à chaque mesure. »

*lignes 72 à 74*

```python
debut = time.perf_counter()
if niveau is not None:
    df = df.persist(niveau)
```

**À dire :** « Ici, on démarre le chronomètre et on met en cache si la variante le demande. »

*lignes 75 à 76*

```python
res = actions_repetees(df)
mesures[nom].append(time.perf_counter() - debut)
```

**À dire :** « Ici, on fait les trois actions et on garde la durée. »

*lignes 77 à 79*

```python
if rep == 0:
    resultats[nom] = res
    tailles[nom] = taille_cache(spark) if niveau is not None else (0.0, 0.0)
```

**À dire :** « Ici, à la première répétition, on garde le résultat et la taille du cache. »

*lignes 80 à 81*

```python
df.unpersist(blocking=True)
spark.sparkContext._jvm.System.gc()
```

**À dire :** « Ici, on libère le cache et la mémoire. »

*lignes 82 à 83*

```python
assert all(all(memes_resultats(a, b) for a, b in zip(r, resultats["sans cache"])) for r in resultats.values()), \
    "résultats différents selon le cache"
```

**À dire :** « Ici, on vérifie que les trois variantes donnent le même résultat. »

*lignes 84 à 87*

```python
return [{"experience": "cache", "variante": nom, "duree_mediane_s": round(statistics.median(d), 2),
         "durees_s": " / ".join(f"{x:.1f}" for x in d), "cache_memoire_mo": round(tailles[nom][0], 1),
         "cache_disque_mo": round(tailles[nom][1], 1), "retenu": nom == "persist MEMORY_AND_DISK"}
        for nom, d in mesures.items()]
```

**À dire :** « Ici, le résultat : 14,9 secondes sans cache, 7,7 avec, presque deux fois plus rapide. Dans une première version, deux actions ne lisaient pas les fenêtres, et le cache ralentissait : 8,5 secondes contre 6,2. »

*ligne 90*

```python
def exp_partitions(spark, base, repetitions: int) -> list[dict]:
```

**À dire :** « Cette expérience mesure le nombre de partitions de shuffle. »

*lignes 91 à 93*

```python
def requete():
    return (voisinage_fenetres(normaliser(base()), rayon2=False)
            .groupBy("patient_id", "label").agg(F.count("*").alias("n"), F.avg("contraste6").alias("c")))
```

**À dire :** « Ici, la requête : les voisins, puis un groupBy par patient et par label. »

*lignes 94 à 99*

```python
reglages = {"200, AQE désactivé": {"spark.sql.shuffle.partitions": "200", "spark.sql.adaptive.enabled": "false"},
            "16, AQE désactivé": {"spark.sql.shuffle.partitions": "16", "spark.sql.adaptive.enabled": "false"},
            "4, AQE désactivé": {"spark.sql.shuffle.partitions": "4", "spark.sql.adaptive.enabled": "false"},
            "200, AQE activé": {"spark.sql.shuffle.partitions": "200", "spark.sql.adaptive.enabled": "true"},
            "16, AQE activé (config du projet)": {"spark.sql.shuffle.partitions": "16",
                                                  "spark.sql.adaptive.enabled": "true"}}
```

**À dire :** « Ici, cinq réglages : 200, 16 et 4 partitions sans exécution adaptative, puis 200 et 16 avec. »

*ligne 100*

```python
res = mesurer(spark, {nom: requete for nom in reglages}, repetitions, reglages)
```

**À dire :** « Ici, on mesure toutes les variantes dans la même session. »

*lignes 101 à 102*

```python
ref = res["16, AQE activé (config du projet)"]["resultat"]
assert all(memes_resultats(r["resultat"], ref) for r in res.values()), "résultats différents selon les partitions"
```

**À dire :** « Ici, on vérifie qu'elles donnent le même résultat. »

*lignes 103 à 106*

```python
return [{"experience": "partitions de shuffle", "variante": nom,
         "duree_mediane_s": round(statistics.median(r["durees"]), 2),
         "durees_s": " / ".join(f"{x:.1f}" for x in r["durees"]), "taches": r["taches"][0],
         "retenu": nom.endswith("(config du projet)")} for nom, r in res.items()]
```

**À dire :** « Ici, le résultat : 54 secondes et 1 053 tâches avec 200 partitions, contre 4,7 secondes avec notre réglage. Environ 54 millisecondes par tâche en plus. »

*lignes 109 à 111*

```python
def compter_fichiers(dossier) -> tuple[int, float]:
    fichiers = list(dossier.rglob("*.parquet"))
    return len(fichiers), sum(f.stat().st_size for f in fichiers) / 1e6
```

**À dire :** « Cette fonction compte les fichiers Parquet écrits et leur taille. »

*ligne 114*

```python
def exp_ecriture(spark, base, repetitions: int) -> list[dict]:
```

**À dire :** « Cette expérience mesure l'écriture partitionnée par patient. »

*lignes 115 à 116*

```python
variantes = {"sans repartition": lambda df: df,
             "repartition(patient_id)": lambda df: df.repartition("patient_id")}
```

**À dire :** « Ici, deux variantes : sans repartition, et avec repartition par patient. »

*lignes 117 à 118*

```python
mesures = {nom: [] for nom in variantes}
fichiers = {}
```

**À dire :** « Ici, on prépare les mesures. »

*lignes 119 à 120*

```python
for rep in range(repetitions):
    for i, (nom, preparer) in enumerate(variantes.items()):
```

**À dire :** « Ici, on alterne les variantes. »

*ligne 121*

```python
sortie = BENCH_DIR / f"v{i}"
```

**À dire :** « Ici, chaque variante écrit dans son propre dossier. »

*ligne 122*

```python
df = preparer(base().repartition(8))   # 8 partitions mélangées, comme après un calcul
```

**À dire :** « Ici, on mélange les données en 8 partitions, comme après un calcul. »

*lignes 123 à 125*

```python
debut = time.perf_counter()
df.write.mode("overwrite").partitionBy("patient_id").parquet(str(sortie))
mesures[nom].append(time.perf_counter() - debut)
```

**À dire :** « Ici, on chronomètre l'écriture partitionnée par patient. »

*ligne 126*

```python
fichiers[nom] = compter_fichiers(sortie)
```

**À dire :** « Ici, on compte les fichiers écrits. »

*ligne 127*

```python
shutil.rmtree(BENCH_DIR, ignore_errors=True)
```

**À dire :** « Ici, on supprime les fichiers de test. »

*lignes 128 à 131*

```python
return [{"experience": "écriture partitionnée", "variante": nom,
         "duree_mediane_s": round(statistics.median(d), 2), "durees_s": " / ".join(f"{x:.1f}" for x in d),
         "fichiers": fichiers[nom][0], "taille_mo": round(fichiers[nom][1], 1),
         "retenu": nom == "repartition(patient_id)"} for nom, d in mesures.items()]
```

**À dire :** « Ici, le résultat : sans repartition, chaque tâche écrit un fichier par patient, 80 fichiers en 5 secondes. Avec repartition, un fichier par patient, 10 fichiers en 2 secondes. »

*lignes 134 à 135*

```python
def fig_benchmark(tableau: pd.DataFrame, chemin) -> None:
    experiences = list(dict.fromkeys(tableau.experience))
```

**À dire :** « Cette fonction dessine la figure 9 : un graphique par expérience. »

*lignes 136 à 137*

```python
fig, axes = plt.subplots(len(experiences), 1, figsize=(9, 2.2 + 1.2 * len(tableau)), squeeze=False,
                         gridspec_kw={"height_ratios": [tableau.experience.eq(e).sum() for e in experiences]})
```

**À dire :** « Ici, on fait un graphique par expérience, de hauteur proportionnelle au nombre de variantes. »

*lignes 138 à 141*

```python
for ax, exp in zip(axes[:, 0], experiences):
    t = tableau[tableau.experience == exp].iloc[::-1]
    couleurs = [ORANGE if r else BLEU for r in t.retenu]
    ax.barh(t.variante, t.duree_mediane_s, color=couleurs, height=0.6)
```

**À dire :** « Ici, une barre par variante, en orange pour le réglage retenu. »

*lignes 142 à 143*

```python
for y, v in enumerate(t.duree_mediane_s):
    ax.text(v, y, f" {v:.1f} s", va="center", fontsize=8, color=TEXTE)
```

**À dire :** « Ici, on écrit la durée au bout de chaque barre. »

*lignes 144 à 147*

```python
ax.set_title(exp.capitalize(), color=TEXTE, loc="left", fontsize=10)
ax.set_xlim(0, t.duree_mediane_s.max() * 1.18)
style_axes(ax)
ax.tick_params(axis="y", labelsize=8)
```

**À dire :** « Ici, les titres et le style. »

*ligne 148*

```python
axes[-1, 0].set_xlabel("Durée médiane sur 3 répétitions (s)", color=TEXTE)
```

**À dire :** « Ici, le titre de l'axe. »

*lignes 149 à 151*

```python
fig.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=ORANGE), plt.Rectangle((0, 0), 1, 1, color=BLEU)],
           labels=["réglage retenu", "autre réglage"], loc="upper right", frameon=False, fontsize=8,
           labelcolor=TEXTE_2)
```

**À dire :** « Ici, la légende. »

*lignes 152 à 154*

```python
fig.tight_layout()
fig.savefig(chemin, dpi=150)
plt.close(fig)
```

**À dire :** « Ici, on enregistre. »

*ligne 157*

```python
def ecrire_markdown(tableau: pd.DataFrame, n_patients: int, n_blocs: int) -> None:
```

**À dire :** « Cette fonction écrit le rapport markdown. »

*lignes 158 à 160*

```python
colonnes = [c for c in tableau.columns if c != "experience"]
texte = [f"# Optimisation : mesures avant / après\n\n{n_patients} patients, {n_blocs} blocs, "
         "3 répétitions (médiane), mode local[*].\n"]
```

**À dire :** « Ici, le titre, le nombre de patients et de blocs. »

*lignes 161 à 163*

```python
for exp, t in tableau.groupby("experience", sort=False):
    t = t[colonnes].dropna(axis=1, how="all")
    texte += [f"\n## {exp.capitalize()}\n\n", vers_markdown(t, decimales=2), "\n"]
```

**À dire :** « Ici, un tableau par expérience. »

*ligne 164*

```python
(config.REPORTS_DIR / "benchmark.md").write_text("".join(texte), encoding="utf-8")
```

**À dire :** « Ici, on écrit le fichier. »

*lignes 167 à 171*

```python
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--limite", type=int, default=10, help="nombre de patients utilisés")
    parser.add_argument("--repetitions", type=int, default=3)
    args = parser.parse_args()
```

**À dire :** « Ici, on accepte le nombre de patients et de répétitions. »

*ligne 173*

```python
spark = config.get_spark()
```

**À dire :** « Ici, on démarre Spark. »

*lignes 174 à 175*

```python
ids = sorted(r.patient_id for r in spark.read.parquet(str(config.PATIENTS_DIR)).select("patient_id").collect())
choisis = ids[:args.limite]
```

**À dire :** « Ici, on prend les 10 premiers patients par ordre alphabétique. »

*lignes 177 à 178*

```python
def base():
    return spark.read.parquet(str(config.VOXELS_DIR)).filter(F.col("patient_id").isin(choisis))
```

**À dire :** « Ici, une fonction relit leurs blocs à chaque appel. »

*lignes 180 à 181*

```python
n_blocs = base().count()
log.info("Optimisation sur %d patients (%d blocs), %d répétitions", len(choisis), n_blocs, args.repetitions)
```

**À dire :** « Ici, on compte les blocs : 2 001 820. »

*lignes 182 à 184*

```python
# point de reprise par expérience : si la surveillance arrête le script, on ne refait pas les expériences finies
# (les variantes d'une même expérience sont toujours mesurées dans la même session, donc comparables)
signature = f"{len(choisis)}-{n_blocs}-{args.repetitions}"
```

**À dire :** « Ici, on prépare un point de reprise par expérience. Les variantes d'une même expérience sont toujours mesurées dans la même session, donc elles restent comparables. »

*lignes 185 à 186*

```python
lignes = []
for nom, exp in (("cache", exp_cache), ("partitions", exp_partitions), ("ecriture", exp_ecriture)):
```

**À dire :** « Ici, on boucle sur les trois expériences. »

*ligne 187*

```python
sauve = REPRISE_DIR / f"{nom}_{signature}.csv"
```

**À dire :** « Ici, le fichier de reprise de l'expérience. »

*lignes 188 à 191*

```python
if sauve.exists():
    lignes += pd.read_csv(sauve).to_dict("records")
    log.info("Expérience %s déjà faite, reprise depuis %s", nom, sauve.name)
    continue
```

**À dire :** « Ici, si l'expérience est déjà faite, on reprend son résultat. Pendant la nuit, la surveillance a arrêté ce benchmark 71 fois à cause de la RAM. »

*lignes 192 à 193*

```python
debut = time.perf_counter()
res = exp(spark, base, args.repetitions)
```

**À dire :** « Ici, sinon, on lance l'expérience. »

*lignes 194 à 195*

```python
REPRISE_DIR.mkdir(parents=True, exist_ok=True)
pd.DataFrame(res).to_csv(sauve, index=False)
```

**À dire :** « Ici, on sauvegarde son résultat. »

*lignes 196 à 197*

```python
lignes += res
log.info("Expérience %s terminée en %.0f s", nom, time.perf_counter() - debut)
```

**À dire :** « Ici, on l'ajoute et on note sa durée. »

*lignes 198 à 199*

```python
tableau = pd.DataFrame(lignes)
tableau.to_csv(config.REPORTS_DIR / "benchmark.csv", index=False)
```

**À dire :** « Ici, on écrit le tableau complet en CSV. »

*lignes 200 à 201*

```python
ecrire_markdown(tableau, len(choisis), n_blocs)
fig_benchmark(tableau, config.FIGURES_DIR / "09_benchmark_optimisation.png")
```

**À dire :** « Ici, on écrit le rapport et la figure. »

*ligne 202*

```python
log.info("Mesures :\n%s", tableau[["experience", "variante", "duree_mediane_s"]].to_string(index=False))
```

**À dire :** « Ici, on affiche les mesures. »

*ligne 203*

```python
shutil.rmtree(REPRISE_DIR, ignore_errors=True)
```

**À dire :** « Ici, tout est fini : on supprime les points de reprise. »

*lignes 206 à 207*

```python
if __name__ == "__main__":
    config.lancer(main)
```

**À dire :** « Ici, on lance le script par config.lancer. »

**À dire (fin du fichier) :** « Les mesures confirment nos réglages : 16 partitions avec exécution adaptative, cache seulement quand un calcul coûteux est vraiment réutilisé, et repartition par patient avant l'écriture. »


## `notebooks/demonstration.ipynb`

**À dire (introduction) :** « Ce notebook sert à la démonstration : il relit les résultats des scripts et refait quelques opérations courtes avec Spark, sans relancer les calculs longs. »

*cellule de code 1, lignes 1 à 5*

```python
import sys
from pathlib import Path

PROJET = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(PROJET))
```

**À dire :** « Ici, on ajoute le dossier du projet au chemin Python, que le notebook soit lancé depuis son dossier ou depuis le projet. »

*cellule de code 1, lignes 12 à 13*

```python
pd.set_option("display.width", 160)
spark = config.get_spark()
```

**À dire :** « Ici, on règle l'affichage et on démarre Spark avec la même fonction que les scripts. »

*cellule de code 2, lignes 1 à 3*

```python
voxels = spark.read.parquet(str(config.VOXELS_DIR))
voxels.printSchema()
voxels.createOrReplaceTempView("voxels")
```

**À dire :** « Ici, on lit la table de voxels, on affiche son schéma et on l'enregistre comme vue SQL. »

*cellule de code 2, lignes 4 à 8*

```python
spark.sql("""
    SELECT COUNT(DISTINCT patient_id) AS patients, COUNT(*) AS blocs,
           ROUND(100 * AVG(label), 2) AS pct_lesion
    FROM voxels
""").show()
```

**À dire :** « Ici, une requête Spark SQL donne le nombre de patients, de blocs et le pourcentage de lésion. »

*cellule de code 3, lignes 1 à 2*

```python
controle = pd.read_csv(config.REPORTS_DIR / "controle_lesions_ingestion.csv")
controle["statut"].value_counts()
```

**À dire :** « Ici, on montre le contrôle de l'ingestion : tous les patients sont ok. »

*cellule de code 4, lignes 1 à 2*

```python
display(Image(str(config.FIGURES_DIR / "03_intensite_par_patient.png"), width=800))
display(Image(str(config.FIGURES_DIR / "04_histogrammes_centres.png"), width=800))
```

**À dire :** « Ici, on affiche les figures des intensités par centre. »

*cellule de code 5, ligne 1*

```python
pd.read_csv(config.REPORTS_DIR / "bilan_split.csv")
```

**À dire :** « Ici, on affiche le bilan du découpage. »

*cellule de code 6, lignes 1 à 3*

```python
resultats = pd.read_csv(config.REPORTS_DIR / "resultats_modeles.csv")
resultats[resultats.seuil_nom == "hors_pli"][["modele", "seuil", "dice", "dice_moyen_patient", "precision",
                                              "rappel", "auc_roc", "auc_pr", "auc_pr_cv"]]
```

**À dire :** « Ici, on affiche les résultats des modèles avec le seuil hors pli. »

*cellule de code 7, lignes 1 à 2*

```python
display(Image(str(config.FIGURES_DIR / "06_comparaison_modeles.png"), width=800))
display(Image(str(config.FIGURES_DIR / "07_importance_features.png"), width=650))
```

**À dire :** « Ici, on affiche la comparaison des modèles et l'importance des features. »

*cellule de code 8, lignes 5 à 6*

```python
meta = json.loads((config.MODELS_DIR / "meilleur_modele.json").read_text(encoding="utf-8"))
modele = PipelineModel.load(str(MODELE_DIR))
```

**À dire :** « Ici, on lit le seuil et on recharge le modèle depuis le disque. »

*cellule de code 8, lignes 7 à 8*

```python
split = pd.read_csv(config.DATA_DIR / "split_patients.csv")
choisis = split[split.split == "test"].sort_values("patient_id").groupby("classe").head(1)
```

**À dire :** « Ici, on prend le premier patient de test de chaque classe de volume. »

*cellule de code 8, ligne 10*

```python
test = spark.read.parquet(str(config.FEATURES_DIR / "test")).filter(F.col("patient_id").isin(list(choisis.patient_id)))
```

**À dire :** « Ici, on lit leurs features de test. »

*cellule de code 8, lignes 11 à 12*

```python
pred = (avec_probabilite(modele.transform(test))
        .withColumn("prediction", (F.col("p_lesion") >= meta["seuil"]).cast("int")))
```

**À dire :** « Ici, on applique le modèle et le seuil. »

*cellule de code 8, lignes 13 à 16*

```python
bilan = (pred.groupBy("patient_id")
         .agg(F.sum("label").alias("blocs_reels"), F.sum("prediction").alias("blocs_predits"),
              F.sum(F.col("label") * F.col("prediction")).alias("vrais_positifs"))
         .toPandas())   # 4 lignes seulement
```

**À dire :** « Ici, un groupBy par patient compte les blocs réels, prédits et les vrais positifs. Seulement 4 lignes reviennent en pandas. »

*cellule de code 8, lignes 17 à 18*

```python
total = bilan.blocs_reels + bilan.blocs_predits
bilan["dice"] = (2 * bilan.vrais_positifs / total.where(total > 0)).fillna(1.0).round(3)
```

**À dire :** « Ici, on calcule le Dice. »

*cellule de code 8, lignes 19 à 20*

```python
print(f"{meta['modele']}, seuil {meta['seuil']:.3f}")
choisis[["patient_id", "classe"]].merge(bilan, on="patient_id").sort_values("classe")
```

**À dire :** « Ici, on affiche le résultat : un Dice de 0 pour les deux plus petites classes, 0,14 pour la troisième et 0,77 pour les plus grosses lésions. On voit en direct la limite sur les petites lésions. »

*cellule de code 9, ligne 1*

```python
display(Markdown((config.REPORTS_DIR / "spark_avance.md").read_text(encoding="utf-8")))
```

**À dire :** « Ici, on affiche les mesures de Spark avancé. »

*cellule de code 10, lignes 1 à 4*

```python
display(pd.read_csv(config.REPORTS_DIR / "streaming_segmentations.csv")[
    ["patient_id", "horodatage", "vol_lesion_reel_ml", "vol_lesion_predit_ml", "dice", "alerte"]])
display(pd.read_csv(config.REPORTS_DIR / "streaming_fenetres.csv"))
display(Image(str(config.FIGURES_DIR / "08_streaming_lots.png"), width=850))
```

**À dire :** « Ici, on affiche les résultats du streaming, les fenêtres et la figure des lots. »

*cellule de code 11, lignes 1 à 2*

```python
display(Markdown((config.REPORTS_DIR / "benchmark.md").read_text(encoding="utf-8")))
display(Image(str(config.FIGURES_DIR / "09_benchmark_optimisation.png"), width=750))
```

**À dire :** « Ici, on affiche le benchmark et la figure 9. »

*cellule de code 12, ligne 1*

```python
config.stop_spark()
```

**À dire :** « Ici, on arrête Spark. »


## `tests/test_streaming.py`

**À dire (introduction) :** « Ce fichier sert à tester le simulateur, le monitoring, le bilan du streaming et l'écriture idempotente des lots. »

*ligne 1*

```python
"""Tests du simulateur, du monitoring, du bilan de segmentation et de l'écriture idempotente du streaming."""
```

**À dire :** « Ici, on liste ce qu'on teste. »

*lignes 12 à 14*

```python
def test_horodatages_croissants_puis_un_retard():
    h = simulateur.horodatages(6, ecart_min=4)
    assert [(x - simulateur.T0) / timedelta(minutes=1) for x in h[:-1]] == [0, 4, 8, 12, 16]
```

**À dire :** « Ici, les heures avancent de 4 minutes : 0, 4, 8, 12, 16. »

*lignes 15 à 16*

```python
# la dernière IRM est plus ancienne que le maximum moins le watermark (5 min) : elle sera écartée
assert max(h) - h[-1] > timedelta(minutes=5)
```

**À dire :** « Ici, la dernière IRM a plus de 5 minutes de retard sur la plus récente : le watermark l'écartera. »

*lignes 19 à 22*

```python
def test_depot_atomique(tmp_path):
    irm = {"patient_id": "sub-x", "site": "R0", "t1_rel": "a", "masque_rel": "b",
           "horodatage": "2026-01-05T08:00:00+00:00"}
    f = simulateur.deposer(irm, tmp_path / "incoming", tmp_path / "tmp")
```

**À dire :** « Ici, on dépose un message. »

*lignes 23 à 25*

```python
assert f.parent == tmp_path / "incoming"
assert json.loads(f.read_text(encoding="utf-8")) == irm
assert list((tmp_path / "tmp").iterdir()) == []   # rien ne reste dans le dossier provisoire
```

**À dire :** « Ici, il est dans le bon dossier, intact, et rien ne reste dans le dossier provisoire. »

*lignes 28 à 32*

```python
def test_alerte_seulement_au_dessus_du_seuil(tmp_path):
    chemin = tmp_path / "alertes.jsonl"
    assert not monitoring.alerter("p1", 10.0, "t", seuil_ml=50, chemin=chemin)
    assert not monitoring.alerter("p2", None, "t", seuil_ml=50, chemin=chemin)
    assert monitoring.alerter("p3", 50.0, "t", seuil_ml=50, chemin=chemin)
```

**À dire :** « Ici, 10 mL ou aucun volume ne déclenchent pas d'alerte, 50 mL oui. »

*lignes 33 à 34*

```python
lignes = [json.loads(x) for x in chemin.read_text(encoding="utf-8").splitlines()]
assert [x["patient_id"] for x in lignes] == ["p3"]
```

**À dire :** « Ici, une seule alerte est écrite. »

*lignes 37 à 43*

```python
def test_lecture_progression(tmp_path):
    chemin = tmp_path / "prog.jsonl"
    lots = [{"name": "q", "batchId": 0, "timestamp": "t0", "numInputRows": 0, "durationMs": {"triggerExecution": 10}},
            {"name": "q", "batchId": 1, "timestamp": "t1", "numInputRows": 2, "processedRowsPerSecond": 0.5,
             "durationMs": {"triggerExecution": 4000, "addBatch": 3900}, "eventTime": {"watermark": "w"},
             "stateOperators": [{"numRowsTotal": 3, "numRowsDroppedByWatermark": 1}]}]
    chemin.write_text("\n".join(json.dumps(x) for x in lots) + "\n\n", encoding="utf-8")
```

**À dire :** « Ici, on écrit un faux journal de progression avec deux lots. »

*lignes 44 à 47*

```python
prog = monitoring.lire_progression(chemin)
assert list(prog.lignes_entree) == [0, 2]
assert prog.iloc[1].lignes_tardives_ecartees == 1 and prog.iloc[1].lignes_etat == 3
assert monitoring.lire_progression(tmp_path / "absent.jsonl").empty
```

**À dire :** « Ici, on vérifie les lignes lues, la ligne écartée par le watermark et l'état, et qu'un fichier absent donne un tableau vide. »

*lignes 50 à 52*

```python
def test_vers_markdown():
    df = pd.DataFrame({"a": ["x|y", None], "b": [1.23456, np.nan], "c": [2.0, 3.0], "d": [True, False]})
    lignes = vers_markdown(df, decimales=2).splitlines()
```

**À dire :** « Ici, on transforme un petit tableau en markdown. »

*lignes 53 à 55*

```python
assert lignes[0] == "| a | b | c | d |"
assert lignes[2] == "| x\\|y | 1.23 | 2 | oui |"
assert lignes[3] == "|  |  | 3 | non |"
```

**À dire :** « Ici, on vérifie l'en-tête, la barre protégée, l'arrondi et oui, non. »

*lignes 58 à 62*

```python
def test_bilan_segmentation(spark):
    from src.streaming import bilan_segmentation
    lignes = [("p1", 8.0, 1, 1), ("p1", 8.0, 1, 0), ("p1", 8.0, 0, 1), ("p1", 8.0, 0, 0),
              ("p2", 8.0, 0, 0), ("p2", 8.0, 0, 0)]
    df = spark.createDataFrame(lignes, "patient_id string, vol_bloc_mm3 double, label int, prediction_seuil int")
```

**À dire :** « Ici, deux patients avec leurs labels et prédictions. »

*lignes 63 à 66*

```python
b = bilan_segmentation(df).toPandas().set_index("patient_id")
assert b.loc["p1", "dice"] == 0.5                       # 2*1 / (2+2)
assert b.loc["p1", "vol_lesion_reel_ml"] == 2 * 8.0 / 1000
assert b.loc["p2", "dice"] == 1.0                       # rien à trouver, rien de prédit
```

**À dire :** « Ici, le Dice du premier vaut 0,5, son volume est juste, et le second, sans rien à trouver, a un Dice de 1. »

*lignes 69 à 74*

```python
def test_memes_resultats_tolere_l_ordre_de_sommation():
    from src.avance import memes_resultats
    assert memes_resultats([("a", 1, 0.1 + 0.2)], [("a", 1, 0.3)])
    assert not memes_resultats([("a", 1, 0.31)], [("a", 1, 0.3)])
    assert not memes_resultats([("a", 1, 0.3)], [("b", 1, 0.3)])
    assert not memes_resultats([("a", 1)], [("a", 1), ("b", 2)])
```

**À dire :** « Ici, on vérifie que la comparaison tolère l'ordre des additions, mais pas une vraie différence. »

*lignes 77 à 81*

```python
def test_compter_operateurs_plan_final_aqe_seulement():
    from src.features import compter_operateurs
    plan = ("== Physical Plan ==\nAdaptiveSparkPlan (9)\n+- == Final Plan ==\n   ResultQueryStage (4)\n"
            "   +- * HashAggregate (3)\n      +- ShuffleQueryStage (2)\n         +- Exchange (1)\n"
            "+- == Initial Plan ==\n   HashAggregate (8)\n   +- Exchange (7)\n      +- SortMergeJoin (6)\n\n(1) Exchange\n")
```

**À dire :** « Ici, un faux plan avec un plan final et un plan initial. »

*lignes 82 à 83*

```python
c = compter_operateurs(plan)
assert c["exchange"] == 1 and c["hash_aggregate"] == 1 and c["sort_merge_join"] == 0
```

**À dire :** « Ici, on ne doit compter que le plan final. »

*lignes 86 à 90*

```python
def test_alerte_pas_de_doublon_si_lot_rejoue(tmp_path):
    chemin = tmp_path / "alertes.jsonl"
    assert monitoring.alerter("p1", 80.0, "2026-01-05 08:00:00", seuil_ml=50, chemin=chemin)
    assert monitoring.alerter("p1", 80.0, "2026-01-05 08:00:00", seuil_ml=50, chemin=chemin)   # rejoué
    assert monitoring.alerter("p1", 80.0, "2026-01-05 09:00:00", seuil_ml=50, chemin=chemin)   # autre IRM
```

**À dire :** « Ici, on enregistre deux fois l'alerte de la même IRM, comme si son lot était rejoué, puis une alerte pour une autre IRM. »

*lignes 91 à 92*

```python
lignes = [json.loads(x) for x in chemin.read_text(encoding="utf-8").splitlines()]
assert [x["horodatage_irm"] for x in lignes] == ["2026-01-05 08:00:00", "2026-01-05 09:00:00"]
```

**À dire :** « Ici, on vérifie qu'il n'y a que deux alertes : le doublon n'a pas été écrit. »

*lignes 95 à 96*

```python
def test_lot_rejoue_sur_checkpoint_n_ecrit_rien_en_double(spark, tmp_path, monkeypatch):
    """Vraie reprise : on efface le commit du lot 0 du checkpoint, Spark rejoue ce lot (même batchId)."""
```

**À dire :** « Ce test fait une vraie reprise sur checkpoint : on efface le commit du lot 0, et Spark rejoue ce lot avec le même batchId. »

*lignes 97 à 101*

```python
from src import streaming
monkeypatch.setattr(streaming, "PROVISOIRE_STREAMING_DIR", tmp_path / "_provisoire")
entree, sortie, chk = tmp_path / "entree", tmp_path / "sortie", tmp_path / "chk"
entree.mkdir()
(entree / "a.json").write_text('{"patient_id": "p1", "v": 1}\n{"patient_id": "p2", "v": 2}\n', encoding="utf-8")
```

**À dire :** « Ici, on prépare un dossier d'entrée avec un fichier JSON de deux lignes, et on écrit le dossier provisoire dans le dossier de test. »

*lignes 102 à 106*

```python
vus = []

def traiter(lot, lot_id):
    vus.append(lot_id)
    streaming.ecrire_lot(lot, sortie, lot_id)
```

**À dire :** « Ici, notre foreachBatch note le batchId reçu, puis écrit le lot avec ecrire_lot. »

*lignes 108 à 111*

```python
def lancer_ecriture():
    (spark.readStream.schema("patient_id string, v long").json(str(entree))
     .writeStream.foreachBatch(traiter).option("checkpointLocation", str(chk / "ecriture"))
     .trigger(availableNow=True).start().awaitTermination())
```

**À dire :** « Ici, une requête lit le dossier d'entrée et s'arrête quand tout est traité, grâce à availableNow. »

*lignes 113 à 118*

```python
lus = []   # ce que voit une requête en aval qui lit la sortie comme source fichiers (requête « agregats »)

def lancer_lecture():
    (spark.readStream.schema("patient_id string, v long").parquet(str(sortie))
     .writeStream.foreachBatch(lambda lot, _: lus.extend(r.patient_id for r in lot.collect()))
     .option("checkpointLocation", str(chk / "lecture")).trigger(availableNow=True).start().awaitTermination())
```

**À dire :** « Ici, une deuxième requête lit la sortie comme source fichiers, comme notre requête d'agrégation, et garde tout ce qu'elle voit. »

*lignes 120 à 121*

```python
lancer_ecriture()
lancer_lecture()
```

**À dire :** « Ici, on lance une première fois l'écriture, puis la lecture. »

*lignes 122 à 124*

```python
# panne simulée entre l'écriture du lot et son commit : le lot 0 sera rejoué au redémarrage
for f in (chk / "ecriture" / "commits").glob("*0*"):
    f.unlink()
```

**À dire :** « Ici, on simule une panne entre l'écriture du lot et son commit, en effaçant le commit du lot 0. »

*lignes 125 à 126*

```python
lancer_ecriture()
lancer_lecture()
```

**À dire :** « Ici, on relance les deux requêtes : Spark rejoue le lot 0. »

*ligne 128*

```python
assert vus == [0, 0]                                        # le même lot a bien été rejoué
```

**À dire :** « Ici, on vérifie que le lot 0 a bien été traité deux fois. »

*lignes 129 à 130*

```python
assert [f.name for f in sortie.iterdir()] == ["lot_000000.parquet"]
assert sorted(r.patient_id for r in spark.read.parquet(str(sortie)).collect()) == ["p1", "p2"]
```

**À dire :** « Ici, il n'y a toujours qu'un fichier, avec les deux lignes, sans doublon. »

*ligne 131*

```python
assert sorted(lus) == ["p1", "p2"]                          # l'aval n'a rien relu en double
```

**À dire :** « Ici, la requête en aval n'a vu chaque ligne qu'une fois. »

*ligne 132*

```python
assert not (tmp_path / "_provisoire").exists() or not any((tmp_path / "_provisoire").iterdir())
```

**À dire :** « Ici, il ne reste rien dans le dossier provisoire. »

*lignes 135 à 139*

```python
def test_segmenteur_saute_un_lot_deja_ecrit(spark, tmp_path):
    from src.streaming import Segmenteur, fichier_lot
    tmp_path.joinpath("lot_000003.parquet").write_bytes(b"")
    seg = Segmenteur(spark, modele=None, seuil=0.5, sortie=tmp_path, voxels_dir=tmp_path / "voxels")
    lot = spark.createDataFrame([("p1",)], "patient_id string")
```

**À dire :** « Ici, on crée un faux fichier de résultat pour le lot 3, et un segmenteur sans modèle. »

*lignes 140 à 142*

```python
seg(lot, 3)   # le modèle (None) n'est jamais utilisé : rien n'est recalculé
assert seg.n_traitees == 1 and not (tmp_path / "voxels").exists()
assert fichier_lot(tmp_path, 3).name == "lot_000003.parquet"
```

**À dire :** « Ici, on rejoue le lot 3 : il est compté, mais rien n'est recalculé. Si le segmenteur avait essayé de segmenter, il aurait échoué, puisqu'il n'a pas de modèle. »


---

**À dire (transition) :** « Pour conclure : à partir d'IRM brutes, on a une table Spark contrôlée, des features sans fuite, un modèle évalué honnêtement, et une segmentation en continu surveillée. Les limites principales sont les petites lésions et les faux positifs. Merci, nous sommes prêts pour vos questions. »

