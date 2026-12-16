# Texte d'oral : Yosra (features, découpage, Spark ML)

Pour chaque bloc : la ligne de code, puis la phrase à dire. Ordre de passage : `features.py`, `modelisation.py`, puis les tests.

**À dire (ouverture) :** « Fayfa a montré que l'intensité n'est pas comparable d'un patient à l'autre et que la lésion ne fait que 2 % des blocs. Je présente comment on construit les features, comment on découpe les données sans fuite, et comment on entraîne et évalue les modèles. »


## `src/features.py`

**À dire (introduction) :** « Ce fichier sert à calculer 13 features par bloc, puis à découper les patients en train et test, et à rééquilibrer le train. »

*lignes 1 à 20*

```python
"""Étape 5 : features, découpage par patient et sous-échantillonnage du train.

Ordre des opérations (important) :
1. toutes les features sont calculées sur la grille complète de chaque patient, pour que
   chaque bloc ait bien tous ses voisins et son symétrique ;
2. découpage train / test par patient (stratifié sur le volume de lésion), plis de validation
   croisée attribués aux patients du train ;
3. sous-échantillonnage des blocs sains dans le train seulement ; le test garde la
   distribution réelle des classes.

Features :
- int_norm       : intensité normalisée par patient (z-score sur les blocs de cerveau)
- moy6, std6     : moyenne et écart-type des 6 voisins directs ; contraste6 = int_norm - moy6
- moy_r2         : moyenne des 12 voisins à distance 2 sur les trois axes ; contraste_r2
- n_voisins      : nombre de voisins directs présents (faible en bordure du cerveau)
- asym, asym_moy6: différence avec le bloc symétrique dans l'autre hémisphère
- pos_lateral, pos_ap, pos_is : position relative dans le cerveau
- frac_cerveau   : proportion de cerveau dans le bloc (bordures)

Usage : python -m src.features [--comparer-voisinage]
```

**À dire :** « Ici, on fixe l'ordre, qui est important : d'abord les features sur la grille complète de chaque patient, puis le découpage par patient, puis le sous-échantillonnage du train seulement. Si on sous-échantillonnait avant, des blocs perdraient des voisins qui existent dans la réalité. »

*ligne 40*

```python
log = config.get_logger("features")
```

**À dire :** « Ici, on récupère le logger. »

*lignes 42 à 45*

```python
COLONNES_FEATURES = [
    "int_norm", "moy6", "std6", "contraste6", "moy_r2", "contraste_r2", "n_voisins",
    "asym", "asym_moy6", "pos_lateral", "pos_ap", "pos_is", "frac_cerveau",
]
```

**À dire :** « Ici, on liste les 13 features dans un seul endroit ; la même liste sert au modèle. »

*lignes 46 à 47*

```python
AXES = ("x", "y", "z")
DECALAGES_6 = [(-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)]
```

**À dire :** « Ici, on nomme les trois axes et les six déplacements vers les voisins directs. »

*lignes 51 à 52*

```python
def est_cerveau(prefixe: str = "") -> F.Column:
    return (F.col(prefixe + "frac_cerveau") >= config.SEUIL_CERVEAU) & (F.col(prefixe + "intensite") > 0)
```

**À dire :** « Ici, un bloc est du cerveau s'il en contient au moins la moitié et si son intensité est positive. »

*lignes 55 à 56*

```python
def normaliser(voxels: DataFrame) -> DataFrame:
    """z-score par patient. Les statistiques (une ligne par patient) sont jointes en broadcast."""
```

**À dire :** « Cette fonction normalise l'intensité par patient, avec un z-score. »

*lignes 57 à 59*

```python
stats = (voxels.filter(est_cerveau())
         .groupBy("patient_id")
         .agg(F.avg("intensite").alias("mu"), F.stddev("intensite").alias("sigma")))
```

**À dire :** « Ici, on calcule la moyenne et l'écart-type de chaque patient, sur ses blocs de cerveau. C'est un groupBy, donc un shuffle, mais le résultat ne fait que 40 lignes. »

*lignes 60 à 62*

```python
return (voxels.join(F.broadcast(stats), "patient_id")
        .withColumn("int_norm", ((F.col("intensite") - F.col("mu")) / F.col("sigma")).cast("float"))
        .drop("mu", "sigma"))
```

**À dire :** « Ici, on joint ces 40 lignes en broadcast, sans déplacer la grande table, et on calcule le z-score. On normalise par patient parce que l'intensité médiane varie d'un facteur 58 entre patients. On n'utilise que le patient lui-même, jamais le label : pas de fuite. »

*lignes 66 à 75*

```python
def voisinage_fenetres(df: DataFrame, col: str = "int_norm", rayon2: bool = True) -> DataFrame:
    """Voisins avec trois fenêtres (une par axe), centrées sur le bloc.

    - rangeBetween porte sur la valeur de la coordonnée (et non sur le rang de la ligne) :
      un bloc absent (hors cerveau) n'est jamais remplacé par un bloc plus lointain ;
    - somme des 6 voisins = somme des trois fenêtres [-1, 1] - 3 x valeur du bloc ;
    - toutes les fenêtres sont posées dans un seul select : Spark regroupe alors les
      expressions de même partitionnement dans un seul opérateur Window (3 shuffles au lieu
      de 6 quand elles sont ajoutées par des withColumn successifs, voir explain()).
    """
```

**À dire :** « Cette fonction calcule les voisins avec des fenêtres Spark, une par axe. On utilise rangeBetween, qui porte sur la valeur de la coordonnée : un bloc absent n'est jamais remplacé par un bloc plus loin. Et on met toutes les fenêtres dans un seul select, ce qui donne 3 shuffles au lieu de 6. »

*lignes 76 à 78*

```python
v = F.col(col)
rayons = (1, 2) if rayon2 else (1,)
exprs = []
```

**À dire :** « Ici, on prend la colonne à moyenner, les rayons 1 et 2, et une liste d'expressions vide. »

*lignes 79 à 81*

```python
for axe in AXES:
    autres = [a for a in AXES if a != axe]
    base = Window.partitionBy("patient_id", *autres).orderBy(axe)
```

**À dire :** « Ici, pour l'axe x, on regroupe par patient et par y et z : ça forme une ligne de blocs le long de x, triée par x. »

*lignes 82 à 86*

```python
for r in rayons:
    w = base.rangeBetween(-r, r)
    exprs += [F.sum(v).over(w).alias(f"_s{r}{axe}"), F.count(v).over(w).alias(f"_n{r}{axe}")]
    if r == 1:
        exprs.append(F.sum(v * v).over(w).alias(f"_q1{axe}"))
```

**À dire :** « Ici, la fenêtre de rayon r prend les blocs de x moins r à x plus r. On calcule la somme et le nombre de valeurs, et pour le rayon 1, la somme des carrés pour l'écart-type. »

*ligne 87*

```python
out = df.select("*", *exprs)
```

**À dire :** « Ici, on pose toutes les fenêtres dans un seul select. Spark regroupe celles qui ont le même découpage, donc on a 3 opérateurs Window et 3 shuffles ; avec des withColumn successifs, on en avait 6. »

*lignes 89 à 90*

```python
def total(prefixe):   # somme sur les trois axes
    return sum(F.col(f"{prefixe}{a}") for a in AXES)
```

**À dire :** « Ici, une petite fonction additionne une mesure sur les trois axes. »

*lignes 92 à 94*

```python
out = (out.withColumn("n_voisins", (total("_n1") - 3).cast("int"))
          .withColumn("_s6", total("_s1") - 3 * v)
          .withColumn("_q6", total("_q1") - 3 * v * v))
```

**À dire :** « Ici, le bloc est compté une fois dans chaque axe, donc on enlève 3 fois sa valeur pour avoir la somme de ses 6 voisins, et 3 pour avoir leur nombre. »

*lignes 95 à 96*

```python
if rayon2:
    out = out.withColumn("_s12", total("_s2") - 3 * v).withColumn("_n12", total("_n2") - 3)
```

**À dire :** « Ici, même calcul pour les 12 voisins à distance 1 ou 2. »

*lignes 97 à 98*

```python
out = out.drop(*[f"_{k}{r}{a}" for k in "snq" for r in rayons for a in AXES])
return _finaliser_voisinage(out, col, rayon2)
```

**À dire :** « Ici, on supprime les colonnes intermédiaires et on calcule les moyennes et écarts-types. »

*lignes 101 à 104*

```python
def voisinage_explode(df: DataFrame, col: str = "int_norm", rayon2: bool = False) -> DataFrame:
    """Voisins par jointure : chaque bloc « envoie » sa valeur à ses voisins (explode),
    on agrège par coordonnée cible puis on joint le résultat à la table.
    Avec rayon2, chaque bloc émet 12 lignes (distances 1 et 2 sur chaque axe) au lieu de 6."""
```

**À dire :** « Cette fonction est une alternative qu'on a comparée : chaque bloc envoie sa valeur à ses voisins, on agrège par case d'arrivée, puis on joint. »

*lignes 105 à 109*

```python
distances = (1, 2) if rayon2 else (1,)
cibles = F.array(*[
    F.struct((F.col("x") + d * dx).alias("cx"), (F.col("y") + d * dy).alias("cy"),
             (F.col("z") + d * dz).alias("cz"), F.lit(d).alias("d"))
    for d in distances for dx, dy, dz in DECALAGES_6])
```

**À dire :** « Ici, chaque bloc fabrique la liste de ses 6, ou 12, cases voisines. »

*lignes 110 à 114*

```python
proche = F.col("c.d") == 1
aggs = [F.sum(F.when(proche, F.col("v"))).alias("_s6"), F.count(F.when(proche, F.col("v"))).alias("n_voisins"),
        F.sum(F.when(proche, F.col("v") * F.col("v"))).alias("_q6")]
if rayon2:
    aggs += [F.sum("v").alias("_s12"), F.count("v").alias("_n12")]
```

**À dire :** « Ici, on prépare les agrégats : somme, nombre et somme des carrés pour les voisins à distance 1, et somme et nombre pour la distance 2. »

*lignes 115 à 117*

```python
recus = (df.select("patient_id", F.explode(cibles).alias("c"), F.col(col).alias("v"))
         .groupBy("patient_id", F.col("c.cx").alias("x"), F.col("c.cy").alias("y"), F.col("c.cz").alias("z"))
         .agg(*aggs))
```

**À dire :** « Ici, explode crée une ligne par voisin, puis on groupe par case d'arrivée. Avec 12 voisins, ça fait environ 95 millions de lignes à échanger sur 40 patients. »

*lignes 118 à 119*

```python
out = (df.join(recus, ["patient_id", "x", "y", "z"], "left")
         .withColumn("n_voisins", F.coalesce("n_voisins", F.lit(0)).cast("int")))
```

**À dire :** « Ici, on joint le résultat à la table, et un bloc sans voisin reçoit 0. »

*lignes 120 à 122*

```python
if rayon2:
    out = out.withColumn("_n12", F.coalesce("_n12", F.lit(0)))
return _finaliser_voisinage(out, col, rayon2)
```

**À dire :** « Ici, on complète le compte des 12 voisins et on finalise. »

*lignes 125 à 126*

```python
def voisinage_six_jointures(df: DataFrame, col: str = "int_norm") -> DataFrame:
    """6 voisins par six jointures gauches successives sur les coordonnées décalées."""
```

**À dire :** « Cette fonction est la deuxième alternative : six jointures, une par voisin. »

*lignes 127 à 128*

```python
out = df
base = df.select("patient_id", "x", "y", "z", F.col(col).alias("_v"))
```

**À dire :** « Ici, on garde seulement les coordonnées et la valeur pour les jointures. »

*lignes 129 à 132*

```python
for i, (dx, dy, dz) in enumerate(DECALAGES_6):
    voisin = base.select("patient_id", (F.col("x") - dx).alias("x"), (F.col("y") - dy).alias("y"),
                         (F.col("z") - dz).alias("z"), F.col("_v").alias(f"_v{i}"))
    out = out.join(voisin, ["patient_id", "x", "y", "z"], "left")
```

**À dire :** « Ici, pour chaque déplacement, on décale les coordonnées et on joint. C'est la méthode la plus lente : 7 shuffles, 13,5 secondes contre 7 pour les fenêtres sur 10 patients. »

*lignes 133 à 137*

```python
vals = [F.col(f"_v{i}") for i in range(6)]
out = (out.withColumn("n_voisins", sum(F.when(v.isNotNull(), 1).otherwise(0) for v in vals).cast("int"))
          .withColumn("_s6", sum(F.coalesce(v, F.lit(0.0)) for v in vals))
          .withColumn("_q6", sum(F.coalesce(v * v, F.lit(0.0)) for v in vals))
          .drop(*[f"_v{i}" for i in range(6)]))
```

**À dire :** « Ici, on compte les voisins présents, et on fait la somme et la somme des carrés en remplaçant les absents par zéro. »

*ligne 138*

```python
return _finaliser_voisinage(out, col, rayon2=False)
```

**À dire :** « Ici, on finalise. Sur 40 patients, les fenêtres ont pris 28 secondes contre 60 pour explode, c'est pour ça qu'on les garde. »

*lignes 141 à 142*

```python
def _finaliser_voisinage(df: DataFrame, col: str, rayon2: bool) -> DataFrame:
    """Moyenne, écart-type et contraste ; un bloc sans voisin prend sa propre valeur."""
```

**À dire :** « Cette fonction calcule la moyenne, l'écart-type et le contraste à partir des sommes. »

*lignes 143 à 144*

```python
v = F.col(col)
n = F.col("n_voisins")
```

**À dire :** « Ici, on prend la valeur du bloc et le nombre de voisins. »

*ligne 145*

```python
moy = F.when(n > 0, F.col("_s6") / n).otherwise(v)
```

**À dire :** « Ici, la moyenne des voisins, ou la valeur du bloc s'il n'a aucun voisin, pour éviter une division par zéro. »

*ligne 146*

```python
var = F.when(n > 0, F.col("_q6") / n - moy * moy).otherwise(0.0)
```

**À dire :** « Ici, la variance est la moyenne des carrés moins le carré de la moyenne. »

*lignes 147 à 149*

```python
out = (df.withColumn("moy6", moy.cast("float"))
         .withColumn("std6", F.sqrt(F.greatest(var, F.lit(0.0))).cast("float"))
         .withColumn("contraste6", (v - F.col("moy6")).cast("float")))
```

**À dire :** « Ici, on calcule la moyenne, l'écart-type, en bloquant une variance très légèrement négative à cause des arrondis, et le contraste : le bloc est-il plus sombre que ses voisins ? »

*lignes 150 à 154*

```python
if rayon2:
    moy2 = F.when(F.col("_n12") > 0, F.col("_s12") / F.col("_n12")).otherwise(v)
    out = (out.withColumn("moy_r2", moy2.cast("float"))
              .withColumn("contraste_r2", (v - F.col("moy_r2")).cast("float"))
              .drop("_s12", "_n12"))
```

**À dire :** « Ici, même chose pour les 12 voisins à distance 2. »

*ligne 155*

```python
return out.drop("_s6", "_q6")
```

**À dire :** « Ici, on supprime les sommes intermédiaires. »

*lignes 159 à 162*

```python
def _coord(axe_col: str) -> F.Column:
    """Coordonnée de grille le long de l'axe dont l'indice (0, 1, 2) est dans la colonne axe_col."""
    a = F.col(axe_col)
    return F.when(a == 0, F.col("x")).when(a == 1, F.col("y")).otherwise(F.col("z"))
```

**À dire :** « Ici, on prend la coordonnée x, y ou z selon l'axe indiqué, parce que l'orientation dépend du centre. »

*lignes 165 à 166*

```python
def reperes_patients(df: DataFrame, patients: DataFrame) -> DataFrame:
    """Par patient : plan médian (centre du cerveau sur l'axe gauche-droite) et étendue sur chaque axe."""
```

**À dire :** « Cette fonction calcule, par patient, le plan médian du cerveau et son étendue sur chaque axe. »

*lignes 167 à 168*

```python
orient = patients.select("patient_id", "axe_lr", "axe_ap", "sens_ap", "axe_is", "sens_is")
cerveau = df.filter(est_cerveau()).join(F.broadcast(orient), "patient_id")
```

**À dire :** « Ici, on prend l'orientation de chaque patient et on la joint en broadcast aux blocs de cerveau. »

*lignes 169 à 173*

```python
return (cerveau.groupBy("patient_id", "axe_lr", "axe_ap", "sens_ap", "axe_is", "sens_is")
        .agg(F.avg(_coord("axe_lr")).alias("centre_lr"),
             F.min(_coord("axe_lr")).alias("min_lr"), F.max(_coord("axe_lr")).alias("max_lr"),
             F.min(_coord("axe_ap")).alias("min_ap"), F.max(_coord("axe_ap")).alias("max_ap"),
             F.min(_coord("axe_is")).alias("min_is"), F.max(_coord("axe_is")).alias("max_is")))
```

**À dire :** « Ici, le plan médian est la moyenne de la coordonnée gauche-droite, et on prend le minimum et le maximum sur chaque axe. Le résultat fait 40 lignes. »

*lignes 176 à 177*

```python
def ajouter_positions(df: DataFrame, reperes: DataFrame) -> DataFrame:
    """Positions relatives dans [0, 1] ; pos_lateral vaut 0 sur le plan médian et 1 au bord."""
```

**À dire :** « Cette fonction calcule la position relative de chaque bloc, entre 0 et 1. »

*lignes 178 à 180*

```python
def relative(axe: str, sens: str | None) -> F.Column:
    p = (_coord(f"axe_{axe}") - F.col(f"min_{axe}")) / F.greatest(F.col(f"max_{axe}") - F.col(f"min_{axe}"), F.lit(1))
    return F.when(F.col(sens) < 0, 1 - p).otherwise(p) if sens else p
```

**À dire :** « Ici, on ramène la coordonnée entre 0 et 1, et on l'inverse si l'axe va dans l'autre sens, pour que « avant » et « haut » aient le même sens pour tous les patients. »

*lignes 182 à 183*

```python
demi_largeur = F.greatest(F.col("centre_lr") - F.col("min_lr"), F.col("max_lr") - F.col("centre_lr"), F.lit(1.0))
lateral = F.abs(_coord("axe_lr") - F.col("centre_lr")) / demi_largeur
```

**À dire :** « Ici, la position latérale vaut 0 sur le plan médian et 1 au bord du cerveau. »

*lignes 184 à 187*

```python
return (df.join(F.broadcast(reperes), "patient_id")
          .withColumn("pos_lateral", F.least(lateral, F.lit(1.0)).cast("float"))
          .withColumn("pos_ap", relative("ap", "sens_ap").cast("float"))
          .withColumn("pos_is", relative("is", "sens_is").cast("float")))
```

**À dire :** « Ici, on joint les repères en broadcast et on ajoute les trois positions. »

*lignes 190 à 195*

```python
def ajouter_symetrie(df: DataFrame) -> DataFrame:
    """Différence avec le bloc symétrique par rapport au plan médian (même ligne, autre hémisphère).

    Le symétrique est obtenu par jointure sur les coordonnées miroir. S'il est absent
    (hors cerveau), l'asymétrie vaut 0.
    """
```

**À dire :** « Cette fonction calcule l'asymétrie : la différence avec le bloc symétrique dans l'autre hémisphère. Un AVC touche en général un seul côté. »

*lignes 196 à 197*

```python
lr = _coord("axe_lr")
miroir = F.round(2 * F.col("centre_lr") - lr).cast("int")
```

**À dire :** « Ici, la coordonnée miroir est deux fois le plan médian moins la coordonnée. »

*lignes 198 à 200*

```python
gauche = (df.withColumn("sx", F.when(F.col("axe_lr") == 0, miroir).otherwise(F.col("x")))
            .withColumn("sy", F.when(F.col("axe_lr") == 1, miroir).otherwise(F.col("y")))
            .withColumn("sz", F.when(F.col("axe_lr") == 2, miroir).otherwise(F.col("z"))))
```

**À dire :** « Ici, on remplace la coordonnée gauche-droite par son miroir, quel que soit l'axe. »

*lignes 201 à 202*

```python
droite = df.select(F.col("patient_id").alias("mp"), F.col("x").alias("mx"), F.col("y").alias("my"),
                   F.col("z").alias("mz"), F.col("int_norm").alias("int_sym"), F.col("moy6").alias("moy6_sym"))
```

**À dire :** « Ici, on prépare l'autre côté de la jointure, avec des noms de colonnes différents. »

*lignes 203 à 204*

```python
cle = ((F.col("patient_id") == F.col("mp")) & (F.col("sx") == F.col("mx"))
       & (F.col("sy") == F.col("my")) & (F.col("sz") == F.col("mz")))
```

**À dire :** « Ici, la clé de jointure : même patient et coordonnées miroir. »

*lignes 205 à 208*

```python
return (gauche.join(droite, cle, "left")
        .withColumn("asym", F.coalesce(F.col("int_norm") - F.col("int_sym"), F.lit(0.0)).cast("float"))
        .withColumn("asym_moy6", F.coalesce(F.col("moy6") - F.col("moy6_sym"), F.lit(0.0)).cast("float"))
        .drop("sx", "sy", "sz", "mp", "mx", "my", "mz", "int_sym", "moy6_sym"))
```

**À dire :** « Ici, on joint la table à elle-même, en jointure gauche, et on calcule l'asymétrie du bloc et de ses voisins, avec 0 si le symétrique est absent. C'est un SortMergeJoin, le seul du plan des features. Mesuré : asym moyen de -1,1 pour la lésion contre 0,02 pour le sain. »

*lignes 211 à 212*

```python
def calculer_voisinage(voxels: DataFrame) -> DataFrame:
    """Intensité normalisée et features de voisinage (les fenêtres), sur la grille complète."""
```

**À dire :** « Cette fonction calcule la partie coûteuse : l'intensité normalisée et les voisins, sur la grille complète. »

*ligne 213*

```python
df = normaliser(voxels)
```

**À dire :** « Ici, on normalise. »

*lignes 214 à 216*

```python
if config.VOISINAGE_METHODE == "explode":
    return voisinage_explode(df, rayon2=True)
return voisinage_fenetres(df, rayon2=True)
```

**À dire :** « Ici, on calcule les voisins, avec la méthode choisie dans la configuration : les fenêtres. »

*lignes 219 à 220*

```python
def completer_features(voisinage: DataFrame, patients: DataFrame) -> DataFrame:
    """Positions relatives et symétrie à partir du voisinage, puis les colonnes finales."""
```

**À dire :** « Cette fonction complète les features à partir des voisins : positions et symétrie. »

*lignes 221 à 222*

```python
reperes = reperes_patients(voisinage, patients)
df = ajouter_positions(voisinage, reperes)
```

**À dire :** « Ici, on calcule les repères et on ajoute les positions. »

*ligne 223*

```python
df = ajouter_symetrie(df)
```

**À dire :** « Ici, on ajoute la symétrie. »

*ligne 224*

```python
return df.select("patient_id", "x", "y", "z", *COLONNES_FEATURES, "label")
```

**À dire :** « Ici, on ne garde que les coordonnées, les 13 features et le label. »

*lignes 227 à 229*

```python
def construire_features(voxels: DataFrame, patients: DataFrame) -> DataFrame:
    """Toutes les features, calculées sur la grille complète (avant tout sous-échantillonnage)."""
    return completer_features(calculer_voisinage(voxels), patients)
```

**À dire :** « Cette fonction enchaîne les deux, sans cache. On s'en sert pour le plan de comparaison et dans les tests. »

*lignes 232 à 240*

```python
@contextlib.contextmanager
def features_en_cache(voxels: DataFrame, patients: DataFrame):
    """Comme construire_features, avec le voisinage en cache pendant le bloc with.

    Les deux branches de la jointure de symétrie lisent le voisinage. Sans cache, Spark
    recalcule les 3 fenêtres dans chaque branche : 6 Window dans le plan exécuté, contre 3,
    calculées une seule fois, avec le cache. Mesuré sur les 40 patients (médiane de 3) :
    45,6 s sans cache, 36,6 s avec. Le cache est libéré à la sortie du bloc.
    """
```

**À dire :** « Cette fonction fait le même calcul, mais avec les voisins en cache pendant un bloc with. On a vérifié sur le plan exécuté que, sans cache, les deux côtés de la jointure de symétrie recalculaient chacun les 3 fenêtres. Avec le cache, sur les 40 patients, on passe de 45,6 à 36,6 secondes, pour le même résultat. »

*ligne 241*

```python
voisinage = calculer_voisinage(voxels).persist(StorageLevel.MEMORY_AND_DISK)
```

**À dire :** « Ici, on met les voisins en cache, en mémoire et sur disque si la mémoire manque. persist ne calcule rien : le cache se remplit à la première action. »

*lignes 242 à 243*

```python
try:
    yield completer_features(voisinage, patients)
```

**À dire :** « Ici, on rend les features complètes au bloc with. Les repères et les deux côtés de la symétrie lisent alors le cache. La même fonction sert en streaming : pas d'écart entre l'entraînement et la prédiction. »

*lignes 244 à 245*

```python
finally:
    voisinage.unpersist()
```

**À dire :** « Ici, à la sortie du bloc, même en cas d'erreur, on libère le cache, pour que rien ne s'accumule. »

*lignes 249 à 250*

```python
def classe_volume(vol_ml: float) -> int:
    return int(np.digitize(vol_ml, [1, 10, 50]))   # 0 : < 1 mL ... 3 : >= 50 mL
```

**À dire :** « Ici, on range un volume de lésion dans une classe : moins de 1 mL, 1 à 10, 10 à 50, et 50 ou plus. »

*lignes 253 à 258*

```python
def decouper_patients(patients: pd.DataFrame, part_test: float = config.PART_TEST,
                      n_folds: int = config.N_FOLDS, seed: int = config.SEED) -> pd.DataFrame:
    """Découpage train / test par patient, stratifié sur la classe de volume de lésion.

    Les patients du train reçoivent un pli (0..n_folds-1), lui aussi stratifié, pour une
    validation croisée qui ne mélange jamais les blocs d'un même patient entre deux plis.
```

**À dire :** « Cette fonction découpe les patients en train et test, en gardant les proportions de chaque classe de volume, et donne un pli à chaque patient du train. »

*ligne 260*

```python
rng = np.random.default_rng(seed)
```

**À dire :** « Ici, on crée le générateur aléatoire avec la graine 42. »

*ligne 261*

```python
d = patients[["patient_id", "vol_lesion_ml"]].sort_values("patient_id").reset_index(drop=True)
```

**À dire :** « Ici, on trie par identifiant, pour que le résultat ne dépende pas de l'ordre d'entrée. »

*lignes 262 à 263*

```python
d["classe"] = d["vol_lesion_ml"].map(classe_volume)
d["split"], d["fold"] = "train", -1
```

**À dire :** « Ici, on calcule la classe, et par défaut tout le monde est en train, sans pli. »

*ligne 264*

```python
rang_train = 0
```

**À dire :** « Ici, un compteur qui continue d'une classe à l'autre. »

*lignes 265 à 266*

```python
for _, groupe in d.groupby("classe"):
    idx = rng.permutation(groupe.index.to_numpy())
```

**À dire :** « Ici, pour chaque classe, on mélange les patients. »

*lignes 267 à 268*

```python
n_test = int(round(len(idx) * part_test))
d.loc[idx[:n_test], "split"] = "test"
```

**À dire :** « Ici, on met 30 % de la classe en test. »

*lignes 269 à 271*

```python
for i in idx[n_test:]:
    d.loc[i, "fold"] = rang_train % n_folds
    rang_train += 1
```

**À dire :** « Ici, les autres patients reçoivent les plis 0, 1, 2, 0, 1, 2… Le compteur continue entre les classes, donc chaque pli reçoit des patients de chaque classe. »

*ligne 272*

```python
return d[["patient_id", "classe", "split", "fold"]]
```

**À dire :** « Ici, on renvoie le découpage : 27 patients en train, avec 9 par pli, et 13 en test. »

*lignes 275 à 277*

```python
def sous_echantillonner(train: DataFrame, ratio: float = config.RATIO_SAIN_LESION,
                        seed: int = config.SEED) -> tuple[DataFrame, float]:
    """Garde tous les blocs de lésion et une fraction des blocs sains (ratio sains / lésion visé)."""
```

**À dire :** « Cette fonction garde tous les blocs de lésion et une partie seulement des blocs sains. »

*ligne 278*

```python
comptes = {r["label"]: r["count"] for r in train.groupBy("label").count().collect()}   # 2 lignes
```

**À dire :** « Ici, on compte les blocs par label : seulement 2 lignes reviennent. »

*ligne 279*

```python
fraction = min(1.0, ratio * comptes.get(1, 0) / max(comptes.get(0, 1), 1))
```

**À dire :** « Ici, on calcule la part de blocs sains à garder pour avoir 3 sains pour 1 lésion. On obtient 6,9 %. »

*ligne 280*

```python
return train.sampleBy("label", fractions={0: fraction, 1: 1.0}, seed=seed), fraction
```

**À dire :** « Ici, sampleBy tire chaque bloc au hasard avec la bonne probabilité selon son label. On passe de 5,2 millions à 471 000 blocs, avec 25 % de lésion. »

*lignes 284 à 288*

```python
def plan_physique(df: DataFrame) -> str:
    tampon = io.StringIO()
    with contextlib.redirect_stdout(tampon):
        df.explain(mode="formatted")
    return tampon.getvalue()
```

**À dire :** « Ici, on récupère le texte du plan physique de Spark, pour le garder dans un fichier. »

*lignes 291 à 292*

```python
def _sans_sous_plans_caches(arbre: str) -> str:
    """Retire de l'arbre les sous-plans affichés sous un InMemoryTableScan (calcul déjà en cache)."""
```

**À dire :** « Cette fonction retire du plan les parties déjà en cache, qu'on ne veut pas compter. »

*lignes 293 à 295*

```python
def indentation(ligne):
    m = re.search(r"[A-Za-z*]", ligne)
    return m.start() if m else 0
```

**À dire :** « Ici, on mesure l'indentation d'une ligne du plan. »

*ligne 296*

```python
gardees, seuil = [], None
```

**À dire :** « Ici, on prépare les lignes gardées. »

*lignes 297 à 305*

```python
for ligne in arbre.splitlines():
    if seuil is not None:
        if indentation(ligne) > seuil:
            continue
        seuil = None
    gardees.append(ligne)
    if "InMemoryTableScan" in ligne:
        seuil = indentation(ligne)
return "\n".join(gardees)
```

**À dire :** « Ici, quand on trouve une lecture du cache, on saute toutes les lignes plus indentées en dessous. »

*lignes 308 à 309*

```python
def compter_operateurs(plan: str) -> dict:
    """Nombre d'opérateurs dans l'arbre du plan formaté (hors sous-plans mis en cache)."""
```

**À dire :** « Cette fonction compte les opérateurs du plan : shuffles, tris, fenêtres, jointures. »

*ligne 310*

```python
arbre = plan.split("\n\n")[0]   # le plan formaté commence par l'arbre, puis le détail des nœuds
```

**À dire :** « Ici, on garde seulement l'arbre, sans le détail des nœuds. »

*lignes 311 à 312*

```python
if "== Final Plan ==" in arbre:     # après exécution, AQE affiche le plan final puis le plan initial
    arbre = arbre.split("== Final Plan ==")[1].split("== Initial Plan ==")[0]
```

**À dire :** « Ici, avec l'exécution adaptative, le plan montre le plan final puis le plan initial : on ne compte que le final. C'était un bug qu'on a corrigé et testé. »

*lignes 313 à 314*

```python
arbre = _sans_sous_plans_caches(arbre)
def n(motif): return len(re.findall(motif, arbre))
```

**À dire :** « Ici, on enlève les parties en cache, et on prépare une fonction qui compte un motif. »

*lignes 315 à 317*

```python
return {"exchange": n(r"Exchange"), "sort": n(r"\bSort\b"), "window": n(r"\bWindow\b"),
        "sort_merge_join": n(r"SortMergeJoin"), "broadcast_join": n(r"BroadcastHashJoin"),
        "hash_aggregate": n(r"HashAggregate"), "generate": n(r"Generate")}
```

**À dire :** « Ici, on compte chaque type d'opérateur. »

*lignes 320 à 330*

```python
def comparer_voisinage(spark, base: DataFrame, dossier_plans: Path, repetitions: int = 3) -> pd.DataFrame:
    """Compare les méthodes de voisinage : opérateurs du plan, temps médian et résultat identique.

    - les méthodes sont exécutées à tour de rôle (A B C D, puis A B C D...) pour que le
      préchauffage de la JVM et le cache disque ne favorisent pas l'une d'elles ;
    - le DataFrame est reconstruit à chaque mesure et un GC est demandé à la JVM ensuite :
      les fichiers de shuffle d'une mesure peuvent alors être supprimés par Spark avant la
      suivante (avec les 5 DataFrames gardés en mémoire, le disque s'est rempli) ;
    - la variante la plus lourde (explode à 12 lignes par bloc, ~95 millions de lignes à
      échanger) n'est mesurée qu'une fois.
    """
```

**À dire :** « Cette fonction compare les méthodes de voisinage. On les exécute à tour de rôle, pour qu'aucune ne profite d'une machine plus chaude, et on reconstruit tout à chaque mesure, sinon les fichiers de shuffle s'accumulent : c'est ce qui avait rempli le disque. »

*ligne 331*

```python
dossier_plans.mkdir(parents=True, exist_ok=True)
```

**À dire :** « Ici, on crée le dossier des plans. »

*lignes 332 à 338*

```python
methodes = {   # nom -> (fonction, nombre de mesures)
    "fenetres, 6 voisins": (lambda d: voisinage_fenetres(d, rayon2=False), repetitions),
    "explode + jointure, 6 voisins": (lambda d: voisinage_explode(d, rayon2=False), repetitions),
    "6 jointures successives, 6 voisins": (voisinage_six_jointures, repetitions),
    "fenetres, 6 + 12 voisins": (lambda d: voisinage_fenetres(d, rayon2=True), repetitions),
    "explode + jointure, 6 + 12 voisins": (lambda d: voisinage_explode(d, rayon2=True), 1),
}
```

**À dire :** « Ici, on liste les 5 variantes ; la plus lourde n'est mesurée qu'une fois. »

*lignes 339 à 344*

```python
infos = {}
for nom, (fn, _) in methodes.items():
    plan = plan_physique(fn(base).select("moy6", "n_voisins"))
    fichier = dossier_plans / f"voisinage_{re.sub(r'[^a-z0-9]+', '_', nom).strip('_')}.txt"
    fichier.write_text(plan, encoding="utf-8")
    infos[nom] = {"operateurs": compter_operateurs(plan), "plan": fichier.name, "durees": []}
```

**À dire :** « Ici, pour chaque méthode, on écrit son plan dans un fichier et on compte ses opérateurs. »

*lignes 346 à 349*

```python
for rep in range(repetitions):
    for nom, (fn, n_mesures) in methodes.items():
        if rep >= n_mesures:
            continue
```

**À dire :** « Ici, on boucle sur les répétitions, et on saute la variante lourde après la première. »

*lignes 350 à 351*

```python
info = infos[nom]
debut = time.perf_counter()
```

**À dire :** « Ici, on démarre le chronomètre. »

*lignes 352 à 354*

```python
# l'agrégat force le calcul de toutes les lignes et sert de somme de contrôle
r = fn(base).agg(F.count("*").alias("n"), F.sum("n_voisins").alias("total_voisins"),
                 F.round(F.sum("moy6"), 1).alias("somme_moy6")).first()
```

**À dire :** « Ici, une agrégation force le calcul de toutes les lignes et sert de somme de contrôle : les 5 méthodes donnent exactement les mêmes sommes. »

*lignes 355 à 357*

```python
info["durees"].append(time.perf_counter() - debut)
info["controle"] = r.asDict()
log.info("Mesure %d, %s : %.1f s", rep + 1, nom, info["durees"][-1])
```

**À dire :** « Ici, on garde la durée et le contrôle, et on les note. »

*ligne 358*

```python
spark.sparkContext._jvm.System.gc()   # laisse le ContextCleaner supprimer les shuffles
```

**À dire :** « Ici, on demande un passage du ramasse-miettes Java, pour que Spark supprime les vieux fichiers de shuffle. »

*lignes 360 à 365*

```python
lignes = []
for nom, info in infos.items():
    lignes.append({"methode": nom, "duree_mediane_s": round(float(np.median(info["durees"])), 1),
                   "durees_s": " / ".join(f"{d:.1f}" for d in info["durees"]),
                   **info["operateurs"], **info["controle"], "plan": info["plan"]})
return pd.DataFrame(lignes)
```

**À dire :** « Ici, on construit le tableau : durée médiane, opérateurs, contrôle et nom du plan. »

*lignes 369 à 377*

```python
def main() -> None:
    parser = argparse.ArgumentParser(description="Features, découpage par patient, sous-échantillonnage")
    parser.add_argument("--comparer-voisinage", action="store_true",
                        help="compare les trois méthodes de calcul des voisins (plans et temps)")
    parser.add_argument("--comparaison-seule", action="store_true",
                        help="avec --comparer-voisinage : s'arrêter après la comparaison")
    parser.add_argument("--repetitions", type=int, default=3, help="mesures par méthode dans la comparaison")
    parser.add_argument("--limite", type=int, default=None, help="ne garder que les N premiers patients (essai)")
    args = parser.parse_args()
```

**À dire :** « Ici, on déclare les options : comparer les méthodes, s'arrêter après la comparaison, le nombre de répétitions et une limite de patients. »

*lignes 379 à 381*

```python
spark = config.get_spark()
voxels = spark.read.parquet(str(config.VOXELS_DIR))
patients = spark.read.parquet(str(config.PATIENTS_DIR))
```

**À dire :** « Ici, on démarre Spark et on lit la table de voxels et la table des patients. »

*lignes 382 à 386*

```python
if args.limite:
    ids = [r.patient_id for r in patients.select("patient_id").orderBy("patient_id").limit(args.limite).collect()]
    voxels = voxels.filter(F.col("patient_id").isin(ids))
    patients = patients.filter(F.col("patient_id").isin(ids))
    log.info("Essai limité à %d patients : %s", len(ids), ids)
```

**À dire :** « Ici, avec une limite, on ne garde que les premiers patients, pour un essai rapide. »

*lignes 388 à 391*

```python
if args.comparer_voisinage:
    # base commune mise en cache : on ne compare que le calcul du voisinage
    base = normaliser(voxels).select("patient_id", "x", "y", "z", "int_norm").cache()
    log.info("Base de comparaison : %d blocs (mise en cache)", base.count())
```

**À dire :** « Ici, pour la comparaison, on met en cache la table normalisée : on ne compare que le calcul des voisins. »

*lignes 392 à 394*

```python
comp = comparer_voisinage(spark, base, config.REPORTS_DIR / "plans", args.repetitions)
comp.insert(1, "n_patients", patients.count())
comp.to_csv(config.REPORTS_DIR / "comparaison_voisinage.csv", index=False)
```

**À dire :** « Ici, on lance la comparaison et on l'écrit en CSV. »

*lignes 395 à 396*

```python
with pd.option_context("display.width", 220, "display.max_columns", 20):
    log.info("Comparaison des méthodes de voisinage :\n%s", comp.drop(columns="plan").to_string(index=False))
```

**À dire :** « Ici, on affiche le tableau de comparaison. »

*lignes 397 à 400*

```python
base.unpersist()
if args.comparaison_seule:
    config.stop_spark()
    return
```

**À dire :** « Ici, on libère le cache, et on s'arrête si on ne voulait que la comparaison. »

*lignes 402 à 405*

```python
# 1. features sur la grille complète, voisinage en cache (lu par les deux branches de la symétrie)
debut = time.perf_counter()
plans_dir = config.REPORTS_DIR / "plans"
plans_dir.mkdir(parents=True, exist_ok=True)
```

**À dire :** « Ici, on note l'heure de départ et on prépare le dossier des plans. »

*lignes 406 à 407*

```python
(plans_dir / "features_complet.txt").write_text(plan_physique(construire_features(voxels, patients)),
                                                encoding="utf-8")   # plan sans cache, pour comparaison
```

**À dire :** « Ici, on enregistre le plan sans cache, pour comparaison. explain ne lance aucun calcul. »

*lignes 408 à 410*

```python
complet_dir = config.FEATURES_DIR / "complet"
with features_en_cache(voxels, patients) as features:
    (plans_dir / "features_complet_cache.txt").write_text(plan_physique(features), encoding="utf-8")
```

**À dire :** « Ici, on ouvre le bloc avec les voisins en cache, et on enregistre le plan réellement utilisé. »

*ligne 411*

```python
features.write.mode("overwrite").partitionBy("patient_id").parquet(str(complet_dir))
```

**À dire :** « Ici, on écrit les features en Parquet, partitionné par patient. C'est l'action qui lance le calcul : 92,8 secondes avec le cache, écriture comprise, et entre 84 et 111 secondes avant. »

*ligne 412*

```python
log.info("Features calculées sur la grille complète en %.1f s : %s", time.perf_counter() - debut, complet_dir)
```

**À dire :** « Ici, on note la durée. À ce moment, le bloc est fermé et le cache est libéré. »

*ligne 413*

```python
features = spark.read.parquet(str(complet_dir))
```

**À dire :** « Ici, on relit le résultat. Spark repart du fichier et ne refait pas les fenêtres pour la suite. »

*lignes 415 à 417*

```python
nuls = features.select([F.sum((F.col(c).isNull() | F.isnan(c)).cast("int")).alias(c) for c in COLONNES_FEATURES]).first()
if any(nuls[c] for c in COLONNES_FEATURES):
    raise ValueError(f"Valeurs manquantes ou NaN dans les features : {nuls.asDict()}")
```

**À dire :** « Ici, on vérifie qu'il n'y a aucune valeur manquante ni NaN. isNull ne voit pas les NaN, donc on teste les deux. »

*lignes 419 à 421*

```python
# 2. découpage par patient
split = decouper_patients(patients.select("patient_id", "vol_lesion_ml").toPandas())   # 40 lignes
split.to_csv(config.DATA_DIR / "split_patients.csv", index=False)
```

**À dire :** « Ici, on découpe les 40 patients en pandas, ce n'est que 40 lignes, et on garde le résultat en CSV. »

*lignes 422 à 424*

```python
log.info("Découpage : %d patients en train (plis %s), %d en test",
         (split.split == "train").sum(), split[split.split == "train"].fold.value_counts().sort_index().tolist(),
         (split.split == "test").sum())
```

**À dire :** « Ici, on note le résultat : 27 en train avec des plis de 9, 13 en test. »

*lignes 425 à 426*

```python
split_sdf = F.broadcast(spark.createDataFrame(split[["patient_id", "split", "fold"]]))
avec_split = features.join(split_sdf, "patient_id")
```

**À dire :** « Ici, on passe le découpage en Spark et on le joint en broadcast aux features. »

*lignes 428 à 430*

```python
# 3. sous-échantillonnage du train uniquement
train_complet = avec_split.filter(F.col("split") == "train").drop("split")
test = avec_split.filter(F.col("split") == "test").drop("split", "fold")
```

**À dire :** « Ici, on sépare le train et le test. »

*ligne 431*

```python
train, fraction = sous_echantillonner(train_complet)
```

**À dire :** « Ici, on sous-échantillonne le train seulement. Le test garde sa vraie proportion, 1,55 % de lésion. »

*lignes 432 à 433*

```python
train.write.mode("overwrite").partitionBy("patient_id").parquet(str(config.FEATURES_DIR / "train"))
test.write.mode("overwrite").partitionBy("patient_id").parquet(str(config.FEATURES_DIR / "test"))
```

**À dire :** « Ici, on écrit le train et le test en Parquet, partitionnés par patient. »

*lignes 435 à 441*

```python
# bilan des classes avant et après
def bilan(df, nom):
    r = df.agg(F.count("*").alias("n"), F.sum("label").alias("n_lesion"),
               F.countDistinct("patient_id").alias("n_patients")).first()
    n_lesion = r["n_lesion"] or 0
    return {"jeu": nom, "patients": r["n_patients"], "blocs": r["n"], "blocs_lesion": n_lesion,
            "pct_lesion": round(100 * n_lesion / r["n"], 2) if r["n"] else 0.0}
```

**À dire :** « Ici, une petite fonction compte les patients, les blocs et les blocs de lésion d'un jeu. »

*lignes 442 à 443*

```python
train = spark.read.parquet(str(config.FEATURES_DIR / "train"))
test = spark.read.parquet(str(config.FEATURES_DIR / "test"))
```

**À dire :** « Ici, on relit les deux tables écrites. »

*lignes 444 à 446*

```python
bilans = pd.DataFrame([bilan(train_complet, "train avant sous-échantillonnage"),
                       bilan(train, "train après sous-échantillonnage"), bilan(test, "test (non modifié)")])
bilans.to_csv(config.REPORTS_DIR / "bilan_split.csv", index=False)
```

**À dire :** « Ici, on fait le bilan avant et après sous-échantillonnage, et pour le test, et on l'écrit en CSV. »

*lignes 447 à 450*

```python
# la fraction sert à l'étape 6 pour corriger les probabilités du sous-échantillonnage
(config.FEATURES_DIR / "echantillonnage.json").write_text(json.dumps(
    {"fraction_sains_train": fraction, "ratio_sain_lesion": config.RATIO_SAIN_LESION, "seed": config.SEED},
    indent=2), encoding="utf-8")
```

**À dire :** « Ici, on enregistre la part de sains gardée : elle sert à corriger le seuil à l'étape suivante. »

*lignes 451 à 452*

```python
log.info("Fraction de blocs sains gardée dans le train : %.4f", fraction)
log.info("Bilan des jeux :\n%s", bilans.to_string(index=False))
```

**À dire :** « Ici, on note la fraction et le bilan. »

*lignes 454 à 456*

```python
# moyenne de chaque feature par classe (sur le test : distribution réelle)
moyennes = (test.groupBy("label").agg(*[F.round(F.avg(c), 3).alias(c) for c in COLONNES_FEATURES])
            .orderBy("label").toPandas().set_index("label").T)
```

**À dire :** « Ici, on calcule la moyenne de chaque feature pour le sain et la lésion, sur le test. »

*lignes 457 à 459*

```python
moyennes.columns = ["sain", "lesion"]
moyennes.to_csv(config.REPORTS_DIR / "features_par_classe.csv")
log.info("Moyenne des features par classe (test) :\n%s", moyennes.to_string())
```

**À dire :** « Ici, on l'écrit en CSV. On y voit que la lésion est plus sombre et asymétrique. »

*ligne 460*

```python
config.stop_spark()
```

**À dire :** « Ici, on arrête Spark. »

*lignes 463 à 464*

```python
if __name__ == "__main__":
    config.lancer(main)
```

**À dire :** « Ici, on lance le script par config.lancer. »

**À dire (fin du fichier) :** « À la fin de ce fichier, on a trois tables : les features de tous les blocs, le train rééquilibré et le test non modifié. »


## `src/modelisation.py`

**À dire (introduction) :** « Ce fichier sert à entraîner et comparer trois modèles Spark ML, à régler le seuil de décision sans toucher au test, et à sauvegarder le meilleur modèle. »

*lignes 1 à 19*

```python
"""Étape 6 : Spark ML. Comparaison LogisticRegression, RandomForest et GBT.

- Pipeline : Ecreteur (Transformer personnalisé) -> VectorAssembler -> StandardScaler -> classifieur
- CrossValidator + ParamGridBuilder ; les plis sont attribués par patient (foldCol), jamais par bloc
- le meilleur modèle est choisi sur la métrique de validation croisée, pas sur le test
- test : patients jamais vus, distribution réelle des classes (non sous-échantillonnée)
- métriques : Dice (global et moyen par patient), précision, rappel, F1, AUC ROC et AUC PR

Seuil de décision : le train a été rééquilibré en ne gardant qu'une fraction f des blocs sains.
Les probabilités sont donc gonflées pour la classe lésion. Trois seuils sont évalués :
- "0.5"     : seuil naïf ;
- "corrige" : 1 / (1 + f), qui revient à appliquer 0,5 à la probabilité recalée sur la vraie
              proportion de classes (les cotes du modèle valent celles des vraies classes divisées par f) ;
- "hors_pli": seuil qui maximise le Dice sur des prédictions hors pli. Pour chaque pli k, le modèle
              (meilleurs hyperparamètres) est entraîné sur les autres plis rééquilibrés et prédit TOUS les
              blocs des patients du pli k (distribution réelle). Le test n'intervient jamais dans ce choix.
C'est le seuil "hors_pli" qui est sauvegardé avec le meilleur modèle.

Usage : python -m src.modelisation
```

**À dire :** « Ici, on résume la méthode : un pipeline, une validation croisée par patient, un choix sur la validation croisée, un test sur des patients jamais vus, et trois façons de choisir le seuil. »

*lignes 27 à 28*

```python
import matplotlib
matplotlib.use("Agg")
```

**À dire :** « Ici, on écrit les figures sans fenêtre. »

*ligne 49*

```python
log = config.get_logger("modelisation")
```

**À dire :** « Ici, on récupère le logger. »

*lignes 51 à 52*

```python
# features construites sur des z-scores : ce sont elles que l'on écrête
COLONNES_A_ECRETER = ["int_norm", "moy6", "std6", "contraste6", "moy_r2", "contraste_r2", "asym", "asym_moy6"]
```

**À dire :** « Ici, on liste les features issues de z-scores, qu'on va écrêter. »

*ligne 53*

```python
MODELE_DIR = config.MODELS_DIR / "meilleur_modele"
```

**À dire :** « Ici, le dossier où on sauvegarde le meilleur modèle. »

*lignes 57 à 63*

```python
class Ecreteur(Transformer, HasInputCols, DefaultParamsReadable, DefaultParamsWritable):
    """Borne les colonnes données dans [-borne, borne].

    Quelques blocs ont des z-scores extrêmes (vaisseaux, artefacts de bord) ; sans écrêtage
    ils pèsent beaucoup sur la régression logistique et sur la standardisation.
    Sauvegardé et rechargé avec le pipeline (DefaultParamsWritable / Readable).
    """
```

**À dire :** « Cette classe est notre Transformer personnalisé : elle borne des colonnes entre -5 et 5. Quelques blocs ont des valeurs extrêmes, sur des vaisseaux ou des bords, qui pèsent trop sur la régression logistique. »

*ligne 64*

```python
borne = Param(Params._dummy(), "borne", "valeur absolue maximale", typeConverter=TypeConverters.toFloat)
```

**À dire :** « Ici, on déclare le paramètre borne, comme le fait Spark ML pour ses propres paramètres. »

*lignes 66 à 70*

```python
@keyword_only
def __init__(self, inputCols=None, borne=5.0):
    super().__init__()
    self._setDefault(borne=5.0)
    self._set(**self._input_kwargs)
```

**À dire :** « Ici, le constructeur accepte les colonnes et la borne, 5 par défaut. »

*lignes 72 à 74*

```python
@keyword_only
def setParams(self, inputCols=None, borne=5.0):
    return self._set(**self._input_kwargs)
```

**À dire :** « Ici, on permet de changer les paramètres après la création. »

*lignes 76 à 77*

```python
def getBorne(self) -> float:
    return self.getOrDefault(self.borne)
```

**À dire :** « Ici, on lit la borne. »

*lignes 79 à 81*

```python
def _transform(self, df: DataFrame) -> DataFrame:
    b = F.lit(self.getBorne())
    return df.withColumns({c: F.greatest(-b, F.least(b, F.col(c))).cast("float") for c in self.getInputCols()})
```

**À dire :** « Ici, la transformation : chaque colonne est bornée avec greatest et least. Comme le Transformer est dans le pipeline, il est sauvegardé avec le modèle et s'applique tout seul en streaming. »

*ligne 85*

```python
MEMOIRE_ARBRES_MO = 64
```

**À dire :** « Ici, on limite à 64 Mo la mémoire des arbres par tâche. »

*lignes 88 à 89*

```python
def classifieurs() -> dict:
    """Classifieur et grille d'hyperparamètres de chaque modèle comparé."""
```

**À dire :** « Cette fonction définit les trois modèles et leurs grilles d'hyperparamètres. »

*lignes 90 à 91*

```python
seed = config.SEED
lr = LogisticRegression(featuresCol="features", labelCol="label", maxIter=100)
```

**À dire :** « Ici, la régression logistique, avec 100 itérations maximum. »

*lignes 92 à 95*

```python
# maxMemoryInMB : mémoire des histogrammes de coupure par tâche. Avec 256 Mo (défaut) et 8 tâches
# en parallèle, le tas de 2 Go du driver déborde (OutOfMemoryError mesuré sur RandomForest).
rf = RandomForestClassifier(featuresCol="features", labelCol="label", seed=seed, maxMemoryInMB=MEMOIRE_ARBRES_MO,
                            featureSubsetStrategy="sqrt", minInstancesPerNode=5, subsamplingRate=0.8)
```

**À dire :** « Ici, la forêt aléatoire. Avec 256 Mo par défaut et 8 tâches en parallèle, on a eu un OutOfMemoryError ; avec 64 Mo, plus d'erreur, sans augmenter la mémoire du driver. »

*lignes 96 à 97*

```python
gbt = GBTClassifier(featuresCol="features", labelCol="label", seed=seed, stepSize=0.1, subsamplingRate=0.8,
                    maxMemoryInMB=MEMOIRE_ARBRES_MO)
```

**À dire :** « Ici, le gradient boosting, avec la même limite de mémoire. »

*lignes 98 à 101*

```python
if config.GRILLE_MODELES == "reduite":   # essais rapides et tests
    grilles = {"lr": [(lr.regParam, [0.01]), (lr.elasticNetParam, [0.0])],
               "rf": [(rf.numTrees, [20]), (rf.maxDepth, [6])],
               "gbt": [(gbt.maxIter, [10]), (gbt.maxDepth, [4])]}
```

**À dire :** « Ici, une grille réduite, une valeur par paramètre, pour les essais rapides et les tests. »

*lignes 102 à 105*

```python
else:
    grilles = {"lr": [(lr.regParam, [0.001, 0.01, 0.1]), (lr.elasticNetParam, [0.0, 0.5])],
               "rf": [(rf.numTrees, [50, 100]), (rf.maxDepth, [8, 12])],
               "gbt": [(gbt.maxIter, [30, 60]), (gbt.maxDepth, [4, 6])]}
```

**À dire :** « Ici, la vraie grille : 6 combinaisons pour la régression, 4 pour la forêt, 4 pour le boosting. »

*lignes 106 à 112*

```python
res = {}
for nom, clf in [("lr", lr), ("rf", rf), ("gbt", gbt)]:
    builder = ParamGridBuilder()
    for param, valeurs in grilles[nom]:
        builder = builder.addGrid(param, valeurs)
    res[nom] = (clf, builder.build())
return res
```

**À dire :** « Ici, on construit la grille de chaque modèle avec ParamGridBuilder. »

*ligne 115*

```python
NOMS = {"lr": "LogisticRegression", "rf": "RandomForest", "gbt": "GBT"}
```

**À dire :** « Ici, les noms affichés des modèles. »

*lignes 118 à 124*

```python
def construire_pipeline(clf) -> Pipeline:
    return Pipeline(stages=[
        Ecreteur(inputCols=COLONNES_A_ECRETER, borne=5.0),
        VectorAssembler(inputCols=COLONNES_FEATURES, outputCol="features_brutes"),
        StandardScaler(inputCol="features_brutes", outputCol="features", withMean=True, withStd=True),
        clf,
    ])
```

**À dire :** « Ici, le pipeline : l'écrêtage, puis VectorAssembler qui met les 13 colonnes dans un vecteur, puis StandardScaler qui centre et réduit, puis le classifieur. Le scaler est nécessaire pour la régression logistique, et sans effet pour les arbres. »

*lignes 127 à 129*

```python
def evaluateur() -> BinaryClassificationEvaluator:
    # aire sous la courbe précision-rappel : plus informative que l'AUC ROC quand la lésion est rare
    return BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="rawPrediction", metricName="areaUnderPR")
```

**À dire :** « Ici, on évalue avec l'aire sous la courbe précision-rappel. Avec une classe rare, l'AUC ROC reste haute même avec beaucoup de faux positifs : 0,91 contre 0,36 pour notre forêt. »

*lignes 132 à 137*

```python
def entrainer(train: DataFrame, clf, grille, n_folds: int):
    """Validation croisée sur les plis par patient.

    Renvoie le meilleur modèle réentraîné sur tout le train, les métriques moyennes de chaque
    combinaison, la durée et la combinaison d'hyperparamètres retenue.
    """
```

**À dire :** « Cette fonction fait la validation croisée et renvoie le meilleur modèle réentraîné sur tout le train. »

*lignes 138 à 139*

```python
cv = CrossValidator(estimator=construire_pipeline(clf), estimatorParamMaps=grille, evaluator=evaluateur(),
                    numFolds=n_folds, foldCol="fold", seed=config.SEED, parallelism=1)
```

**À dire :** « Ici, le point clé : foldCol utilise nos plis par patient. Sans ça, Spark mélangerait les blocs d'un même patient entre entraînement et validation, et le score serait trop optimiste. Un seul modèle à la fois, à cause de la mémoire. »

*lignes 140 à 141*

```python
debut = time.perf_counter()
modele = cv.fit(train)
```

**À dire :** « Ici, on lance la validation croisée et on mesure sa durée : 14 minutes pour la forêt. »

*lignes 142 à 143*

```python
metriques = list(modele.avgMetrics)
carte = grille[int(np.argmax(metriques))]
```

**À dire :** « Ici, on récupère le score moyen de chaque combinaison et on trouve la meilleure. »

*ligne 144*

```python
return modele.bestModel, metriques, time.perf_counter() - debut, carte
```

**À dire :** « Ici, on renvoie le meilleur modèle, les scores, la durée et les paramètres retenus. »

*ligne 148*

```python
N_CLASSES_PROBA = 1000   # résolution de la recherche du seuil
```

**À dire :** « Ici, on cherche le seuil avec une précision de 1 sur 1 000. »

*lignes 151 à 152*

```python
def histogramme_probas(predictions: DataFrame, n_bins: int = N_CLASSES_PROBA) -> pd.DataFrame:
    """Comptes par (classe de probabilité, label), calculés dans Spark : au plus 2 x n_bins lignes."""
```

**À dire :** « Cette fonction compte les blocs par tranche de probabilité et par label, dans Spark. »

*lignes 153 à 155*

```python
p = avec_probabilite(predictions)
bin_ = F.least(F.floor(F.col("p_lesion") * n_bins), F.lit(n_bins - 1)).cast("int")
return p.groupBy(bin_.alias("bin"), "label").count().toPandas()
```

**À dire :** « Ici, on range chaque probabilité dans une des 1 000 tranches et on compte. Au plus 2 000 lignes reviennent au lieu de millions de probabilités. »

*lignes 158 à 163*

```python
def meilleur_seuil_dice(hist: pd.DataFrame, n_bins: int = N_CLASSES_PROBA) -> tuple[float, float]:
    """Seuil (borne basse d'une classe) qui maximise le Dice global, à partir de l'histogramme.

    Avec le seuil t = b / n_bins, un bloc est prédit lésion si sa classe est >= b :
    tp = lésions dans les classes >= b, fp = sains dans ces classes, fn = lésions en dessous.
    """
```

**À dire :** « Cette fonction trouve le seuil qui donne le meilleur Dice, à partir de ces comptes. »

*lignes 164 à 165*

```python
comptes = hist.pivot_table(index="bin", columns="label", values="count", aggfunc="sum", fill_value=0)
comptes = comptes.reindex(range(n_bins), fill_value=0)
```

**À dire :** « Ici, on met les comptes en tableau, une ligne par tranche. »

*lignes 166 à 167*

```python
pos = comptes[1].to_numpy() if 1 in comptes else np.zeros(n_bins)
neg = comptes[0].to_numpy() if 0 in comptes else np.zeros(n_bins)
```

**À dire :** « Ici, on sépare les comptes de lésion et de sain. »

*lignes 168 à 170*

```python
tp = pos[::-1].cumsum()[::-1]          # tp[b] = somme de pos[b:]
fp = neg[::-1].cumsum()[::-1]
fn = pos.sum() - tp
```

**À dire :** « Ici, avec des sommes cumulées depuis la fin, on obtient d'un coup les vrais positifs, faux positifs et faux négatifs pour les 1 000 seuils possibles. »

*lignes 171 à 172*

```python
denom = 2 * tp + fp + fn
dice = np.divide(2 * tp, denom, out=np.zeros(n_bins), where=denom > 0)
```

**À dire :** « Ici, on calcule le Dice pour chaque seuil. »

*lignes 173 à 174*

```python
# à Dice égal (classes vides entre deux seuils), on garde le seuil le plus haut : moins de faux positifs
b = int(n_bins - 1 - np.argmax(dice[::-1]))
```

**À dire :** « Ici, en cas d'égalité, on garde le seuil le plus haut, qui donne moins de faux positifs. »

*ligne 175*

```python
return b / n_bins, float(dice[b])
```

**À dire :** « Ici, on renvoie le seuil et son Dice. »

*lignes 178 à 179*

```python
def seuil_hors_pli(train_equilibre: DataFrame, train_complet: DataFrame, clf, carte, plis: list[int]):
    """Prédictions hors pli sur la distribution réelle, puis seuil qui maximise le Dice."""
```

**À dire :** « Cette fonction règle le seuil sur des prédictions hors pli, faites sur la vraie distribution des classes. »

*ligne 180*

```python
histos = []
```

**À dire :** « Ici, on va rassembler les comptes de chaque pli. »

*lignes 181 à 184*

```python
for k in plis:
    estimateur = construire_pipeline(clf.copy(carte))
    modele_k = estimateur.fit(train_equilibre.filter(F.col("fold") != k))
    histos.append(histogramme_probas(modele_k.transform(train_complet.filter(F.col("fold") == k))))
```

**À dire :** « Ici, pour chaque pli, on entraîne sur les deux autres plis rééquilibrés, et on prédit tous les blocs des patients du pli, sans sous-échantillonnage. Le test n'est jamais utilisé. »

*lignes 185 à 186*

```python
hist = pd.concat(histos).groupby(["bin", "label"], as_index=False)["count"].sum()
return meilleur_seuil_dice(hist)
```

**À dire :** « Ici, on additionne les comptes des trois plis et on cherche le meilleur seuil : 0,701 pour la forêt. »

*lignes 189 à 192*

```python
def params_choisis(pipeline_modele: PipelineModel, grille) -> dict:
    clf = pipeline_modele.stages[-1]
    noms = {p.name for carte in grille for p in carte}
    return {p.name: clf.getOrDefault(p) for p in clf.params if p.name in noms}
```

**À dire :** « Ici, on récupère les valeurs des hyperparamètres retenus. »

*lignes 196 à 198*

```python
def seuil_corrige(fraction_sains: float) -> float:
    """Seuil sur la probabilité du modèle équivalent à 0,5 sur la probabilité recalée."""
    return 1.0 / (1.0 + fraction_sains)
```

**À dire :** « Ici, le seuil corrigé du sous-échantillonnage, 1 sur 1 plus f, soit 0,935. Il suppose des probabilités bien calibrées ; pour la forêt, il donne un Dice de 0,26 contre 0,40 avec le seuil hors pli. »

*lignes 201 à 202*

```python
def avec_probabilite(predictions: DataFrame) -> DataFrame:
    return predictions.withColumn("p_lesion", vector_to_array("probability")[1])
```

**À dire :** « Ici, on extrait la probabilité de lésion du vecteur de probabilités. »

*ligne 205*

```python
def scores_seuil(tp: float, fp: float, fn: float, tn: float) -> dict:
```

**À dire :** « Cette fonction calcule les scores à partir des vrais et faux positifs et négatifs. »

*lignes 206 à 208*

```python
precision = tp / (tp + fp) if tp + fp else 0.0
rappel = tp / (tp + fn) if tp + fn else 0.0
f1 = 2 * precision * rappel / (precision + rappel) if precision + rappel else 0.0
```

**À dire :** « Ici, la précision, le rappel et le F1, avec zéro quand le dénominateur est nul. »

*ligne 209*

```python
dice = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 1.0
```

**À dire :** « Ici, le Dice, qui vaut 1 s'il n'y a rien à trouver et rien de prédit. Sur des blocs, le Dice est égal au F1. »

*lignes 210 à 211*

```python
return {"dice": dice, "precision": precision, "rappel": rappel, "f1": f1,
        "specificite": tn / (tn + fp) if tn + fp else 0.0}
```

**À dire :** « Ici, on renvoie aussi la spécificité. »

*lignes 214 à 219*

```python
def evaluer(predictions: DataFrame, seuils: dict[str, float]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Métriques globales et Dice par patient, pour chaque seuil (un seul passage par agrégation).

    Sur des blocs, le Dice global est égal au F1 de la classe lésion ; le Dice moyen par
    patient donne le même poids à chaque patient, quelle que soit la taille de sa lésion.
    """
```

**À dire :** « Cette fonction évalue sur le test, pour plusieurs seuils, en un seul passage. Le Dice global favorise les grosses lésions ; le Dice moyen par patient donne le même poids à chacun. »

*ligne 220*

```python
p = avec_probabilite(predictions).select("patient_id", "label", "p_lesion").cache()
```

**À dire :** « Ici, on garde le patient, le label et la probabilité, et on met en cache : la table sert trois fois. »

*lignes 221 à 226*

```python
aggs = []
for nom, s in seuils.items():
    pred = F.col("p_lesion") >= s
    vrai = F.col("label") == 1
    aggs += [F.sum((pred & vrai).cast("long")).alias(f"tp_{nom}"), F.sum((pred & ~vrai).cast("long")).alias(f"fp_{nom}"),
             F.sum((~pred & vrai).cast("long")).alias(f"fn_{nom}"), F.sum((~pred & ~vrai).cast("long")).alias(f"tn_{nom}")]
```

**À dire :** « Ici, pour chaque seuil, on prépare les sommes des vrais positifs, faux positifs, faux négatifs et vrais négatifs. »

*ligne 227*

```python
par_patient = p.groupBy("patient_id").agg(*aggs).toPandas()   # une ligne par patient de test
```

**À dire :** « Ici, un seul groupBy par patient calcule tout, pour tous les seuils : 13 lignes, une par patient de test. »

*lignes 229 à 232*

```python
auc_roc = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="p_lesion",
                                        metricName="areaUnderROC").evaluate(p)
auc_pr = BinaryClassificationEvaluator(labelCol="label", rawPredictionCol="p_lesion",
                                       metricName="areaUnderPR").evaluate(p)
```

**À dire :** « Ici, on calcule l'AUC ROC et l'AUC PR sur la probabilité. »

*ligne 233*

```python
p.unpersist()
```

**À dire :** « Ici, on libère le cache. »

*ligne 235*

```python
lignes, dices = [], []
```

**À dire :** « Ici, on prépare les résultats. »

*lignes 236 à 238*

```python
for nom, s in seuils.items():
    tot = {k: float(par_patient[f"{k}_{nom}"].sum()) for k in ("tp", "fp", "fn", "tn")}
    sc = scores_seuil(**tot)
```

**À dire :** « Ici, pour chaque seuil, on additionne les patients et on calcule les scores globaux. »

*lignes 239 à 240*

```python
dice_patients = par_patient.apply(
    lambda r: scores_seuil(*(float(r[f"{k}_{nom}"]) for k in ("tp", "fp", "fn", "tn")))["dice"], axis=1)
```

**À dire :** « Ici, on calcule aussi le Dice de chaque patient. »

*lignes 241 à 243*

```python
lignes.append({"seuil_nom": nom, "seuil": round(s, 4), **{k: round(v, 4) for k, v in sc.items()},
               "dice_moyen_patient": round(float(dice_patients.mean()), 4),
               "auc_roc": round(auc_roc, 4), "auc_pr": round(auc_pr, 4)})
```

**À dire :** « Ici, on range une ligne de résultats par seuil, avec le Dice moyen par patient et les AUC. »

*lignes 244 à 246*

```python
    dices.append(pd.DataFrame({"patient_id": par_patient["patient_id"], "seuil_nom": nom,
                               "dice": dice_patients.round(4)}))
return pd.DataFrame(lignes), pd.concat(dices, ignore_index=True)
```

**À dire :** « Ici, on garde le Dice de chaque patient pour le rapport. »

*lignes 249 à 250*

```python
def importances(pipeline_modele: PipelineModel) -> pd.Series:
    """Importance des features (arbres) ou valeur absolue des coefficients standardisés (LR)."""
```

**À dire :** « Cette fonction donne l'importance de chaque feature. »

*ligne 251*

```python
clf = pipeline_modele.stages[-1]
```

**À dire :** « Ici, on prend le classifieur, la dernière étape du pipeline. »

*lignes 252 à 256*

```python
if hasattr(clf, "featureImportances"):
    valeurs = clf.featureImportances.toArray()
else:
    valeurs = np.abs(clf.coefficients.toArray())
    valeurs = valeurs / valeurs.sum() if valeurs.sum() else valeurs
```

**À dire :** « Ici, pour les arbres, on prend leur importance ; pour la régression, la valeur absolue des coefficients, ramenée à une somme de 1. »

*ligne 257*

```python
return pd.Series(valeurs, index=COLONNES_FEATURES)
```

**À dire :** « Ici, on renvoie une valeur par feature. Pour la forêt, la plus importante est l'asymétrie des voisins, 0,30. »

*lignes 261 à 262*

```python
def fig_comparaison(resultats: pd.DataFrame, seuil_nom: str, chemin) -> None:
    d = resultats[resultats.seuil_nom == seuil_nom]
```

**À dire :** « Cette figure compare les trois modèles sur le test, pour un seuil donné. »

*lignes 263 à 264*

```python
metriques = ["dice", "dice_moyen_patient", "precision", "rappel", "auc_pr"]
etiquettes = ["Dice global", "Dice moyen\npar patient", "Précision", "Rappel", "AUC PR"]
```

**À dire :** « Ici, on choisit cinq mesures : Dice global, Dice moyen par patient, précision, rappel et AUC PR. »

*lignes 265 à 267*

```python
couleurs = [BLEU, ORANGE, AQUA]
fig, ax = plt.subplots(figsize=(9, 4.2))
largeur = 0.26
```

**À dire :** « Ici, on prépare les couleurs et la figure. »

*lignes 268 à 271*

```python
for i, (_, ligne) in enumerate(d.iterrows()):
    x = np.arange(len(metriques)) + (i - 1) * largeur
    barres = ax.bar(x, [ligne[m] for m in metriques], width=largeur - 0.03, color=couleurs[i], label=ligne["modele"])
    ax.bar_label(barres, fmt="%.2f", fontsize=7, color=TEXTE, padding=2)
```

**À dire :** « Ici, une barre par modèle et par mesure, avec sa valeur écrite au-dessus. »

*lignes 272 à 274*

```python
ax.set_xticks(np.arange(len(metriques)))
ax.set_xticklabels(etiquettes, color=TEXTE)
ax.set_ylim(0, 1.08)
```

**À dire :** « Ici, on écrit les noms des mesures sous les barres. »

*lignes 275 à 277*

```python
libelle = {"corrige": "corrigé du sous-échantillonnage", "0.5": "0,5",
           "hors_pli": "réglé hors pli, propre à chaque modèle"}.get(seuil_nom, seuil_nom)
ax.set_title(f"Comparaison des modèles sur les patients de test (seuil {libelle})", color=TEXTE, loc="left")
```

**À dire :** « Ici, on met le titre avec le nom du seuil. »

*lignes 278 à 282*

```python
style_axes(ax)
ax.legend(frameon=False, labelcolor=TEXTE, ncols=3, loc="upper right")
fig.tight_layout()
fig.savefig(chemin, dpi=150)
plt.close(fig)
```

**À dire :** « Ici, on applique le style, on met la légende et on enregistre. »

*lignes 285 à 286*

```python
def fig_importances(imp: pd.Series, nom_modele: str, chemin) -> None:
    imp = imp.sort_values()
```

**À dire :** « Cette figure montre l'importance des features, triées. »

*lignes 287 à 288*

```python
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.barh(imp.index, imp.values, color=BLEU, height=0.6)
```

**À dire :** « Ici, une barre horizontale par feature. »

*lignes 289 à 290*

```python
ax.set_xlabel("Importance relative", color=TEXTE)
ax.set_title(f"Importance des features ({nom_modele})", color=TEXTE, loc="left")
```

**À dire :** « Ici, les titres. »

*lignes 291 à 294*

```python
style_axes(ax)
ax.grid(axis="x", color="#e5e5e5")
ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", colors=TEXTE_2, labelcolor=TEXTE)
```

**À dire :** « Ici, une grille verticale, pas horizontale. »

*lignes 295 à 297*

```python
fig.tight_layout()
fig.savefig(chemin, dpi=150)
plt.close(fig)
```

**À dire :** « Ici, on enregistre. »

*ligne 301*

```python
REPRISE_DIR = config.MODELS_DIR / "reprise"   # point de reprise par modèle, supprimé en fin de passage
```

**À dire :** « Ici, le dossier des points de reprise, un par modèle, supprimé à la fin d'un passage complet. »

*lignes 304 à 305*

```python
def sauver_reprise(cle: str, signature: dict, res: pd.DataFrame, dice_p: pd.DataFrame, modele, bilan: dict) -> None:
    """Sauve un modèle terminé : un arrêt par la surveillance ne fait pas tout recommencer."""
```

**À dire :** « Cette fonction sauvegarde un modèle terminé, pour qu'un arrêt par la surveillance ne fasse pas tout recommencer. »

*lignes 306 à 307*

```python
dossier = REPRISE_DIR / cle
modele.write().overwrite().save(str(dossier / "modele"))
```

**À dire :** « Ici, on sauvegarde le modèle Spark. »

*lignes 308 à 309*

```python
res.to_csv(dossier / "resultats.csv", index=False)
dice_p.to_csv(dossier / "dice.csv", index=False)
```

**À dire :** « Ici, les résultats et le Dice par patient. »

*lignes 310 à 311*

```python
(dossier / "bilan.json").write_text(json.dumps({"signature": signature, "bilan": bilan}, default=str),
                                    encoding="utf-8")
```

**À dire :** « Ici, une signature et le bilan : grille, taille du train, plis et graine. »

*lignes 314 à 315*

```python
def charger_reprise(cle: str, signature: dict):
    """Résultats d'un modèle déjà traité avec les mêmes données et la même grille, sinon None."""
```

**À dire :** « Cette fonction recharge un modèle déjà traité, seulement si les données et la grille sont les mêmes. »

*lignes 316 à 318*

```python
dossier = REPRISE_DIR / cle
if not (dossier / "bilan.json").exists():
    return None
```

**À dire :** « Ici, s'il n'y a rien de sauvegardé, on renvoie None. »

*ligne 319*

```python
sauve = json.loads((dossier / "bilan.json").read_text(encoding="utf-8"))
```

**À dire :** « Ici, on lit la sauvegarde. »

*lignes 320 à 321*

```python
if sauve["signature"] != json.loads(json.dumps(signature, default=str)):
    return None
```

**À dire :** « Ici, si la signature est différente, on refait le calcul. »

*lignes 322 à 323*

```python
return (pd.read_csv(dossier / "resultats.csv"), pd.read_csv(dossier / "dice.csv"),
        PipelineModel.load(str(dossier / "modele")), sauve["bilan"])
```

**À dire :** « Ici, sinon, on renvoie les résultats et le modèle rechargé. Pendant la nuit, la surveillance a arrêté ce calcul plus de 30 fois, et la régression logistique n'a pas été refaite. »

*lignes 326 à 327*

```python
def main() -> None:
    spark = config.get_spark()
```

**À dire :** « Ici, le programme démarre Spark. »

*ligne 328*

```python
train = spark.read.parquet(str(config.FEATURES_DIR / "train")).withColumn("fold", F.col("fold").cast("int"))
```

**À dire :** « Ici, on lit le train et on convertit le pli en entier, comme l'exige foldCol. »

*ligne 329*

```python
test = spark.read.parquet(str(config.FEATURES_DIR / "test"))
```

**À dire :** « Ici, on lit le test. »

*lignes 330 à 331*

```python
echant = json.loads((config.FEATURES_DIR / "echantillonnage.json").read_text(encoding="utf-8"))
seuils = {"0.5": 0.5, "corrige": seuil_corrige(echant["fraction_sains_train"])}
```

**À dire :** « Ici, on lit la fraction de sains gardée et on prépare les seuils 0,5 et corrigé. »

*lignes 332 à 337*

```python
# patients du train avec TOUS leurs blocs (avant sous-échantillonnage), pour le seuil hors pli
split = pd.read_csv(config.DATA_DIR / "split_patients.csv")
plis_patients = spark.createDataFrame(split[split.split == "train"][["patient_id", "fold"]])
train_complet = (spark.read.parquet(str(config.FEATURES_DIR / "complet"))
                 .join(F.broadcast(plis_patients), "patient_id")
                 .withColumn("fold", F.col("fold").cast("int")))
```

**À dire :** « Ici, on reconstruit le train complet, sans sous-échantillonnage, avec le pli de chaque patient : il sert au seuil hors pli. »

*ligne 339*

```python
plis = sorted(r.fold for r in train.select("fold").distinct().collect())   # quelques valeurs
```

**À dire :** « Ici, on récupère la liste des plis : 0, 1 et 2. »

*lignes 340 à 341*

```python
if plis != list(range(len(plis))) or len(plis) < 2:
    raise ValueError(f"Plis de validation croisée inattendus : {plis}")
```

**À dire :** « Ici, on vérifie les plis, sinon on s'arrête. »

*lignes 342 à 343*

```python
train = train.persist()
n_train = train.count()
```

**À dire :** « Ici, on garde le train en mémoire et sur disque, parce que la validation croisée le relit des dizaines de fois. 471 152 blocs. »

*lignes 344 à 345*

```python
log.info("Train : %d blocs, %d plis par patient ; test : %d blocs ; seuil corrigé %.3f (f = %.4f) ; grille %s",
         n_train, len(plis), test.count(), seuils["corrige"], echant["fraction_sains_train"], config.GRILLE_MODELES)
```

**À dire :** « Ici, on note la taille du train et du test, et le seuil corrigé. »

*ligne 347*

```python
resultats, dices, modeles, bilan_cv = [], [], {}, []
```

**À dire :** « Ici, on prépare les résultats. »

*ligne 348*

```python
signature = {"grille": config.GRILLE_MODELES, "n_train": n_train, "plis": plis, "seed": config.SEED}
```

**À dire :** « Ici, la signature du point de reprise. »

*ligne 349*

```python
for cle, (clf, grille) in classifieurs().items():
```

**À dire :** « Ici, on boucle sur les trois modèles. »

*lignes 350 à 357*

```python
deja = charger_reprise(cle, signature)
if deja is not None:
    res, dice_p, modeles[cle], bilan = deja
    resultats.append(res)
    dices.append(dice_p)
    bilan_cv.append(bilan)
    log.info("%s déjà traité lors d'un passage interrompu : repris depuis %s", NOMS[cle], REPRISE_DIR)
    continue
```

**À dire :** « Ici, si le modèle a déjà été traité avec la même signature, on reprend ses résultats sans recalculer. »

*ligne 358*

```python
log.info("Validation croisée %s : %d combinaisons x %d plis", NOMS[cle], len(grille), len(plis))
```

**À dire :** « Ici, on note le début de la validation croisée. »

*ligne 359*

```python
modele, metriques_cv, duree, carte = entrainer(train, clf, grille, len(plis))
```

**À dire :** « Ici, on fait la validation croisée par patient. »

*lignes 360 à 362*

```python
choisis = params_choisis(modele, grille)
meilleure_cv = max(metriques_cv)
log.info("%s : AUC PR en validation %.4f, paramètres %s (%.0f s)", NOMS[cle], meilleure_cv, choisis, duree)
```

**À dire :** « Ici, on note le meilleur score de validation et les paramètres retenus. Pour la forêt : AUC PR 0,785, 100 arbres de profondeur 12. »

*lignes 363 à 366*

```python
debut = time.perf_counter()
s_hors_pli, dice_hors_pli = seuil_hors_pli(train, train_complet, clf, carte, plis)
log.info("%s : seuil hors pli %.3f (Dice hors pli %.4f, %.0f s)", NOMS[cle], s_hors_pli, dice_hors_pli,
         time.perf_counter() - debut)
```

**À dire :** « Ici, on règle le seuil hors pli et on note le temps : environ 8 minutes pour la forêt. »

*ligne 367*

```python
seuils_modele = {**seuils, "hors_pli": s_hors_pli}
```

**À dire :** « Ici, on ajoute ce seuil aux deux autres. »

*ligne 368*

```python
res, dice_p = evaluer(modele.transform(test), seuils_modele)
```

**À dire :** « Ici, on évalue le meilleur modèle sur le test, pour les trois seuils. »

*lignes 369 à 372*

```python
res.insert(0, "modele", NOMS[cle])
res["auc_pr_cv"] = round(meilleure_cv, 4)
res["dice_hors_pli"] = round(dice_hors_pli, 4)
res["duree_cv_s"] = round(duree, 1)
```

**À dire :** « Ici, on ajoute le nom du modèle, le score de validation, le Dice hors pli et la durée. »

*lignes 373 à 379*

```python
dice_p.insert(0, "modele", NOMS[cle])
resultats.append(res)
dices.append(dice_p)
modeles[cle] = modele
bilan_cv.append({"cle": cle, "auc_pr_cv": meilleure_cv, "params": choisis, "seuil": s_hors_pli,
                 "dice_hors_pli": dice_hors_pli})
sauver_reprise(cle, signature, res, dice_p, modele, bilan_cv[-1])
```

**À dire :** « Ici, on garde les résultats, le modèle et son bilan, et on sauvegarde le point de reprise. »

*ligne 380*

```python
train.unpersist()
```

**À dire :** « Ici, on libère le train. »

*lignes 382 à 385*

```python
resultats = pd.concat(resultats, ignore_index=True)
dices = pd.concat(dices, ignore_index=True)
with pd.option_context("display.width", 220, "display.max_columns", 30):
    log.info("Résultats sur les patients de test :\n%s", resultats.to_string(index=False))
```

**À dire :** « Ici, on rassemble et on affiche les résultats de test. »

*lignes 387 à 390*

```python
# meilleur modèle : choisi sur la validation croisée uniquement
meilleur = max(bilan_cv, key=lambda b: b["auc_pr_cv"])
cle = meilleur["cle"]
modeles[cle].write().overwrite().save(str(MODELE_DIR))
```

**À dire :** « Ici, le point clé : on choisit le meilleur modèle sur la validation croisée, pas sur le test, et on le sauvegarde. C'est la forêt, même si le boosting est un peu meilleur sur le test, 0,406 contre 0,402. Choisir avec le test, ce serait régler le modèle avec. »

*ligne 391*

```python
test_meilleur = resultats[(resultats.modele == NOMS[cle]) & (resultats.seuil_nom == "hors_pli")].iloc[0]
```

**À dire :** « Ici, on prend ses résultats de test avec le seuil hors pli. »

*lignes 392 à 398*

```python
meta = {"modele": NOMS[cle], "params": meilleur["params"], "auc_pr_cv": round(meilleur["auc_pr_cv"], 4),
        "seuil": meilleur["seuil"], "origine_seuil": "Dice maximal sur prédictions hors pli",
        "dice_hors_pli": round(meilleur["dice_hors_pli"], 4), "seuil_corrige": seuils["corrige"],
        "fraction_sains_train": echant["fraction_sains_train"], "features": COLONNES_FEATURES,
        "metriques_test": test_meilleur.drop("modele").to_dict()}
(config.MODELS_DIR / "meilleur_modele.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False, default=str),
                                                       encoding="utf-8")
```

**À dire :** « Ici, on écrit un fichier de description : modèle, paramètres, seuil 0,701, son origine, et les métriques. Le streaming lit le seuil dans ce fichier. »

*lignes 399 à 402*

```python
# contrôle : le modèle sauvegardé se recharge (Transformer personnalisé compris)
recharge = PipelineModel.load(str(MODELE_DIR))
log.info("Meilleur modèle (validation croisée) : %s, sauvegardé et rechargé (%d étapes) : %s",
         NOMS[cle], len(recharge.stages), MODELE_DIR)
```

**À dire :** « Ici, on recharge le modèle sauvegardé pour vérifier qu'il se relit, Transformer personnalisé compris. »

*lignes 404 à 406*

```python
config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
resultats.to_csv(config.REPORTS_DIR / "resultats_modeles.csv", index=False)
dices.to_csv(config.REPORTS_DIR / "dice_par_patient.csv", index=False)
```

**À dire :** « Ici, on écrit les résultats et le Dice par patient en CSV. »

*lignes 407 à 408*

```python
imp = pd.DataFrame({NOMS[k]: importances(m) for k, m in modeles.items()})
imp.to_csv(config.REPORTS_DIR / "importance_features.csv")
```

**À dire :** « Ici, on écrit l'importance des features des trois modèles. »

*lignes 409 à 411*

```python
fig_comparaison(resultats, "hors_pli", config.FIGURES_DIR / "06_comparaison_modeles.png")
fig_importances(imp[NOMS[cle]], NOMS[cle], config.FIGURES_DIR / "07_importance_features.png")
log.info("Résultats, Dice par patient et importances dans %s", config.REPORTS_DIR)
```

**À dire :** « Ici, on écrit les figures 6 et 7. »

*ligne 412*

```python
shutil.rmtree(REPRISE_DIR, ignore_errors=True)   # passage complet : plus besoin des points de reprise
```

**À dire :** « Ici, le passage est complet : on supprime les points de reprise. »

*ligne 413*

```python
config.stop_spark()
```

**À dire :** « Ici, on arrête Spark. »

*lignes 416 à 420*

```python
if __name__ == "__main__":
    # on passe par le module importé : sinon Ecreteur est sauvegardé sous « __main__.Ecreteur »
    # et le modèle ne se recharge pas depuis un autre script (streaming)
    from src import modelisation
    config.lancer(modelisation.main)
```

**À dire :** « Ici, on lance le programme par le module importé. Lancé autrement, le Transformer était sauvegardé sous le nom __main__.Ecreteur, et le streaming ne pouvait plus recharger le modèle. »

**À dire (fin du fichier) :** « Résultat : la forêt aléatoire, avec un Dice de 0,40 sur les patients de test, bon sur les grosses lésions et faible sur les petites. »


## `tests/test_features.py`

**À dire (introduction) :** « Ce fichier sert à tester les features, y compris le cache du voisinage. »

*ligne 1*

```python
"""Tests des features : voisinage (3 méthodes), symétrie, positions, cache du voisinage, découpage, sous-échantillonnage."""
```

**À dire :** « Ici, on liste ce qu'on teste : les voisins, la symétrie, les positions, le découpage et le sous-échantillonnage. »

*ligne 10*

```python
SCHEMA = "patient_id string, x int, y int, z int, int_norm float"
```

**À dire :** « Ici, le schéma des petites tables de test. »

*lignes 13 à 16*

```python
def _grille_trouee(seed=0, forme=(5, 4, 3), p_trou=0.25):
    rng = np.random.default_rng(seed)
    vals = rng.normal(size=forme).astype(np.float32)
    present = rng.uniform(size=forme) > p_trou
```

**À dire :** « Ici, on fabrique une petite grille de valeurs aléatoires avec des trous, comme des blocs hors cerveau. »

*lignes 17 à 19*

```python
lignes = [("p", int(i), int(j), int(k), float(vals[i, j, k]))
          for i, j, k in zip(*np.nonzero(present))]
return vals, present, lignes
```

**À dire :** « Ici, on garde seulement les cases présentes, sous forme de lignes. »

*lignes 22 à 24*

```python
def _voisins_numpy(vals, present, i, j, k, rayon):
    """Valeurs des voisins présents à distance 1..rayon le long de chaque axe."""
    res = []
```

**À dire :** « Cette fonction calcule les voisins directement en numpy, pour servir de référence. »

*lignes 25 à 31*

```python
for axe in range(3):
    for d in range(1, rayon + 1):
        for s in (-d, d):
            c = [i, j, k]
            c[axe] += s
            if all(0 <= c[a] < vals.shape[a] for a in range(3)) and present[tuple(c)]:
                res.append(vals[tuple(c)])
```

**À dire :** « Ici, pour chaque axe et chaque distance, on regarde les deux côtés et on garde le voisin s'il est dans la grille et présent. »

*ligne 32*

```python
return res
```

**À dire :** « Ici, on renvoie les valeurs trouvées. »

*lignes 35 à 36*

```python
@pytest.mark.parametrize("methode", ["fenetres", "explode", "six_jointures"])
def test_voisinage_identique_au_calcul_direct(spark, methode):
```

**À dire :** « Ici, le même test tourne pour les trois méthodes de voisinage. »

*lignes 37 à 38*

```python
vals, present, lignes = _grille_trouee()
df = spark.createDataFrame(lignes, SCHEMA)
```

**À dire :** « Ici, on crée la grille trouée dans Spark. »

*lignes 39 à 42*

```python
fn = {"fenetres": lambda d: features.voisinage_fenetres(d, rayon2=True),
      "explode": lambda d: features.voisinage_explode(d, rayon2=True),
      "six_jointures": features.voisinage_six_jointures}[methode]
res = fn(df).toPandas().set_index(["x", "y", "z"])
```

**À dire :** « Ici, on choisit la méthode et on calcule. »

*lignes 43 à 46*

```python
for i, j, k in zip(*np.nonzero(present)):
    v = _voisins_numpy(vals, present, i, j, k, 1)
    ligne = res.loc[(i, j, k)]
    assert ligne.n_voisins == len(v)
```

**À dire :** « Ici, pour chaque bloc, le nombre de voisins doit être celui calculé en numpy. »

*lignes 47 à 49*

```python
attendu = np.mean(v) if v else vals[i, j, k]
assert ligne.moy6 == pytest.approx(attendu, abs=1e-4)
assert ligne.std6 == pytest.approx(np.std(v) if v else 0.0, abs=1e-3)
```

**À dire :** « Ici, la moyenne et l'écart-type doivent être les mêmes qu'en numpy. »

*lignes 50 à 52*

```python
if methode != "six_jointures":
    v2 = _voisins_numpy(vals, present, i, j, k, 2)
    assert ligne.moy_r2 == pytest.approx(np.mean(v2) if v2 else vals[i, j, k], abs=1e-4)
```

**À dire :** « Ici, même chose pour les voisins à distance 2. »

*lignes 55 à 58*

```python
def test_plan_fenetres_trois_shuffles(spark):
    """Les fenêtres d'un même axe (rayons 1 et 2) partagent un seul opérateur Window."""
    _, _, lignes = _grille_trouee()
    df = spark.createDataFrame(lignes, SCHEMA)
```

**À dire :** « Ici, on construit les fenêtres sur la grille. »

*lignes 59 à 61*

```python
ops = features.compter_operateurs(features.plan_physique(features.voisinage_fenetres(df, rayon2=True)))
assert ops["window"] == 3
assert ops["exchange"] == 3
```

**À dire :** « Ici, on vérifie dans le plan qu'il y a 3 fenêtres et 3 shuffles, pas 6. »

*lignes 64 à 67*

```python
def test_voisinage_ne_traverse_pas_les_patients(spark):
    df = spark.createDataFrame([("a", 0, 0, 0, 1.0), ("b", 1, 0, 0, 5.0)], SCHEMA)
    res = features.voisinage_fenetres(df).toPandas()
    assert (res.n_voisins == 0).all()
```

**À dire :** « Ici, deux blocs collés mais de patients différents ne doivent pas être voisins. »

*lignes 70 à 71*

```python
def _patient_symetrique(spark, axcodes="RAS"):
    """Hémisphères identiques en miroir (axe x, centre 3.5), sauf une lésion sombre en x=1."""
```

**À dire :** « Ici, on fabrique un patient symétrique, avec une lésion sombre d'un seul côté. »

*lignes 72 à 77*

```python
lignes = []
for x in range(8):
    for y in range(3):
        for z in range(2):
            v = float(y + z) if (x, y, z) != (1, 1, 1) else -5.0
            lignes.append(("p", x, y, z, 1.0, 100.0, v, 0))
```

**À dire :** « Ici, toutes les valeurs sont symétriques, sauf le bloc lésion à -5. »

*lignes 78 à 79*

```python
voxels = spark.createDataFrame(lignes, "patient_id string, x int, y int, z int, frac_cerveau float, "
                                       "intensite float, int_norm float, label int")
```

**À dire :** « Ici, on en fait une table Spark. »

*lignes 80 à 83*

```python
o = orientation(axcodes)
patients = spark.createDataFrame([("p", o["axe_lr"], o["axe_ap"], o["sens_ap"], o["axe_is"], o["sens_is"])],
                                 "patient_id string, axe_lr int, axe_ap int, sens_ap int, axe_is int, sens_is int")
return voxels, patients
```

**À dire :** « Ici, on fabrique la table d'orientation du patient. »

*lignes 86 à 90*

```python
def test_asymetrie_signale_la_lesion_et_son_miroir(spark):
    voxels, patients = _patient_symetrique(spark)
    df = features.voisinage_fenetres(voxels)
    df = features.ajouter_positions(df, features.reperes_patients(df, patients))
    res = features.ajouter_symetrie(df).toPandas().set_index(["x", "y", "z"])
```

**À dire :** « Ici, on calcule les voisins, les positions puis la symétrie. »

*lignes 91 à 92*

```python
assert res.loc[(1, 1, 1), "asym"] == pytest.approx(-7.0)    # -5 face à 2 dans l'autre hémisphère
assert res.loc[(6, 1, 1), "asym"] == pytest.approx(7.0)     # le miroir voit l'écart inverse
```

**À dire :** « Ici, la lésion vaut -5 face à 2, donc -7, et son miroir voit +7. »

*lignes 93 à 94*

```python
autres = res.drop(index=[(1, 1, 1), (6, 1, 1)])
assert (autres["asym"].abs() < 1e-6).all()
```

**À dire :** « Ici, partout ailleurs, l'asymétrie vaut zéro. »

*lignes 97 à 100*

```python
def test_positions_relatives(spark):
    voxels, patients = _patient_symetrique(spark, axcodes="LPS")   # axe y orienté vers l'arrière
    df = features.voisinage_fenetres(voxels)
    res = features.ajouter_positions(df, features.reperes_patients(df, patients)).toPandas()
```

**À dire :** « Ici, on teste les positions avec une orientation où l'axe avant-arrière est inversé. »

*lignes 101 à 102*

```python
assert res.pos_lateral.min() == pytest.approx(0.5 / 3.5)
assert res.pos_lateral.max() == pytest.approx(1.0)
```

**À dire :** « Ici, la position latérale va bien jusqu'à 1 au bord. »

*lignes 103 à 105*

```python
# sens_ap = -1 : y = 0 est le plus antérieur, donc pos_ap = 1
assert res[res.y == 0].pos_ap.unique().tolist() == [1.0]
assert res[res.z == 1].pos_is.unique().tolist() == [1.0]
```

**À dire :** « Ici, l'inversion de l'axe est bien prise en compte. »

*lignes 108 à 112*

```python
def test_orientation():
    # LAS : l'axe 0 croît vers la gauche (sens -1 par rapport à R)
    assert orientation("LAS") == {"axe_lr": 0, "sens_lr": -1, "axe_ap": 1, "sens_ap": 1, "axe_is": 2, "sens_is": 1}
    assert orientation("ASL")["axe_lr"] == 2 and orientation("ASL")["sens_lr"] == -1
    assert orientation("RPI")["sens_ap"] == -1 and orientation("RPI")["sens_is"] == -1
```

**À dire :** « Ici, on vérifie la lecture de plusieurs orientations : LAS, ASL et RPI. »

*lignes 115 à 118*

```python
def test_decoupage_par_patient():
    rng = np.random.default_rng(0)
    patients = pd.DataFrame({"patient_id": [f"p{i:02d}" for i in range(40)],
                             "vol_lesion_ml": rng.lognormal(2, 1.5, 40)})
```

**À dire :** « Ici, on crée 40 faux patients avec des volumes de lésion variés. »

*lignes 119 à 122*

```python
a = features.decouper_patients(patients, 0.3, 3, seed=42)
b = features.decouper_patients(patients.sample(frac=1, random_state=1), 0.3, 3, seed=42)
# même résultat quel que soit l'ordre des lignes en entrée
pd.testing.assert_frame_equal(a.set_index("patient_id").sort_index(), b.set_index("patient_id").sort_index())
```

**À dire :** « Ici, en mélangeant l'ordre des lignes, le découpage doit être identique. »

*lignes 123 à 125*

```python
assert a.patient_id.is_unique
test = a[a.split == "test"]
assert 10 <= len(test) <= 14 and (test.fold == -1).all()
```

**À dire :** « Ici, chaque patient apparaît une fois, et il y a 10 à 14 patients en test, sans pli. »

*lignes 126 à 127*

```python
train = a[a.split == "train"]
assert set(train.fold) == {0, 1, 2}
```

**À dire :** « Ici, le train utilise les trois plis. »

*lignes 128 à 131*

```python
# chaque classe de volume est présente en test quand elle a au moins 2 patients
for classe, g in a.groupby("classe"):
    if len(g) >= 2:
        assert (g.split == "test").any()
```

**À dire :** « Ici, chaque classe de volume d'au moins 2 patients a un patient en test. »

*lignes 134 à 138*

```python
def test_sous_echantillonnage_garde_toutes_les_lesions(spark):
    lignes = [(i, 1 if i < 100 else 0) for i in range(5000)]
    df = spark.createDataFrame(lignes, "id int, label int")
    eq, fraction = features.sous_echantillonner(df, ratio=3.0, seed=1)
    comptes = {r["label"]: r["count"] for r in eq.groupBy("label").count().collect()}
```

**À dire :** « Ici, 100 lésions et 4 900 sains, avec un ratio de 3 sains pour 1. »

*lignes 139 à 141*

```python
assert comptes[1] == 100
assert fraction == pytest.approx(300 / 4900)
assert 200 < comptes[0] < 400
```

**À dire :** « Ici, toutes les lésions sont gardées, la fraction vaut 300 sur 4 900, et on garde environ 300 sains. »

*lignes 144 à 147*

```python
def test_features_en_cache_meme_resultat_et_fenetres_calculees_une_fois(spark):
    voxels, patients = _patient_symetrique(spark)
    voxels = voxels.withColumn("intensite", F.col("int_norm") + 10).drop("int_norm")
    cle = ["patient_id", "x", "y", "z"]
```

**À dire :** « Ce test vérifie le cache du voisinage. On part du petit patient symétrique, avec une intensité qui varie, pour que la normalisation ait un sens. »

*lignes 148 à 150*

```python
sans = features.construire_features(voxels, patients).toPandas().sort_values(cle).reset_index(drop=True)
assert features.compter_operateurs(features.plan_physique(features.construire_features(voxels, patients)))[
    "window"] == 6                                     # 3 fenêtres dans chaque branche de la symétrie
```

**À dire :** « Ici, on calcule les features sans cache, et on vérifie que le plan contient bien 6 Window : 3 dans chaque côté de la symétrie. »

*lignes 151 à 155*

```python
cache = spark._jsparkSession.sharedState().cacheManager()
with features.features_en_cache(voxels, patients) as df:
    plan = features.plan_physique(df)
    avec = df.toPandas().sort_values(cle).reset_index(drop=True)
    assert not cache.isEmpty()
```

**À dire :** « Ici, dans le bloc with, on calcule les mêmes features avec le cache, et on vérifie que le cache est rempli. »

*ligne 156*

```python
assert "InMemoryRelation" in plan and features.compter_operateurs(plan)["window"] == 0   # hors sous-plan en cache
```

**À dire :** « Ici, le plan lit le cache, et il n'y a plus aucune Window hors du sous-plan en cache. »

*ligne 157*

```python
pd.testing.assert_frame_equal(sans, avec)
```

**À dire :** « Ici, le résultat est exactement le même qu'en l'absence de cache. »

*ligne 158*

```python
assert cache.isEmpty()                                 # cache libéré à la sortie du bloc
```

**À dire :** « Ici, après le bloc with, le cache est bien libéré. »


## `tests/test_modelisation.py`

**À dire (introduction) :** « Ce fichier sert à tester la partie Spark ML. »

*ligne 1*

```python
"""Tests de l'étape 6 : Transformer personnalisé, métriques, seuil corrigé, validation croisée par patient."""
```

**À dire :** « Ici, on liste ce qu'on teste : le Transformer, les métriques, le seuil et la validation croisée par patient. »

*lignes 15 à 18*

```python
def test_ecreteur_borne_et_se_sauvegarde(spark, tmp_path):
    df = spark.createDataFrame([(-12.0, 3.0, 0.7), (8.0, -1.0, 0.2)], "a double, b double, c double")
    ecr = modelisation.Ecreteur(inputCols=["a", "b"], borne=5.0)
    res = ecr.transform(df).collect()
```

**À dire :** « Ici, on écrête deux colonnes sur trois. »

*lignes 19 à 21*

```python
assert [r.a for r in res] == [-5.0, 5.0]
assert [r.b for r in res] == [3.0, -1.0]
assert [r.c for r in res] == [0.7, 0.2]          # colonne non listée : inchangée
```

**À dire :** « Ici, -12 devient -5, 8 devient 5, et la colonne non listée ne change pas. »

*lignes 23 à 25*

```python
chemin = str(tmp_path / "pipeline")
PipelineModel(stages=[ecr]).write().overwrite().save(chemin)
recharge = PipelineModel.load(chemin)
```

**À dire :** « Ici, on sauvegarde un pipeline avec l'écrêteur et on le recharge. »

*lignes 26 à 28*

```python
etape = recharge.stages[0]
assert isinstance(etape, modelisation.Ecreteur)
assert etape.getBorne() == 5.0 and etape.getInputCols() == ["a", "b"]
```

**À dire :** « Ici, on vérifie que c'est bien notre classe, avec la même borne et les mêmes colonnes. »

*lignes 31 à 35*

```python
def test_seuil_corrige():
    # f = 1 : pas de sous-échantillonnage, seuil inchangé
    assert modelisation.seuil_corrige(1.0) == pytest.approx(0.5)
    # 7 % des sains gardés : cotes divisées par 0,07, seuil relevé
    assert modelisation.seuil_corrige(0.07) == pytest.approx(1 / 1.07)
```

**À dire :** « Ici, sans sous-échantillonnage, le seuil corrigé vaut 0,5 ; avec 7 % des sains gardés, il monte à 1 sur 1,07. »

*lignes 38 à 42*

```python
def test_scores_seuil():
    s = modelisation.scores_seuil(tp=8, fp=2, fn=8, tn=82)
    assert s["precision"] == pytest.approx(0.8)
    assert s["rappel"] == pytest.approx(0.5)
    assert s["dice"] == pytest.approx(16 / 26)
```

**À dire :** « Ici, on vérifie précision, rappel et Dice sur un exemple calculé à la main. »

*lignes 43 à 44*

```python
assert s["dice"] == pytest.approx(s["f1"])      # Dice = F1 de la classe lésion
assert modelisation.scores_seuil(0, 0, 0, 10)["dice"] == 1.0   # rien à trouver, rien prédit
```

**À dire :** « Ici, le Dice est égal au F1, et vaut 1 s'il n'y a rien à trouver. »

*lignes 47 à 51*

```python
def test_evaluer_global_et_par_patient(spark):
    lignes = [  # patient, label, probabilité de lésion
        ("a", 1, 0.9), ("a", 1, 0.6), ("a", 0, 0.7), ("a", 0, 0.1),
        ("b", 1, 0.95), ("b", 0, 0.2), ("b", 0, 0.3), ("b", 0, 0.05),
    ]
```

**À dire :** « Ici, deux patients avec leurs labels et probabilités. »

*lignes 52 à 54*

```python
schema = StructType([StructField("patient_id", StringType()), StructField("label", IntegerType()),
                     StructField("probability", VectorUDT())])
df = spark.createDataFrame([(p, l, Vectors.dense([1 - q, q])) for p, l, q in lignes], schema)
```

**À dire :** « Ici, on construit la table avec une colonne de vecteurs de probabilités. »

*lignes 55 à 59*

```python
res, dices = modelisation.evaluer(df, {"0.5": 0.5, "haut": 0.8})
r05 = res.set_index("seuil_nom").loc["0.5"]
# seuil 0,5 : tp = 3, fp = 1, fn = 0
assert r05["dice"] == pytest.approx(6 / 7, abs=1e-4)
assert r05["rappel"] == pytest.approx(1.0)
```

**À dire :** « Ici, au seuil 0,5, le Dice global doit valoir 6 sur 7. »

*lignes 60 à 62*

```python
rh = res.set_index("seuil_nom").loc["haut"]
# seuil 0,8 : tp = 2 (0,9 et 0,95), fn = 1 (0,6), fp = 0
assert rh["precision"] == pytest.approx(1.0) and rh["rappel"] == pytest.approx(2 / 3, abs=1e-4)
```

**À dire :** « Ici, au seuil 0,8, la précision vaut 1 et le rappel deux tiers. »

*lignes 63 à 65*

```python
d = dices[dices.seuil_nom == "haut"].set_index("patient_id")["dice"]
assert d["a"] == pytest.approx(2 / 3, abs=1e-4) and d["b"] == pytest.approx(1.0)
assert 0.5 < r05["auc_roc"] <= 1.0
```

**À dire :** « Ici, on vérifie le Dice de chaque patient et l'AUC ROC. »

*lignes 68 à 69*

```python
def test_validation_croisee_par_patient(spark):
    """Pipeline complet (Ecreteur compris) et plis par patient sur des données synthétiques."""
```

**À dire :** « Ici, on teste tout le pipeline et la validation croisée par patient sur des données inventées. »

*lignes 70 à 76*

```python
rng = np.random.default_rng(0)
lignes = []
for i in range(6):
    for _ in range(40):
        label = int(rng.uniform() < 0.3)
        vals = rng.normal(size=len(COLONNES_FEATURES)) + 1.5 * label   # classes séparables
        lignes.append((f"p{i}", i % 2, label, *[float(v) for v in vals]))
```

**À dire :** « Ici, 6 patients, 240 blocs, avec des classes séparables. »

*lignes 77 à 78*

```python
colonnes = ", ".join(f"{c} double" for c in COLONNES_FEATURES)
df = spark.createDataFrame(lignes, f"patient_id string, fold int, label int, {colonnes}")
```

**À dire :** « Ici, on en fait une table Spark avec les 13 features. »

*lignes 79 à 81*

```python
clf = LogisticRegression(featuresCol="features", labelCol="label", maxIter=20)
grille = ParamGridBuilder().addGrid(clf.regParam, [0.01, 0.1]).build()
modele, metriques, _, carte = modelisation.entrainer(df, clf, grille, n_folds=2)
```

**À dire :** « Ici, une régression logistique avec 2 valeurs de régularisation, et 2 plis. »

*lignes 82 à 83*

```python
assert len(metriques) == 2 and max(metriques) > 0.7
assert carte == grille[int(np.argmax(metriques))]
```

**À dire :** « Ici, le meilleur score dépasse 0,7 et la combinaison retenue est bien la meilleure. »

*lignes 84 à 85*

```python
assert isinstance(modele.stages[0], modelisation.Ecreteur)
assert modelisation.params_choisis(modele, grille).keys() == {"regParam"}
```

**À dire :** « Ici, la première étape du modèle est l'écrêteur, et on retrouve le paramètre de la grille. »

*lignes 86 à 87*

```python
imp = modelisation.importances(modele)
assert list(imp.index) == COLONNES_FEATURES and imp.sum() == pytest.approx(1.0)
```

**À dire :** « Ici, les importances couvrent les 13 features et font 1 au total. »

*lignes 89 à 91*

```python
# seuil hors pli : chaque pli est prédit par un modèle qui ne l'a pas vu
seuil, dice = modelisation.seuil_hors_pli(df, df, clf, carte, plis=[0, 1])
assert 0.0 <= seuil < 1.0 and dice > 0.5
```

**À dire :** « Ici, le seuil hors pli est entre 0 et 1, avec un Dice supérieur à 0,5. »

*lignes 94 à 97*

```python
def test_meilleur_seuil_dice():
    # 10 classes : lésions dans les classes 7 à 9, sains dans 0 à 5, plus 2 sains en classe 8
    hist = pd.DataFrame({"bin": [7, 8, 9, 8] + list(range(6)), "label": [1, 1, 1, 0] + [0] * 6,
                         "count": [5, 5, 5, 2] + [10] * 6})
```

**À dire :** « Ici, un histogramme fait à la main : lésions dans les tranches 7 à 9, et 2 sains en tranche 8. »

*lignes 98 à 100*

```python
seuil, dice = modelisation.meilleur_seuil_dice(hist, n_bins=10)
assert seuil == pytest.approx(0.7)               # coupe juste sous les lésions
assert dice == pytest.approx(30 / 32)            # tp = 15, fp = 2, fn = 0
```

**À dire :** « Ici, le meilleur seuil coupe juste sous les lésions, à 0,7, avec un Dice de 30 sur 32. »

*lignes 101 à 103*

```python
# aucune lésion : Dice nul partout, pas d'erreur
seuil0, dice0 = modelisation.meilleur_seuil_dice(pd.DataFrame({"bin": [1], "label": [0], "count": [3]}), 10)
assert dice0 == 0.0
```

**À dire :** « Ici, sans aucune lésion, le Dice vaut zéro et rien ne plante. »

*lignes 106 à 109*

```python
def test_histogramme_probas(spark):
    schema = StructType([StructField("label", IntegerType()), StructField("probability", VectorUDT())])
    df = spark.createDataFrame([(1, Vectors.dense([0.0, 1.0])), (0, Vectors.dense([0.95, 0.05])),
                                (0, Vectors.dense([0.94, 0.06]))], schema)
```

**À dire :** « Ici, trois probabilités, dont une égale à 1. »

*lignes 110 à 112*

```python
h = modelisation.histogramme_probas(df, n_bins=10).set_index(["bin", "label"])["count"]
assert h[(9, 1)] == 1                            # p = 1 rangé dans la dernière classe
assert h[(0, 0)] == 2
```

**À dire :** « Ici, la probabilité 1 tombe dans la dernière tranche, et les deux petites dans la première. »

*lignes 115 à 118*

```python
def test_reprise_ignoree_si_signature_differente(tmp_path, monkeypatch):
    import json
    from src import modelisation
    monkeypatch.setattr(modelisation, "REPRISE_DIR", tmp_path)
```

**À dire :** « Ici, on redirige les points de reprise vers un dossier de test. »

*ligne 119*

```python
assert modelisation.charger_reprise("lr", {"grille": "complete"}) is None   # rien de sauvé
```

**À dire :** « Ici, sans sauvegarde, rien n'est repris. »

*lignes 120 à 122*

```python
(tmp_path / "lr").mkdir()
(tmp_path / "lr" / "bilan.json").write_text(json.dumps({"signature": {"grille": "reduite"}, "bilan": {}}))
assert modelisation.charger_reprise("lr", {"grille": "complete"}) is None   # autre grille : on recalcule
```

**À dire :** « Ici, une sauvegarde faite avec une autre grille ne doit pas être reprise. »


---

**À dire (transition) :** « On a maintenant un modèle sauvegardé avec son seuil, évalué honnêtement sur des patients jamais vus. Anas va vous montrer comment on le met en service : les techniques Spark avancées, le streaming, le monitoring et l'optimisation. »

