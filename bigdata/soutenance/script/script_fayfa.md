# Script d'oral : Fayfa (environ 4 min)

Ordre : **Fayfa**, puis Yosra, puis Anas. Les encadrés bleus disent quoi montrer à l'écran ; le reste se lit tel quel.

<div class="ecran">ÉCRAN : le schéma d’architecture (page « Résumé commun » du dossier)</div>

Bonjour. Notre projet segmente les lésions d'AVC sur des IRM du jeu ATLAS, avec Spark. L'idée : on découpe chaque cerveau en petits blocs de 2 mm, on calcule des caractéristiques pour chaque bloc, et un modèle Spark ML dit « lésion ou pas ». Ensuite, ce modèle segmente en continu des IRM qui arrivent.

On s'est réparti le pipeline. Je présente la préparation des données : la configuration, le choix des patients, l'ingestion et l'exploration. Yosra présente les features et les modèles, puis Anas le streaming et l'optimisation.

<div class="ecran">ÉCRAN : src/config.py, lignes 94 à 115 (paramètres Spark)</div>

Tout commence par `config.py`. Il n'y a qu'une seule SparkSession pour tout le projet, créée par `get_spark`. On est en mode local sur 8 cœurs, avec un driver de 2 Go. On a mesuré que plus de mémoire faisait saturer la machine. On a mis 16 partitions de shuffle au lieu de 200, avec AQE : sur nos volumes, 200 partitions créent surtout des tâches vides.

<div class="ecran">ÉCRAN : src/config.py, lignes 185 à 230 (classe Surveillance)</div>

Comme la machine est limitée, on a ajouté un garde-fou. Cette classe surveille la RAM et le disque toutes les 5 secondes. Sous le seuil, elle annule les jobs proprement et le script sort avec le code 2, ce qui veut dire « on peut relancer ». `run_all.py` relance alors l'étape automatiquement.

<div class="ecran">ÉCRAN : src/donnees.py, lignes 72 à 78 (selectionner)</div>

Le jeu ATLAS contient 1 453 sujets dans 55 centres. On en tire 40 avec une graine fixe, après un tri, pour que le tirage soit toujours le même. On obtient 40 patients de 22 centres différents.

<div class="ecran">ÉCRAN : src/ingestion.py, lignes 99 à 106 (_udf_voxels), puis 127 à 149</div>

Le cœur de ma partie, c'est l'ingestion. Spark ne sait pas lire le format médical NIfTI, alors on utilise `mapInPandas` : Spark envoie à un worker Python une ligne par patient, et le worker la transforme en des milliers de lignes, ses blocs. C'est pour ça qu'on n'a pas pris une UDF, qui ne renvoie qu'une valeur par ligne.

Ici, dans `manifeste_spark`, on force exactement 2 partitions : on ne lit donc que deux IRM à la fois, parce qu'avec 8, un worker manquait de mémoire. Ensuite, `ingerer` écrit la table en Parquet, partitionnée par patient. Résultat : 7,9 millions de blocs en 45 secondes, et seulement 24 Mo grâce au format colonne compressé.

<div class="ecran">ÉCRAN : src/ingestion.py, lignes 51 à 83 (agreger_volume)</div>

Pour chaque bloc, on calcule l'intensité moyenne, la part de cerveau et la part de lésion. On garde les blocs au moins à moitié dans le cerveau, et le label est un vote majoritaire. Le volume est lu tranche par tranche, car une seule IRM peut prendre 780 Mo en mémoire.

<div class="ecran">ÉCRAN : src/ingestion.py, lignes 152 à 189 (controler_lesions)</div>

Le risque, en passant aux blocs, c'est de perdre des petites lésions. Cette requête Spark SQL recompte la lésion à partir des blocs et la compare au volume d'origine. L'écart est nul pour les 40 patients.

<div class="ecran">ÉCRAN : notebook, cellules 6 et 7 (figures avant et après z-score)</div>

Enfin, l'exploration, en Spark SQL, a révélé deux problèmes. Seuls 2 % des blocs sont de la lésion : 49 sains pour 1. Et l'intensité varie d'un facteur 58 d'un patient à l'autre, selon la machine. Sur cette figure, les courbes sont décalées avant normalisation et se superposent après.

Ces deux constats guident la suite, et je laisse Yosra expliquer comment elle les a traités.
