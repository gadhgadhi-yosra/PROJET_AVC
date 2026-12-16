# Script d'oral : Yosra (environ 4 min)

Ordre : Fayfa, puis **Yosra**, puis Anas. Les encadrés bleus disent quoi montrer à l'écran ; le reste se lit tel quel.

<div class="ecran">ÉCRAN : src/features.py, lignes 55 à 62 (normaliser)</div>

Merci Fayfa. Je pars de la table de blocs et je construis 13 features par bloc, puis les modèles.

Premier problème soulevé par Fayfa : l'intensité change d'un facteur 58 entre patients. Ici, `normaliser` calcule un z-score avec la moyenne et l'écart-type de chaque patient. Ces statistiques ne font que 40 lignes : on les joint en broadcast, pour ne pas déplacer la grande table. L'écart entre patients passe de 1,75 à 0,06.

<div class="ecran">ÉCRAN : src/features.py, lignes 66 à 98 (voisinage_fenetres)</div>

Un bloc seul ne suffit pas : on regarde ses voisins. On utilise des fonctions de fenêtre, une par axe, avec `rangeBetween`. Il porte sur la valeur de la coordonnée : si un voisin manque, on ne prend pas le suivant par erreur. On a comparé deux autres méthodes, avec `explode` et avec six jointures. Elles donnent le même résultat, mais les fenêtres sont deux fois plus rapides.

<div class="ecran">ÉCRAN : src/features.py, lignes 190 à 208, puis 232 à 245</div>

Un AVC touche en général un seul côté du cerveau. On compare donc chaque bloc à son miroir dans l'autre hémisphère, avec une auto-jointure. C'est la feature la plus importante du modèle. Comme le voisinage est lu deux fois par cette jointure, on le met en cache : on passe de 45,6 à 36,6 secondes.

<div class="ecran">ÉCRAN : src/features.py, découpage (decouper_patients) et sous-échantillonnage</div>

Point important contre la fuite de données : on découpe **par patient**, 27 en entraînement et 13 en test. Des blocs voisins se ressemblent, donc les séparer bloc par bloc aurait faussé le score. Pour le déséquilibre de 2 %, on garde tous les blocs de lésion du train et une partie des sains, pour viser 3 sains pour 1. Le test, lui, garde la vraie proportion.

<div class="ecran">ÉCRAN : src/modelisation.py, lignes 118 à 124, puis 132 à 144</div>

Pour les modèles, tout est dans un Pipeline Spark ML : un Transformer maison qui écrête les valeurs extrêmes, le VectorAssembler, la standardisation, puis le classifieur. Comme tout est dans le pipeline, le streaming réapplique exactement les mêmes étapes.

On compare régression logistique, forêt aléatoire et gradient boosting, avec un CrossValidator. Les plis sont faits par patient grâce à `foldCol`, et la métrique est l'AUC précision-rappel, adaptée à une classe rare.

Le seuil de décision n'est pas 0,5 : on le règle sur des prédictions hors pli du train, sans toucher au test. Il vaut 0,701, et le Dice passe de 0,32 à 0,40.

<div class="ecran">ÉCRAN : notebook, cellules 10 à 12 (tableau des modèles)</div>

On retient la forêt aléatoire, choisie sur la validation croisée. Sur le test : Dice 0,40 et AUC ROC 0,91. Le modèle est bon sur les grosses lésions et faible sur les petites, ce qui est attendu avec des features locales.

<div class="ecran">ÉCRAN : reports/spark_avance.md (ou notebook, cellules 15 et 16)</div>

J'ai aussi mesuré quatre techniques Spark avec `avance.py`. Les variantes sont exécutées à tour de rôle, trois fois, et on vérifie qu'elles donnent le même résultat. Le broadcast est deux fois plus rapide que le sort-merge. AQE réduit 408 tâches à 27. Le filtre sur la colonne de partition lit 3 tâches au lieu de 17. Et une fonction native est 28 fois plus rapide qu'une Pandas UDF.

Le modèle est sauvegardé avec son seuil. Anas va montrer comment il segmente des IRM en continu.
