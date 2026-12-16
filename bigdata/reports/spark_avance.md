# Techniques Spark avancées : mesures

Table de voxels : 7931189 blocs, 40 patients. Durées : médiane de 3 mesures exécutées à tour de rôle. Plans complets dans `reports/plans/`.

## Broadcast join contre sort-merge join

| variante | duree_mediane_s | taches | exchange | sort | broadcast_join | sort_merge_join | meme_resultat | commentaire |
|---|---|---|---|---|---|---|---|---|
| broadcast | 1.14 | 18 | 2 | 0 | 1 | 0 | oui | indice F.broadcast |
| sort_merge | 2.99 | 50 | 3 | 2 | 0 | 1 | oui | diffusion désactivée (seuils à -1) |

## Adaptive Query Execution

| variante | duree_mediane_s | taches | exchange | sort | broadcast_join | sort_merge_join | meme_resultat | commentaire |
|---|---|---|---|---|---|---|---|---|
| aqe_active | 1.31 | 27 | 2 | 0 | 0 | 0 | oui | 200 partitions de shuffle, fusion à l'exécution |
| aqe_inactive | 6.3 | 408 | 2 | 0 | 0 | 0 | oui | 200 partitions de shuffle, toutes exécutées |

## Élagage des partitions Parquet

| variante | duree_mediane_s | taches | exchange | sort | broadcast_join | sort_merge_join | meme_resultat | commentaire |
|---|---|---|---|---|---|---|---|---|
| filtre_partition | 0.12 | 3 | 1 | 0 | 0 | 0 | oui | PartitionFilters dans le plan |
| filtre_mixte | 0.25 | 17 | 1 | 0 | 0 | 0 | oui | patient_id = p OR x < 0 : pas d'élagage |

## Pandas UDF, UDF Python et fonction native

| variante | duree_mediane_s | taches | exchange | sort | broadcast_join | sort_merge_join | meme_resultat | commentaire |
|---|---|---|---|---|---|---|---|---|
| native | 0.34 | 17 | 1 | 0 | 0 | 0 | oui | expression Catalyst, sans Python |
| pandas_udf | 9.64 | 17 | 1 | 0 | 0 | 0 | oui | lots Arrow, calcul vectorisé numpy |
| udf_python | 12.42 | 17 | 1 | 0 | 0 | 0 | oui | une ligne à la fois, sérialisation pickle |

## Fonctions de fenêtre (rappel de l'étape 5)

| variante | duree_mediane_s | exchange | sort | broadcast_join | sort_merge_join | commentaire |
|---|---|---|---|---|---|---|
| plan des features complètes, sans cache |  | 22 | 8 | 8 | 1 | 3 fenêtres (une par axe) dans chaque branche de la symétrie |
| plan des features complètes, voisinage en cache |  | 8 | 2 | 4 | 1 | 3 fenêtres calculées une fois, dans le sous-plan en cache |
| fenetres, 6 voisins | 7.4 | 3 | 3 |  | 0 | comparaison du voisinage, 10 patients |
| explode + jointure, 6 voisins | 5.8 | 2 | 2 |  | 1 | comparaison du voisinage, 10 patients |
| 6 jointures successives, 6 voisins | 13.5 | 7 | 7 |  | 6 | comparaison du voisinage, 10 patients |
| fenetres, 6 + 12 voisins | 6.9 | 3 | 3 |  | 0 | comparaison du voisinage, 10 patients |
| explode + jointure, 6 + 12 voisins | 7.2 | 2 | 2 |  | 1 | comparaison du voisinage, 10 patients |
