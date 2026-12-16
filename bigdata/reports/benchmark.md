# Optimisation : mesures avant / après

10 patients, 2001820 blocs, 3 répétitions (médiane), mode local[*].

## Cache

| variante | duree_mediane_s | durees_s | cache_memoire_mo | cache_disque_mo | retenu |
|---|---|---|---|---|---|
| sans cache | 14.87 | 19.7 / 14.9 / 14.2 | 0 | 0 | non |
| persist MEMORY_AND_DISK | 7.73 | 10.0 / 7.7 / 7.6 | 57.6 | 0 | oui |
| persist DISK_ONLY | 8.11 | 8.1 / 7.9 / 8.2 | 0 | 57.6 | non |

## Partitions de shuffle

| variante | duree_mediane_s | durees_s | retenu | taches |
|---|---|---|---|---|
| 200, AQE désactivé | 53.84 | 53.8 / 59.0 / 50.2 | non | 1053 |
| 16, AQE désactivé | 4.48 | 4.6 / 4.5 / 4.2 | non | 133 |
| 4, AQE désactivé | 4.4 | 4.4 / 4.4 / 3.8 | non | 73 |
| 200, AQE activé | 6.82 | 8.5 / 6.8 / 6.7 | non | 157 |
| 16, AQE activé (config du projet) | 4.67 | 4.7 / 4.8 / 4.5 | oui | 189 |

## Écriture partitionnée

| variante | duree_mediane_s | durees_s | retenu | fichiers | taille_mo |
|---|---|---|---|---|---|
| sans repartition | 5.01 | 6.9 / 4.9 / 5.0 | non | 80 | 13.1 |
| repartition(patient_id) | 2 | 2.0 / 2.0 / 1.8 | oui | 10 | 6.5 |
