# Monitoring du streaming
Progression de chaque lot : `streaming_progression.jsonl` (une ligne JSON par lot, écrite par le StreamingQueryListener).

## Résumé par requête

| requete | lots | lots_non_vides | lignes | duree_mediane_lot_s | lignes_tardives_ecartees |
|---|---|---|---|---|---|
| agregats | 11 | 6 | 6 | 9.64 | 1 |
| segmentation | 6 | 6 | 6 | 22.9 | 0 |

## Alertes (lésion prédite >= 50 mL)

| date_alerte | patient_id | site | horodatage_irm | vol_lesion_predit_ml | seuil_ml |
|---|---|---|---|---|---|
| 2026-12-16T11:41:07+00:00 | sub-r048s025 | R048 | 2026-01-05 08:00:00 | 185.69 | 50 |
| 2026-12-16T11:41:30+00:00 | sub-soop0381 | SOOP | 2026-01-05 08:04:00 | 78.1 | 50 |
| 2026-12-16T11:42:15+00:00 | sub-r005s046 | R005 | 2026-01-05 08:12:00 | 90.1 | 50 |
| 2026-12-16T11:42:38+00:00 | sub-r057s043 | R057 | 2026-01-05 08:16:00 | 51.57 | 50 |
