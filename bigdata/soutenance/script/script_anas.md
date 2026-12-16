# Script d'oral : Anas (environ 4 min)

Ordre : Fayfa, puis Yosra, puis **Anas**. Les encadrés bleus disent quoi montrer à l'écran ; le reste se lit tel quel.

<div class="ecran">ÉCRAN : src/simulateur.py, lignes 80 à 87 (deposer)</div>

Merci Yosra. Ma partie, c'est le modèle en service : segmenter en continu, surveiller, et optimiser.

Pour simuler un hôpital, `simulateur.py` choisit 6 IRM que le modèle n'a jamais vues, en dehors de nos 40 patients. Il en dépose une toutes les 8 secondes dans un dossier. Le fichier est d'abord écrit ailleurs, puis déplacé d'un coup : Spark ne lit jamais un fichier à moitié écrit. La dernière IRM est volontairement datée en retard, pour montrer le watermark.

<div class="ecran">ÉCRAN : src/streaming.py, lignes 102 à 162 (classe Segmenteur)</div>

`streaming.py` lance deux requêtes Structured Streaming. La première surveille le dossier, avec une IRM par micro-lot. Pour chaque lot, on utilise `foreachBatch` : le lot devient un DataFrame normal, et on réutilise exactement le code batch, l'ingestion de Fayfa puis les features et le modèle de Yosra. C'était nécessaire : les fenêtres de voisinage ne sont pas acceptées directement sur un flux.

Pour chaque IRM, on calcule le volume prédit et, ici pour l'évaluation, le Dice. Au-delà de 50 mL, une alerte est levée.

<div class="ecran">ÉCRAN : src/streaming.py, lignes 54 à 76 (ecrire_lot)</div>

Point important : la tolérance aux pannes. Après un crash, Spark relit le checkpoint et rejoue le dernier lot non validé, avec le même numéro. Chaque lot est donc écrit dans un fichier au nom fixe, `lot_` suivi du numéro, qui remplace l'ancien. Rejouer un lot ne crée aucun doublon. On l'a testé en provoquant une vraie reprise : le lot 0 est traité deux fois, mais il n'y a qu'un fichier.

<div class="ecran">ÉCRAN : src/streaming.py, ligne 187 (withWatermark et window)</div>

La deuxième requête relit ces résultats en continu, les joint à une table fixe des patients, et compte les IRM par fenêtre de 10 minutes. Le watermark tolère 5 minutes de retard. Quand on a vu l'IRM de 8 h 16, le watermark vaut 8 h 11 : la fenêtre de 8 h 00 est fermée. L'IRM de 8 h 01 arrive ensuite : elle est écartée de ce comptage, mais elle est quand même segmentée.

<div class="ecran">ÉCRAN : notebook, cellules 17 et 18 (résultats et figure 08)</div>

Résultat : 6 IRM traitées en 144 secondes, Dice moyen 0,46, et 4 alertes dont une fausse, 52 mL prédits pour 44 réels.

<div class="ecran">ÉCRAN : src/monitoring.py, lignes 31 à 58 (JournalProgression)</div>

Pour le monitoring, un `StreamingQueryListener` enregistre la progression de chaque micro-lot : nombre de lignes, durée, watermark. L'interface Spark disparaît à l'arrêt, ce journal reste. On voit 17 lots, environ 23 secondes par IRM.

<div class="ecran">ÉCRAN : reports/benchmark.md (ou notebook, cellules 19 et 20)</div>

Enfin, l'optimisation, mesurée sur 10 patients. Le cache divise le temps par deux quand un calcul coûteux est réutilisé, mais il peut ralentir sinon : on l'a observé. Avec 200 partitions de shuffle sans AQE, la requête prend 54 secondes, contre moins de 5 avec notre réglage. Et un `repartition` par patient avant l'écriture produit 10 fichiers au lieu de 80, deux fois et demie plus vite.

Pour conclure : en partant des IRM brutes, on a construit avec Spark un pipeline complet, de l'ingestion au modèle, puis à une segmentation en continu tolérante aux pannes. Chaque choix technique a été mesuré. Sa limite principale reste les petites lésions. Merci, nous sommes prêts pour vos questions.
