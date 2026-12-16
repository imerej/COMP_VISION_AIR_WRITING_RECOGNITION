# Air writing → text

Écrire dans l'air avec un doigt devant la webcam ; le texte s'affiche en direct.

## Lancer la démo

```
.venv/bin/python scripts/live.py
```

Réglages (dans `configs/default.yaml`, section `live`, ou en fin de commande) : `live.word_end_s=0.9`
(pause qui valide un mot) et `live.min_active_s=0.6` (durée d'écriture minimale ; plus court = ignoré).
Exemple, affichage plus rapide mais plus de fragments :

```
.venv/bin/python scripts/live.py live.word_end_s=0.7 live.min_active_s=0.3
```

## Écrire

- Doigt tendu (index) : le stylo écrit. Main fermée : le stylo est levé.
- Arrête d'écrire environ 0,9 s : le mot est validé (en noir). En gris : la proposition en cours.
- Évite d'avoir une lampe derrière la main.

## Touches

| touche | action |
| --- | --- |
| q | quitter (le texte s'affiche dans le terminal) |
| u | annuler le dernier mot |
| c | tout effacer |
| m | inverser le miroir |
| d | infos de debug (images/s, latences) |

Les latences et les mots reconnus de chaque session sont dans `runs/live/<date_heure>/latency.csv`.

## Contenu du dépôt

Les modèles entraînés sont inclus (voir `models/README.md`). Les enregistrements et les rapports ne
sont pas publiés. Avant de lancer la démo, télécharger le modèle de main : `models/README.md`.
