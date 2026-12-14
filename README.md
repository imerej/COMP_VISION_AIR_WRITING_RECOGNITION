# Air writing → text

Écrire dans l'air avec un doigt devant la webcam ; le texte s'affiche en direct.

## Lancer la démo

```
.venv/bin/python scripts/live.py
```

Pour moins de fragments parasites (mots coupés, petits gestes), avec un affichage un peu plus lent :

```
.venv/bin/python scripts/live.py live.min_active_s=0.6 live.word_end_s=0.9
```

## Écrire

- Doigt tendu (index) : le stylo écrit. Main fermée : le stylo est levé.
- Arrête d'écrire environ 0,7 s : le mot est validé (en noir). En gris : la proposition en cours.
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
