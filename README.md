# Robustesse de CLAP au bruit et au débruitage spectral

Projet du cours IFT 7030 (Apprentissage automatique pour le traitement du signal), Université Laval.
Tony Touak et Nathan Domenichini.

**Question :** un débruitage spectral placé devant un modèle CLAP figé aide-t-il à reconnaître des sons bruités, et sinon pourquoi ?

Le rapport complet est dans [report/rapport.pdf](report/rapport.pdf).

## Résultats

Sur 1 600 sons de test et cinq tirages de bruit (85,1 % sur les sons originaux) :

| Exactitude (%) | blanc 20 dB | blanc 10 dB | blanc 0 dB | rose 20 dB | rose 10 dB | rose 0 dB |
|---|---|---|---|---|---|---|
| Son bruité | 83,5 | 77,5 | 59,0 | 84,7 | 79,2 | 62,0 |
| Soustraction spectrale, réglée | 83,7 | 79,5 | 63,7 | 84,7 | 81,2 | 67,0 |
| Wiener, réglé | 83,5 | 79,4 | 65,8 | 84,4 | 81,5 | 67,5 |
| Soustraction spectrale, réglage classique | 83,6 | 78,4 | 63,7 | 83,9 | 80,7 | 63,9 |
| Wiener, réglage classique | 81,9 | 75,3 | 54,9 | 82,9 | 76,4 | 52,3 |
| *Wiener oracle* | 84,0 | 82,8 | 77,9 | 84,2 | 83,7 | 79,2 |

- **Un débruitage léger aide** : environ +2 points à 10 dB et +5 à +7 points à 0 dB. Il ne change rien à 20 dB.
- **Le meilleur SNR n'est pas le meilleur réglage** : les réglages qui nettoient le plus le signal font perdre environ 7 points sur les données de réglage.
- **CLAP prend le bruit résiduel pour un événement** : après la soustraction classique, du bruit seul est classé « helicopter » dans 52 % (blanc) à 87 % (rose) des cas.

## Reproduire

Il faut [uv](https://docs.astral.sh/uv/), et [Typst](https://typst.app/) pour le rapport. Un GPU est conseillé : compter environ 1 h 30 sur une RTX 5050 portable.

```bash
uv sync
uv run python -m clap_spectral_robustness download   # ESC-50, environ 600 Mo, dans data/
uv run python -m clap_spectral_robustness tune       # réglage sur la partition 1
uv run python -m clap_spectral_robustness probe      # que répond CLAP à du bruit seul ?
uv run python -m clap_spectral_robustness evaluate   # test sur les partitions 2 à 5, cinq graines
uv run python -m clap_spectral_robustness analyze figures
typst compile --root . report/rapport.typ
```

Les étapes s'enchaînent aussi en une seule commande (`... tune probe evaluate analyze figures`). Les résultats sont versionnés dans `results/` : `analyze`, `figures` et le rapport se relancent donc sans refaire l'inférence. Le rapport lit ses nombres directement dans ces fichiers.

Tests : `uv run pytest`. Pour écouter des exemples : `uv run --group notebook jupyter lab notebooks/demo.ipynb`.

## Organisation

```
src/clap_spectral_robustness/
  protocol.py     tous les choix expérimentaux : partitions, graines, SNR, grille de réglage
  esc50.py        téléchargement, classes, partitions, lecture audio
  noise.py        bruit blanc et rose, mélange à un SNR donné
  denoise.py      soustraction spectrale, filtre de Wiener, oracle
  metrics.py      SNR, SNR segmental, distance log-mel
  clap.py         classification zéro-shot
  experiment.py   réglage, évaluation, sonde « bruit seul »
  analysis.py     bootstrap, tests de permutation, tableaux
  figures.py      figures du rapport
results/          tableaux produits par les commandes ci-dessus
report/           rapport Typst, bibliographie, figures
outputs/          résultats du pilote et de la présentation du 2 décembre (archives)
```

## Différences avec la présentation du 2 décembre

- Cinq graines de bruit au lieu d'une, réglage sur les 400 sons de la partition 1 au lieu de 100, grille élargie.
- Ajout du filtre de Wiener, de l'oracle, de la sonde « bruit seul » et de la décomposition des erreurs.
- **Correction d'une erreur** : la référence de bruit rose donnée au débruiteur était environ 27 % trop puissante, car normalisée sur une durée plus courte que le bruit ajouté. Les résultats débruités en bruit rose des diapositives sont donc sous-estimés de 0,9 à 2,4 points. Le bruit blanc n'est pas concerné.

Le code de la présentation se retrouve avec `git checkout d889b95`.
