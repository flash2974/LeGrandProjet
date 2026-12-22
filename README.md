# Robustesse de CLAP au bruit et au débruitage spectral

Projet du cours IFT-7030, Université Laval. Tony Touak et Nathan Domenichini.

Nous étudions l'effet de la soustraction spectrale et du filtre de Wiener sur la classification d'événements sonores par un modèle CLAP figé.

## Documents du rendu

- [Rapport final, quatre pages](report/rapport_final.pdf), avec ses [sources LaTeX](report/rapport_final.tex).
- [Présentation finale du 2 décembre](presentation/Presentation_finale.pdf), avec sa [version PowerPoint](presentation/Presentation_finale.pptx). Les notes orales sont intégrées au PowerPoint.
- [Exemples audio de la présentation](presentation/Exemples_audio.wav).
- Code et résultats : ce dépôt, <https://github.com/flash2974/LeGrandProjet>.

La présentation (14 diapositives, annexe comprise) décrit l'avancement au 2 décembre. Le protocole final est celui du rapport et de `results/` (voir [Évolution depuis la présentation](#évolution-depuis-la-présentation)).

## Résultats principaux

Les paramètres sont choisis sur les 400 extraits du fold 1 d'ESC-50, puis figés avant le test sur les 1 600 extraits des folds 2 à 5. Nous utilisons du bruit blanc ou rose à 20, 10 et 0 dB et cinq graines de bruit pour le test. CLAP atteint 85,13 % sur les enregistrements sans bruit ajouté.

| Taux de bonne classification (%) | Blanc 20 dB | Blanc 10 dB | Blanc 0 dB | Rose 20 dB | Rose 10 dB | Rose 0 dB |
|---|---:|---:|---:|---:|---:|---:|
| Sans débruitage | 83,46 | 77,55 | 58,98 | 84,70 | 79,21 | 62,01 |
| Soustraction spectrale réglée | 83,66 | 79,50 | 63,68 | 84,66 | 81,24 | 66,98 |
| Wiener réglé | 83,48 | 79,39 | 65,83 | 84,43 | 81,54 | 67,49 |

Les deux méthodes améliorent significativement la reconnaissance à 10 et 0 dB après correction de Holm. Aucun effet clair n'est détecté à 20 dB. Sur le développement, les réglages qui maximisent le SNR dégradent au contraire la classification. Les effets diffèrent selon les classes.

## Reproduire les expériences

Python 3.12 ou plus récent et [uv](https://docs.astral.sh/uv/) sont nécessaires. Un GPU est conseillé pour l'inférence. La première utilisation télécharge le modèle et ESC-50 ; le dataset est stocké dans `data/`, exclu du dépôt Git.

Depuis la racine du dépôt :

```bash
uv sync --frozen
uv run python -m clap_spectral_robustness download
uv run python -m clap_spectral_robustness tune
uv run python -m clap_spectral_robustness probe
uv run python -m clap_spectral_robustness evaluate
uv run python -m clap_spectral_robustness analyze figures
```

Les étapes s'enchaînent aussi avec `uv run python -m clap_spectral_robustness tune probe evaluate analyze figures`. Le réglage utilise la graine 7 et le test les graines 42 à 46. Les paramètres du protocole sont dans `src/clap_spectral_robustness/protocol.py` ; les réglages sélectionnés sont dans `results/selected.json`.

Les prédictions brutes et les tableaux sont fournis dans `results/`, si bien que `analyze` recalcule tous les tableaux en une dizaine de secondes sans refaire l'inférence. La commande `figures` produit les illustrations dans `report/figures/` ; les spectrogrammes demandent aussi les fichiers audio d'ESC-50 et le préprocesseur CLAP.

Tests et démonstration interactive :

```bash
uv run pytest
uv run --group notebook jupyter lab notebooks/demo.ipynb
```

### Contenu de `results/`

| Fichier | Contenu | Dans le rapport |
|---|---|---|
| `predictions.csv.gz` | une ligne par prédiction : extrait, graine, condition, méthode, classe prédite, SNR après traitement | source de tout le reste |
| `summary.csv` | exactitude, macro-F1 et SNR de sortie par méthode et condition, moyennés sur les graines | tableau 1 |
| `comparisons.csv`, `seeds.csv` | écarts appariés en points, intervalles bootstrap, p-valeurs corrigées par Holm ; écart graine par graine | section 4.2 |
| `tuning.csv`, `tuning_picks.csv` | les 28 réglages de chaque méthode sur le développement ; réglages retenus selon la classification ou le SNR | tableau 2 |
| `classes.csv`, `confusions.csv` | rappel et précision par classe ; confusions les plus fréquentes | tableau 3 |
| `noise_only.csv.gz`, `noise_only_shares.csv` | classes prédites pour le bruit seul, avant et après débruitage | section 4.4 |
| `selected.json`, `run.json` | réglages retenus ; modèle, graines, folds et versions des bibliothèques | section 4.1 |
| `talk.csv`, `presentation_reference.csv` | comparaison avec les chiffres de la présentation | non |

Les prédictions contiennent aussi des variantes absentes du rapport : réglages par condition et gain oracle (calculé à partir du signal propre, comme référence idéale). Le code d'`evaluate` produit en plus deux diagnostics, `*_signal` et `*_residual`, qui séparent l'effet du traitement sur le son et sur le bruit. Leurs anciennes valeurs, calculées avant une correction du facteur anti-écrêtage, ont été retirées de `results/` ; un nouvel `evaluate` les régénère. Les chiffres du rapport n'en dépendent pas.

## Compiler le rapport

Le dossier `report/` contient le PDF final, le document principal `rapport_final.tex`, le préambule, les trois tableaux, la bibliographie et les figures. Le rapport suit le gabarit officiel ICASSP 2024 (`spconf.sty` et `IEEEbib.bst`, fournis dans `report/`), en 9 points avec l'option `\ninept` du gabarit : quatre pages, références comprises.

Sur Overleaf, charger le contenu de `report/` en conservant le sous-dossier `figures/`, choisir `rapport_final.tex` comme document principal et XeLaTeX comme compilateur. Les spectrogrammes sont en haut de la page 4.

Compilation locale depuis `report/`, avec une installation LaTeX :

```bash
xelatex rapport_final.tex
bibtex rapport_final
xelatex rapport_final.tex
xelatex rapport_final.tex
```

Sans installation LaTeX, [Tectonic](https://tectonic-typesetting.github.io/) fait les trois passes et la bibliographie en une commande : `tectonic -X compile rapport_final.tex`.

Les tableaux LaTeX sont recopiés à la main depuis les CSV de `results/`. Si les expériences changent, il faut mettre à jour ces tableaux et le texte avant de recompiler : la compilation ne relit pas les CSV.

## Organisation

```text
report/           rapport final, sources LaTeX et illustrations
presentation/     une seule présentation finale en PDF et PowerPoint, audio de démonstration
src/              implémentation du protocole, des méthodes et des analyses
tests/            tests du traitement du signal et des analyses
notebooks/        démonstration interactive
results/          prédictions brutes, tableaux, réglages et métadonnées
data/             copie locale d'ESC-50, téléchargeable et non versionnée
pyproject.toml    dépendances et configuration Python
uv.lock           versions verrouillées des dépendances
```

### Évolution depuis la présentation

Le protocole final utilise 400 sons de développement au lieu de 100, cinq graines de test au lieu d'une, une grille élargie et le filtre de Wiener en plus de la soustraction spectrale. Une erreur de normalisation de la référence de bruit rose a aussi été corrigée : les performances après débruitage en bruit rose des diapositives étaient sous-estimées. `results/presentation_reference.csv` conserve uniquement le résumé historique nécessaire pour reproduire `results/talk.csv`, sans garder les anciennes sorties complètes. Les anciens états du projet restent consultables dans l'historique Git.
