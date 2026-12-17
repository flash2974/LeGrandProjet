# Robustesse de CLAP au bruit et au débruitage spectral

Projet du cours IFT-7030, Université Laval. Tony Touak et Nathan Domenichini.

Nous étudions l'effet de la soustraction spectrale et du filtre de Wiener sur la classification d'événements sonores par un modèle CLAP figé.

## Documents du rendu

- [Rapport final, quatre pages](report/rapport_final.pdf), avec ses [sources LaTeX](report/rapport_final.tex).
- [Présentation finale du 2 décembre](presentation/Presentation_finale.pdf), avec sa [version PowerPoint](presentation/Presentation_finale.pptx). Les notes orales sont intégrées au PowerPoint.
- [Exemples audio de la présentation](presentation/Exemples_audio.wav).
- Code et résultats : ce dépôt, <https://github.com/flash2974/LeGrandProjet>.

Les fichiers à déposer sont le rapport, la présentation et le lien du dépôt, séparément, sans archive. L'évaluation des pairs a déjà été rendue.

La présentation conservée est la dernière version française validée (14 diapositives, annexe comprise). Elle décrit l'avancement au moment du passage ; le rapport final et les résultats de `results/` décrivent le protocole final.

## Résultats principaux

Les paramètres sont choisis sur les 400 extraits du fold 1 d'ESC-50, puis figés avant le test sur les 1 600 extraits des folds 2 à 5. Nous utilisons du bruit blanc ou rose à 20, 10 et 0 dB et cinq graines de bruit pour le test. CLAP atteint 85,13 % sur les enregistrements sans bruit ajouté.

| Taux de bonne classification (%) | Blanc 20 dB | Blanc 10 dB | Blanc 0 dB | Rose 20 dB | Rose 10 dB | Rose 0 dB |
|---|---:|---:|---:|---:|---:|---:|
| Sans débruitage | 83,46 | 77,55 | 58,98 | 84,70 | 79,21 | 62,01 |
| Soustraction spectrale réglée | 83,66 | 79,50 | 63,68 | 84,66 | 81,24 | 66,98 |
| Wiener réglé | 83,48 | 79,39 | 65,83 | 84,43 | 81,54 | 67,49 |

Les deux méthodes améliorent significativement la reconnaissance à 10 et 0 dB après correction de Holm. Aucun effet clair n'est détecté à 20 dB. Les réglages maximisant le SNR dégradent au contraire la classification sur le développement. Les effets diffèrent selon les classes.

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

Les prédictions brutes et les tableaux sont fournis dans `results/`. La commande `analyze` permet de recalculer les tableaux sans refaire l'inférence. La commande `figures` produit les illustrations dans `report/figures/` ; les spectrogrammes demandent aussi les fichiers audio d'ESC-50 et le préprocesseur CLAP.

Tests et démonstration interactive :

```bash
uv run pytest
uv run --group notebook jupyter lab notebooks/demo.ipynb
```

### Périmètre des résultats conservés

Les prédictions incluent des variantes complémentaires (réglages classiques, réglages par condition, oracle et décomposition signal/bruit). Le rapport final présente les méthodes principales, les critères de sélection et les analyses par classe et sur le bruit seul.

Le code de décomposition a été corrigé pour appliquer le même facteur anti-écrêtage aux composantes du mélange filtré. Les anciennes lignes `*_signal` et `*_residual` de `results/predictions.csv.gz` précèdent cette correction ; elles doivent être régénérées avec `evaluate analyze figures` avant d'utiliser ces diagnostics. Les résultats des méthodes principales et les chiffres du rapport final ne sont pas affectés. L'ancienne figure de décomposition et le rapport qui l'interprétait ont été retirés du rendu.

## Compiler le rapport

Le dossier `report/` contient le PDF final, le document principal `rapport_final.tex`, le préambule, les trois tableaux, la bibliographie et les figures. Le document utilise un format A4 double colonne en 10 points, et non le gabarit officiel ICASSP.

Sur Overleaf, charger le contenu de `report/` en conservant le sous-dossier `figures/`, choisir `rapport_final.tex` comme document principal et **XeLaTeX** comme compilateur. Les spectrogrammes sont en haut de la page 4.

Compilation locale depuis `report/`, avec une installation LaTeX :

```bash
xelatex rapport_final.tex
bibtex rapport_final
xelatex rapport_final.tex
xelatex rapport_final.tex
```

Les tableaux LaTeX contiennent les valeurs validées du rapport. Si les expériences sont modifiées, il faut actualiser ces tableaux et le texte à partir des CSV avant de recompiler ; la compilation ne met pas automatiquement les chiffres à jour.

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
