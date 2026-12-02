# Robustesse de CLAP au Bruit et au Débruitage Spectral

[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Package Manager: uv](https://img.shields.io/badge/package%20manager-uv-purple.svg)](https://github.com/astral-sh/uv)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.15+-red.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Projet de recherche réalisé dans le cadre du cours **IFT 7030 – Apprentissage automatique pour le traitement du signal** à l'**Université Laval**.

**Auteurs :**
- Tony Touak
- Nathan Domenichini

---

## 📋 Table des matières
1. [Introduction & Contexte](#-introduction--contexte)
2. [Question de Recherche](#-question-de-recherche)
3. [Méthodologie & Protocole Expérimental](#-méthodologie--protocole-expérimental)
4. [Architecture du Projet](#-architecture-du-projet)
5. [Installation & Environnement (`uv`)](#-installation--environnement-uv)
6. [Guide d'Exécution](#-guide-dexécution)
   - [1. Téléchargement des données (ESC-50)](#1-téléchargement-des-données-esc-50)
   - [2. Réglage des hyperparamètres sur le jeu de développement](#2-réglage-des-hyperparamètres-sur-le-jeu-de-développement)
   - [3. Évaluation complète sur les partitions de test](#3-évaluation-complète-sur-les-partitions-de-test)
   - [4. Génération des graphiques & spectrogrammes](#4-génération-des-graphiques--spectrogrammes)
   - [5. Carnets Jupyter interactifs](#5-carnets-jupyter-interactifs)
7. [Algorithme de Soustraction Spectrale](#-algorithme-de-soustraction-spectrale)
8. [Métriques de Performance](#-métriques-de-performance)
9. [Tests Unitaires](#-tests-unitaires)
10. [Références](#-références)

---

## 🎯 Introduction & Contexte

La reconnaissance automatique d'événements sonores environnementaux est cruciale dans de nombreuses applications concrètes : surveillance acoustique, diagnostic médical par analyse de bruits physiologiques ou indexation de banques sonores audiovisuelles. 

Le modèle **CLAP** (*Contrastive Language-Audio Pretraining*, Wu et al., 2022) permet de classifier des sons sans réentraînement (*zero-shot*) en projetant enregistrements sonores et descriptions textuelles dans un espace latent commun et en sélectionnant la catégorie présentant la plus grande similarité cosinus.

Toutefois, en conditions réelles, les enregistrements sont souvent dégradés par des bruits ambiants. Ce projet étudie la robustesse de CLAP face à des bruits stationnaires (blanc et rose) à différentes intensités, et évalue si un prétraitement par **soustraction spectrale** (Boll, 1979 ; Berouti et al., 1979) permet de restaurer la performance de classification ou si les distorsions introduites (bruit musical, atténuation de transitoires) la pénalisent.

---

## ❓ Question de Recherche

> **Dans quelle mesure le bruit dégrade-t-il la classification d'événements sonores par CLAP, et un débruitage spectral permet-il de limiter cette dégradation tout en préservant les informations acoustiques utiles à la reconnaissance ?**

---

## 🔬 Méthodologie & Protocole Expérimental

Le protocole compare **trois conditions strictement appariées** sur les mêmes extraits sonores :
1. **Condition 1 – Sons originaux (Clean) :** référence de performance du modèle préentraîné figé.
2. **Condition 2 – Sons bruités (Noisy) :**
   - Types de bruit stationnaires : **Bruit blanc** (densité spectrale constante) et **Bruit rose** (densité en $1/f$).
   - Niveaux de rapport signal sur bruit (SNR) : **20 dB**, **10 dB** et **0 dB**.
   - Calcul de puissance par extrait avec mise à l'échelle de la marge dynamique pour éviter tout écrêtage (*clipping*).
3. **Condition 3 – Sons débruités (Denoised) :**
   - Application de la soustraction spectrale par STFT / iSTFT.
   - Estimation du profil spectral de bruit à partir d'un segment court indépendant issu du **même processus stationnaire**, sans jamais utiliser le signal d'origine.
   - Hyperparamètres ($\alpha$, $\beta$, domaine puissance/amplitude) réglés sur la partition de développement et figés pour le test.

### Données : ESC-50
- 2 000 extraits sonores de 5 secondes répartis en 50 catégories (40 extraits/catégorie).
- 5 partitions officielles :
  - **Partition 1 (Fold 1) :** développement et calibration du débruitage (400 extraits).
  - **Partitions 2 à 5 (Folds 2-5) :** évaluation finale (1 600 extraits).

```mermaid
flowchart LR
    A["Son Original (ESC-50)"] -->|"Inférence Zero-Shot"| M["CLAP Figé"]
    A -->|"Bruitage Calibré (20, 10, 0 dB)"| B["Son Bruité"]
    B -->|"Inférence Zero-Shot"| M
    B -->|"Soustraction Spectrale (STFT / iSTFT)"| C["Son Débruité"]
    C -->|"Inférence Zero-Shot"| M
    M --> D["Catégorie Prédite & Métriques (Acc, F1, SNR)"]
```

---

## 📂 Architecture du Projet

```
LeGrandProjet/
├── pyproject.toml                                # Configuration du projet et dépendances Python (uv)
├── README.md                                     # Documentation détaillée du projet
├── .gitignore                                    # Exclusions Git (fichiers volumineux, venv, cache)
├── Project_Proposal___IFT_7030_TOUAK_DOMENICHINI.pdf # Proposition officielle de projet
├── src/
│   └── clap_spectral_robustness/
│       ├── __init__.py
│       ├── data/                                 # Gestion du jeu de données ESC-50
│       │   ├── __init__.py
│       │   ├── dataset.py                        # Téléchargement, chargement, rééchantillonnage (48 kHz)
│       │   └── prompts.py                        # 50 classes, taxonomie et gabarits de prompts CLAP
│       ├── audio/                                # Traitement du signal audio
│       │   ├── __init__.py
│       │   ├── noise.py                          # Bruit blanc / rose, calibrage précis du SNR et headroom
│       │   ├── spectral_sub.py                   # Soustraction spectrale généralisée (Boll / Berouti)
│       │   └── metrics.py                        # Calculs objectifs : SNR global et Segmental SNR (SegSNR)
│       ├── model/                                # Modèle multimodal CLAP
│       │   ├── __init__.py
│       │   └── clap_classifier.py                # Wrapper CLAP, encodage texte mis en cache, inférence batch
│       ├── experiment/                           # Protocole expérimental
│       │   ├── __init__.py
│       │   ├── tune.py                           # Recherche sur grille (grid search) sur Fold 1
│       │   └── runner.py                         # Banc d'essai complet (Clean, Noisy, Denoised)
│       └── visualization/                        # Graphiques et représentations visuelles
│           ├── __init__.py
│           ├── plots.py                          # Courbes Acc/F1 vs SNR, gains de SNR, taxonomies, matrices
│           └── spectrograms.py                   # Spectrogrammes comparatifs haute résolution
├── scripts/
│   ├── download_data.py                          # Téléchargement et vérification d'ESC-50
│   ├── run_dev_tuning.py                         # Réglage des hyperparamètres sur le jeu dev (Fold 1)
│   ├── run_evaluation.py                         # Exécution du benchmark complet (Folds 2-5)
│   ├── generate_figures.py                       # Génération de tous les graphiques et spectrogrammes
│   └── build_notebooks.py                        # Générateur des carnets Jupyter
├── notebooks/
│   ├── 01_exploration_and_denoising.ipynb        # Exploration audio, injection de bruit & débruitage STFT
│   └── 02_clap_evaluation_analysis.ipynb         # Évaluation CLAP, métriques globales & analyse d'erreurs
├── tests/                                        # Suite de tests automatisés (pytest)
│   ├── test_noise.py                             # Validation des distributions et du SNR de bruitage
│   ├── test_spectral_sub.py                      # Validation du gain SNR de la soustraction spectrale
│   └── test_dataset.py                           # Validation des prompts et de la taxonomie ESC-50
└── outputs/                                      # Résultats sauvegardés
    ├── metrics/                                  # Fichiers CSV et JSON de métriques
    └── figures/                                  # Graphiques et spectrogrammes générés
```

---

## ⚙️ Installation & Environnement (`uv`)

Le projet utilise [`uv`](https://github.com/astral-sh/uv), un gestionnaire d'environnements et de paquets Python ultra-rapide.

### 1. Installation de `uv` (si nécessaire)
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. Initialisation de l'environnement virtuel
Depuis la racine du projet :
```bash
# uv synchronise automatiquement les dépendances définies dans pyproject.toml
uv sync
```

Le projet configure automatiquement un environnement virtuel Python 3.12 avec prise en charge CUDA (GPU RTX) si disponible, ou CPU.

---

## 🚀 Guide d'Exécution

### 1. Téléchargement des données (ESC-50)
Télécharge l'archive officielle d'ESC-50 (~600 Mo) et configure l'arborescence `data/ESC-50/` :
```bash
uv run python scripts/download_data.py
```

### 2. Réglage des hyperparamètres sur le jeu de développement
Explore une grille de valeurs pour $\alpha$ (sur-soustraction), $\beta$ (plancher spectral) et le domaine de soustraction (puissance vs amplitude) sur la partition 1 (Fold 1) :
```bash
# Exemple rapide (2 exemples équilibrés par classe = 100 sons) :
uv run python scripts/run_dev_tuning.py --samples-per-class 2

# Exécution complète sur l'ensemble de Fold 1 (400 sons) :
uv run python scripts/run_dev_tuning.py --samples-per-class 8
```
Les résultats sont enregistrés dans `outputs/metrics/dev_tuning_results.csv`.

Le réglage produit aussi `outputs/metrics/best_denoising_config.json`, sélectionné
sur l'accuracy moyenne des six conditions du jeu de développement. Pour appliquer
ces paramètres figés à l'évaluation, utiliser :

```bash
uv run python scripts/run_evaluation.py --folds 2 3 4 5 --denoising-config outputs/metrics/best_denoising_config.json
```

Ce mode refuse un chevauchement avec les folds de développement et vérifie que le
modèle CLAP est identique. Le fichier `experiment_config.json` conserve les
paramètres de sélection, les descriptions des classes et les fichiers évalués.

**État de validation :** les modules de données sont désormais inclus dans le dépôt.
Le bruit ajouté et le segment de référence utilisent deux flux aléatoires distincts.
Les sorties déjà enregistrées dans les notebooks précèdent cette correction et
doivent être recalculées avant d'être présentées comme résultats de ce protocole.
Les tests locaux de traitement audio et de données passent. Un premier pilote
CLAP réel a été exécuté sur le fold 1. Le réglage sur 100 sons de développement
et l'évaluation finale sur les 1 600 sons des folds 2 à 5 sont terminés ;
le notebook 03 et `outputs/final_evaluation/` contiennent les résultats actuels.
L'accuracy originale est de 85,06 %. Le débruitage apporte +5,44 points en bruit
blanc à 0 dB et -1,69 point en bruit rose à 20 dB. Les quatre autres intervalles
descriptifs à 95 % incluent zéro. Les 29 tests locaux passent.

### Pilote de développement (50 extraits)

```bash
uv run python scripts/run_pilot.py --samples-per-class 1
```

Le script télécharge seulement les WAV sélectionnés, utilise un extrait par classe
du fold 1 et compare les 13 conditions (original, puis bruité/débruité pour les six
combinaisons bruit/SNR). Les fichiers sont enregistrés séparément dans
`outputs/pilot_dev/` : métriques, 650 prédictions, nombres de corrections et de
dégradations appariées, configuration, versions et empreintes des fichiers audio.

Lors du premier essai, l'accuracy sur les sons originaux était de 82 %. Avec les
paramètres fixes alpha=1.5, beta=0.02 en puissance, les résultats étaient :

| Bruit | SNR | Accuracy bruitée | Accuracy débruitée |
|---|---|---|---|
| Blanc | 20 dB | 82 % | 82 % |
| Blanc | 10 dB | 76 % | 80 % |
| Blanc | 0 dB | 64 % | 68 % |
| Rose | 20 dB | 82 % | 78 % |
| Rose | 10 dB | 78 % | 72 % |
| Rose | 0 dB | 68 % | 62 % |

Le SNR s'améliore dans les six cas, sans amélioration systématique de la
classification. Ces chiffres sont exploratoires : un seul extrait par classe,
une graine, aucun réglage préalable des paramètres. Ils ne constituent pas des
résultats de test final. L'inférence a pris environ 148 secondes sur CPU.
Ce pilote a utilisé Python 3.12.10, PyTorch 2.14.0+cpu et Transformers 5.23.0 ;
l'environnement complet verrouillé par `uv.lock` n'a pas encore été validé.

### 3. Évaluation complète sur les partitions de test
Évalue CLAP sur les 3 conditions (Clean, Noisy, Denoised) sur les partitions 2 à 5 avec les hyperparamètres optimaux figés :
```bash
uv run python scripts/run_evaluation.py \
    --folds 2 3 4 5 \
    --alpha 1.5 \
    --beta 0.02 \
    --domain power
```
Options utiles :
- `--samples-per-class 4` : sous-échantillonnage équilibré pour un test rapide (~200 extraits).
- Omis : évaluation exhaustive sur l'ensemble des 1 600 fichiers de test.

### 4. Génération des graphiques & spectrogrammes
Produit les figures publiables dans `outputs/figures/` :
```bash
uv run python scripts/generate_figures.py
```
Graphiques générés :
- `accuracy_f1_vs_snr.png` : Courbes d'exactitude et Macro-F1 selon le SNR (Clean vs Noisy vs Denoised).
- `snr_improvement_bars.png` : Histogrammes des gains $\Delta \text{SNR}$ et $\Delta \text{SegSNR}$.
- `taxonomy_breakdown.png` : Analyse comparative par domaine sonore (Animaux, Nature, Sons humains, etc.).
- `confusion_matrix_noisy_0db.png` : Matrice de confusion normalisée sous fort niveau de bruit.
- `spectrogram_*.png` : Spectrogrammes comparatifs (Clean | Noisy | Denoised).

### 5. Carnets Jupyter interactifs
Pour explorer interactivement les signaux et les résultats :
```bash
uv run jupyter lab
```
Ouvrez :
- `notebooks/01_exploration_and_denoising.ipynb` : Visualisation pas-à-pas du bruitage et de la soustraction spectrale.
- `notebooks/02_clap_evaluation_analysis.ipynb` : Analyse approfondie des prédictions de CLAP.

---

## 🧮 Algorithme de Soustraction Spectrale

Soit le signal temporel bruité $y[n] = s[n] + d[n]$. Sa transformée de Fourier à court terme (STFT) s'écrit :
$$Y(k, m) = |Y(k, m)| e^{j \phi_Y(k, m)}$$

À partir d'un segment indépendant de bruit stationnaire $d_{\text{ref}}[n]$, nous estimons la densité spectrale moyenne du bruit $\overline{|D(k)|^\gamma}$.

La soustraction spectrale généralisée (Boll, 1979 ; Berouti et al., 1979) estime le module du signal utile par :
$$|\hat{S}(k, m)|^\gamma = \max\left( |Y(k, m)|^\gamma - \alpha \overline{|D(k)|^\gamma}, \; \beta |Y(k, m)|^\gamma \right)$$

où :
- $\gamma = 2$ correspond à la soustraction de puissance, $\gamma = 1$ à la soustraction d'amplitude.
- $\alpha \ge 1$ est le **facteur de sur-soustraction** (compense les fluctuations aléatoires du bruit).
- $\beta \in [0.001, 0.1]$ est le **plancher spectral** (évite l'apparition de zéros spectraux responsables du « bruit musical »).

Le signal temporel $\hat{s}[n]$ est synthétisé par transformée de Fourier inverse à court terme (iSTFT) en conservant la phase originale $\phi_Y(k, m)$ :
$$\hat{S}(k, m) = |\hat{S}(k, m)| e^{j \phi_Y(k, m)} \quad \xrightarrow{\text{iSTFT}} \quad \hat{s}[n]$$

---

## 📊 Métriques de Performance

1. **Exactitude globale (*Accuracy*) :** proportion d'enregistrements correctement prédits par CLAP.
2. **Macro-F1 :** moyenne non pondérée des scores F1 par catégorie (50 classes).
3. **SNR global (dB) :**
   $$\text{SNR} = 10 \log_{10} \left( \frac{\sum s[n]^2}{\sum (s[n] - \hat{s}[n])^2 + \epsilon} \right)$$
4. **Segmental SNR (SegSNR en dB) :** moyenne des SNR calculés sur des fenêtres locales courtes, avec seuillage pour éviter les biais sur les silences.
5. **Gain de restauration :** $\Delta \text{SNR} = \text{SNR}_{\text{débruité}} - \text{SNR}_{\text{bruité}}$.

---

## 🧪 Tests Unitaires

Le projet inclut une suite de tests unitaires vérifiant rigoureusement le traitement du signal et les données :
```bash
uv run pytest -v
```

Tests validés :
- Propriétés statistiques du bruit blanc (moyenne nulle, variance unitaire).
- Densité spectrale $1/f$ du bruit rose.
- Précision du calibrage de SNR ($20$, $10$ et $0$ dB) et contrôle de la saturation (*clipping*).
- Indépendance du segment de bruit de référence.
- Gain en SNR mesurable ($> 2$ dB) de la soustraction spectrale sur signaux harmoniques.
- Cohérence de la taxonomie et des gabarits de prompts d'ESC-50.

---

## Évaluation finale et présentation du 2 décembre

L'expérience de présentation utilise une grille déclarée avant le test :
alpha dans `{1, 2}`, beta dans `{0.02, 0.05}`, soustraction de puissance.
La sélection porte sur 100 sons équilibrés du fold 1, selon l'accuracy moyenne
des six conditions. La configuration sélectionnée est ensuite figée pour les
1 600 sons des folds 2 à 5. Les quatre configurations ne sont pas réévaluées
sur le test pour en choisir une autre.

```bash
uv run python scripts/run_presentation_experiment.py
uv run python scripts/analyze_final_evaluation.py
uv run python scripts/prepare_presentation_materials.py
uv run python scripts/build_final_notebook.py
```

Le calcul sauvegarde les prédictions tous les 100 extraits et peut reprendre
les lots terminés. Les graines sont conservées exactement entre le calcul par
lots et le calcul en une seule fois. Les métriques finales sont recalculées sur
les 1 600 prédictions de chaque condition, sans moyenner les macro-F1 des lots.

Les analyses se trouvent dans `outputs/final_evaluation/`. Les intervalles
des gains d'accuracy utilisent 4 000 réplications bootstrap appariées, regroupées
par source originale. Ils sont descriptifs, pour une seule graine de bruit.
Les comparaisons par classe conservent les six conditions séparément et les
exemples qualitatifs sont explicitement illustratifs.

Le notebook `notebooks/03_final_evaluation_presentation.ipynb` est le support
d'analyse finale. Les anciennes sorties enregistrées dans les notebooks 01 et
02 restent des illustrations préliminaires.

Les supports prêts à relire se trouvent dans `outputs/presentation/` après
génération : PowerPoint éditable, PDF, abstract, notes orales et préparation aux
questions. L'exposé prévoit neuf diapositives en dix minutes et une annexe
masquée dans le PowerPoint pour la discussion. Leur export utilise le runtime
de présentation fourni avec Codex, distinct de l'environnement Python `uv`.

## 📚 Références

1. **Y. Wu et al.** (2022). *Large-scale Contrastive Language-Audio Pretraining with Feature Fusion and Keyword-to-Caption Augmentation*. [arXiv:2211.06687](https://arxiv.org/abs/2211.06687).
2. **S. F. Boll** (1979). *Suppression of Acoustic Noise in Speech Using Spectral Subtraction*. IEEE Transactions on Acoustics, Speech, and Signal Processing, 27(2), 113–120.
3. **M. Berouti, R. Schwartz, and J. Makhoul** (1979). *Enhancement of speech corrupted by acoustic noise*. IEEE ICASSP, 208–211.
4. **T. Vo, S. Zaheer, and C. Y. Park** (2026). *Drift-Augmented Scoring: Text-Derived Noise Robustness for Zero-Shot Audio-Language Classification*. [arXiv:2606.04844](https://arxiv.org/abs/2606.04844).
5. **K. J. Piczak** (2015). *ESC: Dataset for Environmental Sound Classification*. Proceedings of the 23rd ACM International Conference on Multimedia, 1015–1018.
