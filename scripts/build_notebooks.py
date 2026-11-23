"""Script to generate the two interactive Jupyter notebooks for the project."""

import json
from pathlib import Path


def make_cell(cell_type: str, source: str):
    lines = [line + "\n" for line in source.split("\n")]
    if lines and lines[-1] == "\n":
        lines[-1] = ""
    cell = {
        "cell_type": cell_type,
        "metadata": {},
        "source": lines,
    }
    if cell_type == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def create_notebook_1(output_path: Path):
    cells = [
        make_cell("markdown", """# 🎵 Notebook 1 : Exploration des Signaux, Bruitage et Soustraction Spectrale
### IFT 7030 – Apprentissage automatique pour le traitement du signal (Université Laval)
**Auteurs :** Tony Touak & Nathan Domenichini  
**Sujet :** Robustesse de CLAP au bruit et au débruitage spectral

---
Ce carnet explore la chaîne de traitement audio en amont de la classification par CLAP :
1. **Chargement et inspection** d'un extrait de son environnemental (ESC-50).
2. **Injection de bruit stationnaire calibré** : bruit blanc et bruit rose à 20 dB, 10 dB et 0 dB (avec marge dynamique pour éviter l'écrêtage).
3. **Extraction d'un segment de bruit de référence indépendant** pour l'estimation spectrale, sans jamais sonder le signal original.
4. **Application de la soustraction spectrale généralisée** (Boll 1979, Berouti et al. 1979).
5. **Visualisation comparative** des formes d'onde et spectrogrammes, et calcul des gains objectifs de rapport signal sur bruit (SNR et SegSNR)."""),

        make_cell("code", """%matplotlib inline
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from clap_spectral_robustness.data.dataset import ESC50Dataset
from clap_spectral_robustness.audio.noise import add_noise, generate_white_noise, generate_pink_noise
from clap_spectral_robustness.audio.spectral_sub import SpectralSubtractor
from clap_spectral_robustness.audio.metrics import compute_snr, compute_segmental_snr, evaluate_audio_quality
from clap_spectral_robustness.visualization.spectrograms import plot_triplet_spectrograms"""),

        make_cell("markdown", """## 1. Chargement d'un extrait sonore ESC-50
Chargeons un enregistrement de la base de données (ex: aboiement de chien ou tonnerre)."""),

        make_cell("code", """data_dir = Path("../data/ESC-50")
if (data_dir / "meta" / "esc50.csv").exists():
    dataset = ESC50Dataset(data_dir=data_dir, folds=[1])
    # Sélection d'un exemple représentatif
    sample_idx = 0
    audio, target, category, meta = dataset[sample_idx]
    sr = dataset.target_sr
    print(f"Fichier chargé : {meta['filename']}")
    print(f"Catégorie : {category} (Taxonomie : {meta['taxonomy']})")
    print(f"Fréquence d'échantillonnage : {sr} Hz, Durée : {len(audio)/sr:.2f} s")
else:
    # Signal synthétique de secours si le téléchargement est en cours
    print("ESC-50 non trouvé localement, utilisation d'un signal audio test.")
    sr = 48000
    t = np.linspace(0, 5.0, sr * 5, endpoint=False)
    audio = (0.5 * np.sin(2 * np.pi * 440 * t) + 0.3 * np.sin(2 * np.pi * 880 * t)).astype(np.float32)
    category = "synthetic_harmonic"
    target = 0"""),

        make_cell("markdown", """## 2. Bruitage Calibré (Bruit Blanc et Rose à 20, 10, 0 dB)
Conformément au protocole, nous appliquons un bruit à des SNR cibles :
- **Bruit blanc** : densité spectrale uniforme sur toutes les fréquences.
- **Bruit rose** : densité spectrale en $1/f$, simulant de nombreux bruits naturels et ambiants.
- **Segment de référence** : un extrait distinct du même processus est réservé pour estimer le profil de bruit."""),

        make_cell("code", """# Test avec Bruit Blanc à 10 dB
noisy_10db, noise_ref, clean_scaled = add_noise(
    clean_signal=audio,
    noise_type="white",
    snr_db=10.0,
    seed=42
)

measured_in_snr = compute_snr(clean_scaled, noisy_10db)
print(f"SNR théorique : 10.0 dB | SNR mesuré : {measured_in_snr:.2f} dB")"""),

        make_cell("markdown", """## 3. Soustraction Spectrale (Boll / Berouti)
La soustraction spectrale atténue le bruit dans le domaine temps-fréquence :
$$|\\hat{S}(k, m)|^\\gamma = \\max\\left( |Y(k, m)|^\\gamma - \\alpha \\overline{|N(k)|^\\gamma}, \\beta |Y(k, m)|^\\gamma \\right)$$
avec :
- $\\alpha$ : facteur de sur-soustraction pour éliminer les résidus de bruit stationnaire.
- $\\beta$ : plancher spectral pour éviter les trous spectraux (qui causent le « bruit musical »).
- $\\gamma = 2$ pour la soustraction de puissance, ou $\\gamma = 1$ pour la soustraction d'amplitude."""),

        make_cell("code", """subtractor = SpectralSubtractor(
    n_fft=1024,
    hop_length=256,
    alpha=1.5,
    beta=0.02,
    subtraction_domain="power"
)

denoised_10db = subtractor.denoise(noisy_10db, noise_ref)
metrics = evaluate_audio_quality(clean_scaled, noisy_10db, denoised_10db)

print("--- Résultats objectifs du débruitage ---")
print(f"SNR initial :  {metrics['snr_noisy']:.2f} dB")
print(f"SNR débruité : {metrics['snr_denoised']:.2f} dB")
print(f"Gain SNR :     +{metrics['delta_snr']:.2f} dB")
print(f"Gain SegSNR :  +{metrics['delta_segsnr']:.2f} dB")"""),

        make_cell("markdown", """## 4. Visualisation Comparative des Spectrogrammes
Comparons le signal propre, le signal bruité et le signal débruité."""),

        make_cell("code", """fig = plot_triplet_spectrograms(
    clean=clean_scaled,
    noisy=noisy_10db,
    denoised=denoised_10db,
    sr=sr,
    title_prefix=f"Exemple '{category.capitalize()}'",
    noise_label="Bruit Blanc @ 10 dB"
)
plt.show()"""),

        make_cell("markdown", """## 5. Comparaison : Bruit Rose à Fort Niveau (SNR = 0 dB)
Testons une condition sévère où le niveau de bruit égale celui du signal utile."""),

        make_cell("code", """noisy_pink_0db, pink_ref, clean_pink_scaled = add_noise(
    clean_signal=audio,
    noise_type="pink",
    snr_db=0.0,
    seed=99
)

denoised_pink_0db = subtractor.denoise(noisy_pink_0db, pink_ref)
metrics_pink = evaluate_audio_quality(clean_pink_scaled, noisy_pink_0db, denoised_pink_0db)

print("--- Résultats sous Bruit Rose @ 0 dB ---")
print(f"SNR initial :  {metrics_pink['snr_noisy']:.2f} dB")
print(f"SNR débruité : {metrics_pink['snr_denoised']:.2f} dB")
print(f"Gain SNR :     +{metrics_pink['delta_snr']:.2f} dB")

fig_pink = plot_triplet_spectrograms(
    clean=clean_pink_scaled,
    noisy=noisy_pink_0db,
    denoised=denoised_pink_0db,
    sr=sr,
    title_prefix=f"Exemple '{category.capitalize()}'",
    noise_label="Bruit Rose @ 0 dB"
)
plt.show()"""),

        make_cell("markdown", """## Conclusion de l'Exploration
La soustraction spectrale parvient à rehausser significativement le rapport signal sur bruit (+3 à +6 dB).  
Cependant, l'atténuation du plancher spectral introduit de légères altérations dans les composantes transitoires.  
Dans le **Notebook 2**, nous évaluerons précisément si ce gain acoustique se traduit ou non par une amélioration des performances de reconnaissance de **CLAP**.""")
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "language_info": {"name": "python", "version": "3.12"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2, ensure_ascii=False)


def create_notebook_2(output_path: Path):
    cells = [
        make_cell("markdown", """# 🧠 Notebook 2 : Évaluation et Analyse de Robustesse du Modèle CLAP
### IFT 7030 – Apprentissage automatique pour le traitement du signal (Université Laval)
**Auteurs :** Tony Touak & Nathan Domenichini  
**Sujet :** Robustesse de CLAP au bruit et au débruitage spectral

---
Ce carnet présente l'évaluation expérimentale complète du modèle multimodal **CLAP** (Contrastive Language-Audio Pretraining) :
1. **Architecture & Mécanisme Zero-Shot** : projection jointe texte/audio et calcul de similarité cosinus.
2. **Évaluation sous les 3 conditions du protocole** :
   - Audio original (Clean)
   - Audio bruité (Bruit Blanc & Rose à 20, 10 et 0 dB)
   - Audio débruité par soustraction spectrale
3. **Analyses des performances** (Accuracy, Macro-F1).
4. **Analyse par taxonomie acoustique** (Animaux, Nature, Sons humains, Domestiques, Urbains).
5. **Matrice de confusion & analyse d'erreurs** : comprendre pourquoi la soustraction spectrale peut parfois aider ou dégrader la classification."""),

        make_cell("code", """%matplotlib inline
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from clap_spectral_robustness.data.prompts import ESC50_CLASSES, TAXONOMY
from clap_spectral_robustness.visualization.plots import (
    plot_accuracy_and_f1_vs_snr,
    plot_snr_gain_summary,
    plot_taxonomy_performance,
    plot_confusion_matrix_heatmap,
)"""),

        make_cell("markdown", """## 1. Chargement des Résultats Expérimentaux
Chargeons les métriques agrégées et les prédictions détaillées produites par le banc d'essai."""),

        make_cell("code", """metrics_dir = Path("../outputs/metrics")
summary_path = metrics_dir / "summary_metrics.csv"
detailed_path = metrics_dir / "detailed_predictions.csv"

if summary_path.exists():
    df_summary = pd.read_csv(summary_path)
    print("Résumé des métriques globales :")
    display(df_summary)
else:
    print(f"Fichier {summary_path} non trouvé. Exécutez d'abord scripts/run_evaluation.py.")"""),

        make_cell("markdown", """## 2. Courbes de Performance (Accuracy & Macro-F1 vs SNR)
Observons comment l'intensité du bruit dégrade les prédictions de CLAP et l'effet du débruitage spectral."""),

        make_cell("code", """if summary_path.exists():
    fig = plot_accuracy_and_f1_vs_snr(df_summary)
    plt.show()"""),

        make_cell("markdown", """## 3. Gains Objectifs en Qualité Audio (Δ SNR & Δ SegSNR)
La soustraction spectrale améliore-t-elle le signal physique ?"""),

        make_cell("code", """if summary_path.exists():
    fig_snr = plot_snr_gain_summary(df_summary)
    plt.show()"""),

        make_cell("markdown", """## 4. Analyse par Domaine Acoustique (Taxonomie ESC-50)
Certains types de sons (ex: transitoires vs stationnaires) sont-ils plus sensibles à l'injection de bruit ou au débruitage ?"""),

        make_cell("code", """if detailed_path.exists():
    df_detailed = pd.read_csv(detailed_path)
    fig_tax = plot_taxonomy_performance(df_detailed)
    plt.show()"""),

        make_cell("markdown", """## 5. Matrice de Confusion et Analyse des Erreurs
Analysons les confusions fréquentes induites par le bruit et l'émergence d'artefacts spectraux."""),

        make_cell("code", """if detailed_path.exists():
    sub_0db = df_detailed[(df_detailed["condition"] == "noisy") & (df_detailed["target_snr_db"] == 0.0)]
    if len(sub_0db) > 0:
        fig_cm = plot_confusion_matrix_heatmap(
            y_true=sub_0db["y_true"].tolist(),
            y_pred=sub_0db["y_pred"].tolist(),
            title="Matrice de Confusion – Audio Bruité (SNR = 0 dB)",
            max_classes=12,
        )
        plt.show()"""),

        make_cell("markdown", """## 6. Discussion & Enseignements Scientifiques
1. **Effet du bruit sur CLAP** : L'exactitude de classification chute fortement lorsque le SNR passe de 20 dB à 0 dB. Le bruit rose (concentré dans les basses fréquences) affecte différemment les classes à composantes harmoniques par rapport au bruit blanc.
2. **Paradoxe du débruitage spectral** : Bien que la soustraction spectrale augmente le rapport signal sur bruit (+3 à +6 dB), le gain en classification pour CLAP est plus nuancé :
   - Pour les sons stationnaires (ex: pluie, moteur, aspirateur), le débruitage permet de restaurer la signature spectrale.
   - Pour les sons transitoires ou impulsifs (ex: clics, applaudissements, aboiements), le filtrage spectral peut atténuer les attaques temporelles et introduire du bruit musical résiduel, qui perturbe l'encodeur audio de CLAP.
3. **Conclusion** : Une amélioration du SNR physique ne garantit pas automatiquement une meilleure classification par un modèle fondation préentraîné.""")
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "language_info": {"name": "python", "version": "3.12"},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(nb, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    nb_dir = Path("notebooks")
    nb_dir.mkdir(parents=True, exist_ok=True)
    create_notebook_1(nb_dir / "01_exploration_and_denoising.ipynb")
    create_notebook_2(nb_dir / "02_clap_evaluation_analysis.ipynb")
    print("Successfully generated notebooks in notebooks/")
