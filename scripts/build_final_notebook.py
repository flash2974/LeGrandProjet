"""Create and execute a notebook tied exclusively to the held-out final results."""

import base64
import contextlib
import io
import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', str(Path('tmp/matplotlib_notebook').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    def cell(kind, text):
        result=dict(cell_type=kind,metadata={},source=text.strip().splitlines(keepends=True))
        if kind=='code':result.update(execution_count=None,outputs=[])
        return result
    cells=[
        cell('markdown','''# Évaluation finale de CLAP sur ESC-50
Tony Touak et Nathan Domenichini — IFT 7030

Ce notebook analyse exclusivement les résultats des **1 600 sons des folds 2 à 5**.
La configuration est sélectionnée sur 100 sons équilibrés du fold 1 puis figée.
Les anciennes sorties des notebooks 01 et 02 sont des résultats préliminaires et ne servent pas à cette analyse.
Les prédictions et les résultats de développement restent consultables dans `outputs/final_evaluation/`.
'''),
        cell('code','''import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

results = Path("../outputs/final_evaluation")
summary = pd.read_csv(results / "summary_metrics.csv")
predictions = pd.read_csv(results / "detailed_predictions.csv")
paired = pd.read_csv(results / "paired_condition_analysis.csv")
classes = pd.read_csv(results / "per_class_analysis.csv")
configuration = json.loads((results / "experiment_config.json").read_text())
assert len(predictions) == 20800
assert predictions.filename.nunique() == 1600
assert set(predictions.fold) == {2, 3, 4, 5}
print("Configuration figée :", configuration["selected_configuration"])
display(summary)
'''),
        cell('markdown','''## Performances globales
Les versions bruitées et débruitées sont appariées. Les cinquante descriptions et les poids du modèle restent identiques.
L’accuracy et le macro-F1 sont recalculés sur l’ensemble des 1 600 prédictions de chaque condition, sans moyenner les scores de lots.
'''),
        cell('code','''fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
clean = summary[summary.condition == "clean"].iloc[0]
for column, noise in enumerate(["white", "pink"]):
    for row, metric in enumerate(["accuracy", "macro_f1"]):
        ax = axes[row, column]
        for condition, color in [("noisy", "#C35E28"), ("denoised", "#126C9C")]:
            subset = summary[(summary.noise_type == noise) & (summary.condition == condition)].sort_values("snr_db")
            ax.plot(subset.snr_db, 100 * subset[metric], "o-", color=color, label=condition)
        ax.axhline(100 * clean[metric], color="gray", linestyle="--", label="original")
        ax.set_title(("Bruit blanc" if noise == "white" else "Bruit rose") + " : " + metric)
        ax.set_ylim(0, 100)
        ax.set_xticks([0, 10, 20])
        ax.set_xlim(21, -1)
        ax.set_xlabel("SNR cible (dB)")
        ax.set_ylabel("Score (%)")
        ax.grid(alpha=.2)
        ax.legend()
fig.tight_layout()
plt.show()
'''),
        cell('markdown','''## Gain acoustique et gain de reconnaissance
Les intervalles à 95 % viennent de 4 000 réplications bootstrap appariées, regroupées par identifiant de source originale (`src_file`).
Ils décrivent l’incertitude d’échantillonnage pour une seule réalisation de bruit par extrait, et pas la variabilité entre graines.
Ces intervalles sont descriptifs et ne constituent pas une correction pour les six comparaisons simultanées.
'''),
        cell('code','''display(paired)
fig, ax = plt.subplots(figsize=(9, 5))
for _, row in paired.iterrows():
    color = "#126C9C" if row.noise_type == "white" else "#C35E28"
    ax.vlines(row.mean_snr_gain, row.ci_low_pp, row.ci_high_pp, color=color)
    ax.scatter(row.mean_snr_gain, row.delta_accuracy_pp, color=color)
    ax.annotate(f"{row.noise_type} {row.snr_db:g} dB",
                (row.mean_snr_gain, row.delta_accuracy_pp), xytext=(5, 7), textcoords="offset points", fontsize=9)
ax.axhline(0, color="gray", linestyle="--")
ax.set_xlabel("Gain moyen de SNR après débruitage (dB)")
ax.set_ylabel("Gain d’accuracy (points de pourcentage)")
ax.grid(alpha=.2)
fig.tight_layout()
plt.show()
'''),
        cell('markdown','''## Analyse descriptive par classe
Chaque classe comprend 32 enregistrements de test. La carte montre les six conditions séparément.
Les six versions d’un même enregistrement ne constituent pas six observations indépendantes.
Cette analyse sert à décrire les écarts, sans attribuer automatiquement un mécanisme aux familles de sons.
'''),
        cell('code','''matrix = classes.pivot(index="category_noisy", columns=["noise_type", "target_snr_db"], values="delta_accuracy") * 100
fig, ax = plt.subplots(figsize=(10, 13))
limit = max(1, np.abs(matrix.to_numpy()).max())
image = ax.imshow(matrix, aspect="auto", cmap="RdBu", vmin=-limit, vmax=limit)
ax.set_xticks(range(len(matrix.columns)), [f"{noise} {snr:g} dB" for noise, snr in matrix.columns], rotation=35, ha="right")
ax.set_yticks(range(len(matrix)), matrix.index.str.replace("_", " "))
ax.set_title("Accuracy débruitée moins accuracy bruitée, par classe")
fig.colorbar(image, ax=ax, label="Différence (points)")
fig.tight_layout()
plt.show()
display(classes.groupby("category_noisy").agg(mean_delta_accuracy=("delta_accuracy", "mean"),
                                                   mean_snr_gain=("snr_gain", "mean")).sort_values("mean_delta_accuracy"))
'''),
        cell('markdown','''## Confusions fréquentes
Les lignes suivantes comptent les erreurs de catégorie à 0 dB. Les noms de classes correspondent aux étiquettes officielles d’ESC-50.
Les résultats bruités et débruités restent séparés.
'''),
        cell('code','''confusions = pd.read_csv(results / "top_confusions.csv")
display(confusions[confusions.target_snr_db == 0].groupby(["noise_type", "condition"]).head(5))
'''),
        cell('markdown','''## Stabilité entre folds
Les scores par fold complètent l’agrégation globale. Ils ne sont pas utilisés pour sélectionner un autre réglage.
'''),
        cell('code','''folds = pd.read_csv(results / "per_fold_accuracy.csv")
display(folds)
'''),
        cell('markdown','''## Exemples qualitatifs
Deux cas illustratifs à 0 dB : une correction et une détérioration de prédiction, chacune avec un gain de SNR positif.
La sélection est faite après analyse, près du gain SNR médian des candidats de chaque groupe. Elle n’est pas représentative de leur fréquence.

### Prédiction corrigée
![Spectrogrammes du cas corrigé](../outputs/final_evaluation/examples/helped_spectrograms.png)
[Original](../outputs/final_evaluation/examples/helped_original.wav) — [Bruité](../outputs/final_evaluation/examples/helped_bruite.wav) — [Débruité](../outputs/final_evaluation/examples/helped_debruite.wav)

### Prédiction détériorée
![Spectrogrammes du cas détérioré](../outputs/final_evaluation/examples/hurt_spectrograms.png)
[Original](../outputs/final_evaluation/examples/hurt_original.wav) — [Bruité](../outputs/final_evaluation/examples/hurt_bruite.wav) — [Débruité](../outputs/final_evaluation/examples/hurt_debruite.wav)
'''),
        cell('code','''display(pd.DataFrame(json.loads((results / "illustrative_examples.json").read_text())))
'''),
        cell('markdown','''## Limites et références
Une seule graine de bruit, un checkpoint CLAP, un gabarit textuel et deux bruits synthétiques stationnaires.
Une référence de bruit représentative est supposée disponible. Les effets observés ne prouvent pas un mécanisme causal lié aux transitoires.
Le recouvrement éventuel avec les données de préentraînement n’a pas été audité.

CLAP : https://arxiv.org/abs/2211.06687

ESC-50 : https://github.com/karolpiczak/ESC-50

Soustraction spectrale : Boll (1979), DOI 10.1109/TASSP.1979.1163209
''')]
    nb=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python',version='3.12')),cells=cells)
    figures=Path('outputs/final_evaluation/figures');figures.mkdir(exist_ok=True)
    target=Path('notebooks/03_final_evaluation_presentation.ipynb')
    original=Path.cwd();env={};active=[];execution=0;figure_count=0
    def display(value):
        html=value.to_html(index=False) if hasattr(value,'to_html') else '<pre>'+str(value)+'</pre>'
        active.append(dict(output_type='display_data',metadata={},data={'text/html':[html],'text/plain':[str(value)]}))
    def show():
        nonlocal figure_count
        for num in plt.get_fignums():
            figure_count+=1;figure=plt.figure(num);buffer=io.BytesIO()
            figure.savefig(buffer,format='png',dpi=110,bbox_inches='tight')
            (original/figures/f'analysis_{figure_count}.png').write_bytes(buffer.getvalue())
            active.append(dict(output_type='display_data',metadata={},data={'image/png':base64.b64encode(buffer.getvalue()).decode(),'text/plain':['Figure']}))
        plt.close('all')
    env['display']=display;plt.show=show
    try:
        os.chdir('notebooks')
        for c in cells:
            if c['cell_type']!='code':continue
            execution+=1;active=[];stream=io.StringIO()
            with contextlib.redirect_stdout(stream):exec(''.join(c['source']),env)
            c['execution_count']=execution;c['outputs']=active
            if stream.getvalue():c['outputs'].insert(0,dict(output_type='stream',name='stdout',text=stream.getvalue().splitlines(keepends=True)))
    finally:os.chdir(original)
    target.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    print(f'Executed {execution} code cells, saved {figure_count} figures: {target}')


if __name__=='__main__':main()
