"""Prepare verified qualitative examples, abstract and rehearsal questions."""

import json
import os
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR', str(Path('tmp/matplotlib_presentation').resolve()))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import stft
import soundfile as sf

from clap_spectral_robustness.audio.noise import add_noise
from clap_spectral_robustness.audio.spectral_sub import SpectralSubtractor
from clap_spectral_robustness.audio.metrics import compute_snr
from clap_spectral_robustness.data.dataset import ESC50Dataset
from clap_spectral_robustness.data.prompts import ESC50_CLASSES


def main():
    root=Path('outputs/final_evaluation')
    data=json.loads((root/'presentation_data.json').read_text())
    cfg=json.loads((root/'best_denoising_config.json').read_text())
    dataset=ESC50Dataset('data/ESC-50',folds=[2,3,4,5])
    index_by_name={row['filename']:i for i,row in enumerate(dataset.metadata)}
    subtractor=SpectralSubtractor(alpha=cfg['alpha'],beta=cfg['beta'],subtraction_domain=cfg['domain'])
    examples=root/'examples';examples.mkdir(exist_ok=True)
    plt.rcParams.update({'font.family':'Arial','font.size':16})
    demo_segments=[]
    for e in data['examples']:
        index=index_by_name[e['filename']]
        clean,*_=dataset[index]
        noisy,reference,scaled=add_noise(clean,e['noise_type'],e['snr_db'],seed=42+index*1000)
        denoised=subtractor.denoise(noisy,reference)
        assert np.isclose(compute_snr(scaled,denoised)-compute_snr(scaled,noisy),e['snr_gain'],atol=1e-5)
        arrays=[scaled,noisy,denoised]
        demo_segments.extend([noisy,denoised])
        for label,audio in zip(['original','bruite','debruite'],arrays):
            sf.write(examples/f'{e["outcome"]}_{label}.wav',audio,48000,subtype='FLOAT')
        spectra=[]
        for audio in arrays:
            f,t,z=stft(audio,fs=48000,nperseg=1024,noverlap=768)
            spectra.append(np.abs(z))
        reference_level=max(a.max() for a in spectra)
        fig,axes=plt.subplots(1,3,figsize=(16,2.45),sharey=True)
        labels=[f'Original : {e["pred_original_name"].replace("_"," ")}',f'Bruité : {ESC50_CLASSES[e["pred_noisy"]].replace("_"," ")}',
                f'Débruité : {ESC50_CLASSES[e["pred_denoised"]].replace("_"," ")}']
        for ax,magnitude,label in zip(axes,spectra,labels):
            image=ax.pcolormesh(t,f/1000,20*np.log10(np.maximum(magnitude,1e-10)/reference_level),
                                cmap='magma',vmin=-80,vmax=0,rasterized=True,shading='auto')
            ax.set_ylim(0,12);ax.set_xlim(0,5);ax.set_title(label,fontsize=16)
            ax.set_xlabel('Temps (s)',fontsize=13)
            ax.tick_params(labelsize=12)
        axes[0].set_ylabel('Fréquence (kHz)',fontsize=13)
        fig.subplots_adjust(left=.055,right=.91,bottom=.25,top=.83,wspace=.13)
        color_ax=fig.add_axes([.92,.25,.012,.58])
        fig.colorbar(image,cax=color_ax,label='dB')
        fig.savefig(examples/f'{e["outcome"]}_spectrograms.png',dpi=150,facecolor='white')
        plt.close(fig)
    dev=pd.read_csv(root/'dev_ablation_summary.csv')
    fig,ax=plt.subplots(figsize=(9,5))
    for _,row in dev.iterrows():
        color='#126C9C' if row.alpha==1 else '#C35E28'
        ax.scatter(row.mean_snr_gain,row.delta_accuracy_pp,s=90,color=color)
        offset=(8,-20) if row.beta==.02 else (8,12)
        ax.annotate(f'α={row.alpha:g}, β={row.beta:g}',(row.mean_snr_gain,row.delta_accuracy_pp),
                    xytext=offset,textcoords='offset points',fontsize=13)
    ax.axhline(0,color='gray',linestyle='--');ax.set_ylim(-6,1);ax.set_xlim(2.5,5.5)
    ax.set_xlabel('Gain moyen de SNR (dB)');ax.set_ylabel('Gain moyen d’accuracy (points)')
    ax.set_title('Développement : 100 sons, six conditions');ax.grid(alpha=.2)
    fig.tight_layout();(root/'figures').mkdir(exist_ok=True)
    fig.savefig(root/'figures/development_ablation.png',dpi=150)
    plt.close(fig)
    out=Path('outputs/presentation');out.mkdir(exist_ok=True)
    assert len(demo_segments)==4
    sf.write(examples/'Demo_audio_20s.wav',np.concatenate(demo_segments),48000,subtype='PCM_16')
    clean=next(r for r in data['summary'] if r['condition']=='clean')
    best=max(data['paired'],key=lambda r:r['delta_accuracy_pp'])
    worst=min(data['paired'],key=lambda r:r['delta_accuracy_pp'])
    noise=lambda n:'blanc' if n=='white' else 'rose'
    abstract=(
        'Robustesse de CLAP au bruit et au débruitage spectral\n'
        'Tony Touak et Nathan Domenichini — IFT 7030, Université Laval\n\n'
        'Nous étudions l’effet du bruit et de la soustraction spectrale sur la classification '
        'd’événements sonores par CLAP, sans réentraînement du modèle. Nous utilisons ESC-50 '
        'et gardons les descriptions textuelles et les poids identiques dans toutes les conditions. '
        'Quatre configurations de débruitage sont comparées sur 100 extraits équilibrés du fold 1. '
        f'La configuration retenue (alpha={cfg["alpha"]}, beta={cfg["beta"]}, domaine puissance) '
        'est ensuite figée avant l’évaluation des 1 600 extraits des folds 2 à 5. '
        'Les mêmes sons sont évalués à l’état original, avec un bruit blanc ou rose à 20, 10 et 0 dB, '
        'puis après débruitage, soit 20 800 prédictions de test. '
        f'L’accuracy sur les sons originaux est de {clean["accuracy"]*100:.2f} %. '
        f'Les écarts après débruitage vont de {worst["delta_accuracy_pp"]:+.2f} points '
        f'(bruit {noise(worst["noise_type"])} à {worst["snr_db"]:.0f} dB) '
        f'à {best["delta_accuracy_pp"]:+.2f} points '
        f'(bruit {noise(best["noise_type"])} à {best["snr_db"]:.0f} dB). '
        'L’analyse appariée, les résultats par classe et des exemples acoustiques permettent '
        'de distinguer l’amélioration de la reconstruction de celle de la reconnaissance. '
        'L’étude reste limitée à un checkpoint CLAP, deux bruits stationnaires synthétiques '
        'et une graine de bruit.\n')
    (out/'Abstract_francais.txt').write_text(abstract,encoding='utf-8')
    qa='''PRÉPARATION AUX QUESTIONS — Tony Touak et Nathan Domenichini

Pourquoi CLAP ?
Il permet de comparer un son à des descriptions textuelles sans entraîner un classifieur sur ESC-50. Nous conservons les descriptions et les poids pour isoler l’effet du prétraitement audio.

Pourquoi ne pas évaluer les cinq folds ensemble ?
Le fold 1 sert au choix des paramètres. Les folds 2 à 5 restent séparés pour l’évaluation finale. Les 300 sons inutilisés du fold 1 ne deviennent pas des données de test.

Comment les paramètres sont-ils choisis ?
Quatre configurations fixées à l’avance, alpha dans {1,2}, beta dans {0.02,0.05}, soustraction de puissance. Le critère est l’accuracy moyenne sur six conditions de développement. Un seul réglage global est ensuite appliqué au test.

Le débruiteur a-t-il accès au son propre ?
Non. Le son propre sert au dosage contrôlé du bruit, à l’évaluation du SNR et à l’illustration. Le débruiteur reçoit le son bruité et une référence de bruit distincte, générée par un flux aléatoire indépendant. Nous supposons un bruit stationnaire et une référence représentative.

Pourquoi SNR et accuracy peuvent-ils évoluer différemment ?
Le SNR mesure l’erreur de reconstruction dans le domaine temporel. CLAP décide à partir de représentations apprises. Une amélioration du premier critère n’impose donc pas celle du second. Une atténuation d’indices utiles ou des artefacts sont des explications possibles, pas des mécanismes causalement démontrés ici.

Les différences sont-elles fiables ?
Nous comparons les mêmes 1 600 sons. Les intervalles à 95 % sont obtenus avec 4 000 réplications bootstrap appariées regroupées par source originale. Les résultats par classe et les exemples restent exploratoires. Une graine unique ne quantifie pas la variabilité entre réalisations de bruit.

Pourquoi ces exemples ?
Ils illustrent une correction et une détérioration malgré un gain de SNR. Ils sont choisis à 0 dB parmi les changements appariés, près du gain SNR médian de chaque groupe. Leur fréquence réelle est donnée par les tableaux globaux.

Le signal original est-il réellement sans bruit ?
Le terme propre désigne ici l’enregistrement ESC-50 original. Il peut déjà contenir un fond sonore. Le SNR mesure la perturbation et la reconstruction par rapport à cet original, pas la séparation parfaite d’un événement et de son ambiance.

Quelle est votre contribution ?
Une étude contrôlée et reproductible de la relation entre débruitage spectral et reconnaissance par CLAP. Nous ne proposons ni un nouveau modèle ni une nouvelle méthode de soustraction spectrale.

Quelles limites mentionner ?
Un checkpoint, un gabarit de description, une graine, des bruits synthétiques stationnaires, une référence de bruit disponible et une grille de développement limitée. Nous n’avons pas audité le recouvrement éventuel des données de préentraînement du modèle avec ESC-50.

Avant la présentation
Vérifier votre créneau et celui du groupe à évaluer. Déposer les diapositives et l’abstract sur OpenReview avant le passage. Répéter neuf minutes trente d’exposé pour conserver trente secondes de marge, puis prévoir dix minutes de questions. Les intervenants indiqués dans les notes sont une proposition de répartition. Garder les sons disponibles localement. Le fichier Demo_audio_20s.wav enchaîne les versions bruitée puis débruitée du premier exemple, puis celles du second : quatre extraits de cinq secondes, soit vingt secondes. Ouvrir le lecteur avant la présentation, ou omettre l’écoute si elle ralentit l’exposé. Envoyer la review au groupe évalué en mettant le professeur en copie, puis l’inclure dans la soumission selon ses consignes. Sa qualité compte pour 5/45 de la note du projet. Le document détaillé de review n’a pas été accessible automatiquement.
'''
    (out/'Preparation_questions_et_depot.txt').write_text(qa,encoding='utf-8')
    print('Examples, abstract and rehearsal questions ready.')


if __name__=='__main__':main()
