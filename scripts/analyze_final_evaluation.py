"""Paired held-out analysis, uncertainty and illustrative audio examples."""

import json
from pathlib import Path
import numpy as np
import pandas as pd


def clustered_accuracy_interval(group, rng, repetitions=4000):
    """Paired accuracy difference, resampling source recordings rather than takes."""
    grouped = group.groupby('src_file_noisy').agg(total=('delta_correct','sum'), n=('delta_correct','size'))
    draws = rng.integers(len(grouped), size=(repetitions,len(grouped)))
    bootstrap = (grouped.total.to_numpy()[draws].sum(axis=1)
                 / grouped.n.to_numpy()[draws].sum(axis=1))*100
    return np.quantile(bootstrap,[.025,.975])


def main():
    root = Path('outputs/final_evaluation')
    detailed = pd.read_csv(root / 'detailed_predictions.csv')
    summary = pd.read_csv(root / 'summary_metrics.csv')
    config = json.loads((root / 'experiment_config.json').read_text())
    assert len(detailed) == 20800 and detailed.filename.nunique() == 1600
    assert np.isfinite(detailed.confidence).all()
    assert detailed.y_pred.between(0,49).all()
    assert (detailed.correct==(detailed.y_true==detailed.y_pred)).all()
    metadata = pd.read_csv('data/ESC-50/meta/esc50.csv')
    expected_files = set(metadata.loc[metadata.fold!=1,'filename'])
    assert set(detailed.filename)==expected_files
    development_sources = set(metadata.loc[metadata.fold==1,'src_file'].astype(str))
    test_sources = set(detailed.src_file.astype(str))
    assert not development_sources & test_sources
    assert set(detailed.fold)=={2,3,4,5}
    for _, group in detailed.groupby(['condition','noise_type','target_snr_db']):
        assert len(group)==1600 and set(group.groupby('y_true').size())=={32}
        assert group.filename.nunique()==1600 and set(group.filename)==expected_files
        if group.condition.iloc[0]=='noisy':
            assert np.allclose(group.snr,group.target_snr_db,atol=.001)
    (root/'validation_summary.json').write_text(json.dumps(dict(
        prediction_count=len(detailed),test_files=detailed.filename.nunique(),
        test_sources=len(test_sources),dev_test_source_overlap=0,
        conditions=13,files_per_class_per_condition=32),indent=2)+'\n')
    noisy = detailed[detailed.condition == 'noisy']
    denoised = detailed[detailed.condition == 'denoised']
    pairs = noisy.merge(denoised, on=['filename', 'noise_type', 'target_snr_db'],
                        suffixes=('_noisy', '_denoised'), validate='one_to_one')
    pairs['delta_correct'] = pairs.correct_denoised.astype(int) - pairs.correct_noisy.astype(int)
    pairs['delta_snr'] = pairs.snr_denoised - pairs.snr_noisy
    results = []
    rng = np.random.default_rng(7030)
    for (noise, snr), group in pairs.groupby(['noise_type', 'target_snr_db']):
        # Resample original source recordings, preserving dependence between their takes.
        low, high = clustered_accuracy_interval(group, rng)
        helped, hurt = int((group.delta_correct == 1).sum()), int((group.delta_correct == -1).sum())
        results.append(dict(noise_type=noise, snr_db=snr,
                            accuracy_noisy=group.correct_noisy.mean(),
                            accuracy_denoised=group.correct_denoised.mean(),
                            delta_accuracy_pp=100*group.delta_correct.mean(),
                            ci_low_pp=float(low), ci_high_pp=float(high),
                            helped=helped, hurt=hurt, n=len(group),
                            mean_snr_gain=group.delta_snr.mean()))
    conditions = pd.DataFrame(results)
    conditions.to_csv(root/'paired_condition_analysis.csv',index=False)
    per_class = (pairs.groupby(['noise_type','target_snr_db','y_true_noisy','category_noisy'])
                 .agg(n=('delta_correct','size'), noisy_accuracy=('correct_noisy','mean'),
                      denoised_accuracy=('correct_denoised','mean'),
                      delta_accuracy=('delta_correct','mean'), snr_gain=('delta_snr','mean'))
                 .reset_index())
    assert set(per_class.n)=={32}
    per_class.to_csv(root/'per_class_analysis.csv',index=False)
    errors = detailed[(detailed.condition!='clean') & ~detailed.correct]
    confusions = (errors.groupby(['noise_type','target_snr_db','condition','y_true','y_pred'])
                  .size().rename('count').reset_index()
                  .sort_values('count',ascending=False))
    confusions['true_category'] = confusions.y_true.map(dict(enumerate(config['class_names'])))
    confusions['predicted_category'] = confusions.y_pred.map(dict(enumerate(config['class_names'])))
    confusions.groupby(['noise_type','target_snr_db','condition']).head(10).to_csv(root/'top_confusions.csv',index=False)
    by_fold = detailed.groupby(['fold','condition','noise_type','target_snr_db']).correct.mean().reset_index()
    by_fold.to_csv(root/'per_fold_accuracy.csv',index=False)
    examples = []
    original_predictions = detailed[detailed.condition=='clean'].set_index('filename').y_pred
    for sign, label in [(1,'helped'),(-1,'hurt')]:
        candidates = pairs[(pairs.delta_correct == sign)&(pairs.target_snr_db == 0)&(pairs.delta_snr>0)]
        candidates = candidates.sort_values(['delta_snr','filename'])
        if len(candidates):
            item = candidates.iloc[len(candidates)//2]
            examples.append(dict(outcome=label,filename=item.filename,
                                 noise_type=item.noise_type,snr_db=float(item.target_snr_db),
                                 true_class=item.category_noisy,
                                 pred_original=int(original_predictions.loc[item.filename]),
                                 pred_original_name=config['class_names'][int(original_predictions.loc[item.filename])],
                                 pred_noisy=int(item.y_pred_noisy),pred_denoised=int(item.y_pred_denoised),
                                 pred_noisy_name=config['class_names'][int(item.y_pred_noisy)],
                                 pred_denoised_name=config['class_names'][int(item.y_pred_denoised)],
                                 snr_gain=float(item.delta_snr),
                                 selection='illustrative 0dB discordant example, positive SNR gain, median gain'))
    assert len(examples)==2, 'Need one correction and one deterioration for the qualitative comparison'
    (root/'illustrative_examples.json').write_text(json.dumps(examples,indent=2)+'\n')
    dev = pd.read_csv(root/'dev_tuning_results.csv')
    baseline = dev[dev.domain=='none (noisy baseline)'][['noise_type','snr_db','accuracy']].rename(columns={'accuracy':'baseline_accuracy'})
    ablation = dev[dev.domain!='none (noisy baseline)'].merge(baseline,on=['noise_type','snr_db'],validate='many_to_one')
    ablation['delta_accuracy_pp'] = 100*(ablation.accuracy-ablation.baseline_accuracy)
    dev_summary = ablation.groupby(['alpha','beta','domain'],as_index=False)[['mean_snr_gain','delta_accuracy_pp']].mean()
    ablation.to_csv(root/'dev_ablation_detail.csv',index=False)
    dev_summary.to_csv(root/'dev_ablation_summary.csv',index=False)
    payload = dict(summary=summary.replace({np.inf:None}).to_dict('records'),
                   paired=conditions.to_dict('records'),examples=examples,
                   per_class=per_class.to_dict('records'),dev_ablation=dev_summary.to_dict('records'),
                   uncertainty='4000 paired bootstrap replicates clustered by original src_file; 95% descriptive intervals',
                   n_eval=1600,n_dev=100)
    (root/'presentation_data.json').write_text(json.dumps(payload,indent=2)+'\n')
    print(conditions.to_string(index=False))


if __name__ == '__main__':
    main()
