import numpy as np
import pandas as pd
from scripts.analyze_final_evaluation import clustered_accuracy_interval


def test_dependent_takes_are_not_resampled_independently():
    # Twenty takes but only two independent source recordings.
    frame=pd.DataFrame(dict(src_file_noisy=['first']*10+['second']*10,
                            delta_correct=[1]*10+[-1]*10))
    low,high=clustered_accuracy_interval(frame,np.random.default_rng(42))
    assert low == -100 and high == 100


def test_identical_paired_predictions_have_zero_gain():
    frame=pd.DataFrame(dict(src_file_noisy=['a','b','c'],delta_correct=[0,0,0]))
    np.testing.assert_array_equal(clustered_accuracy_interval(frame,np.random.default_rng(42)),[0,0])
