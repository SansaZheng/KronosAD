"""Independent metric/uncertainty code checked against tiny known examples."""
import numpy as np
import pytest

from benchmarks.evaluation import evaluate
from knowledge_boundary.core import choose_threshold
from knowledge_boundary.verify import independent_metrics,independent_best_threshold
from knowledge_boundary.statistics import group_counts,paired_interval,paired_permutation,holm


@pytest.mark.parametrize('seed',[1,2,3])
def test_independent_metrics_and_ties(seed):
    rng=np.random.default_rng(seed);y=rng.integers(0,2,103,dtype=np.int8)
    scores=rng.integers(0,7,103).astype(float)/7
    a=independent_metrics(y,scores,.5);b=evaluate(y,scores,.5)
    for key,value in a.items():
        if value is None:assert b[key] is None
        else:assert np.isclose(value,b[key],rtol=1e-12,atol=1e-12),(key,value,b[key])
    threshold,f1=independent_best_threshold(y,scores);expected=choose_threshold(y,scores)
    assert threshold==expected['threshold'] and np.isclose(f1,expected['validation_f1'])


def test_cluster_counts_retain_every_row():
    keys,c=group_counts([0,1,0,1],[.1,.9,.8,.2],.5,[2,2,3,3])
    assert keys.tolist()==[2,3]
    np.testing.assert_array_equal(c,[[1,0,0,1],[0,1,1,0]])


def test_identical_methods_have_no_gain_or_significance():
    a=np.broadcast_to([90,1,9,0],(3,6,4)).copy()
    ci=paired_interval(a,a,replicates=40)
    assert ci['delta_f1']==ci['ci_low']==ci['ci_high']==0
    assert paired_permutation(a,a)['two_sided_p']==1


def test_six_group_exact_permutation_and_paired_interval():
    before=np.broadcast_to([90,0,10,0],(3,6,4)).copy()
    after=np.broadcast_to([90,0,0,10],(3,6,4)).copy()
    ci=paired_interval(before,after,replicates=40)
    assert ci['delta_f1']==ci['ci_low']==ci['ci_high']==1
    result=paired_permutation(before,after)
    assert result['exact'] and result['permutations']==64
    assert result['two_sided_p']==2/64


def test_holm_family_control():
    np.testing.assert_allclose(holm([.01,.04,.02,.8]),[.04,.08,.06,.8])


def test_score_storage_preserves_every_bit_and_reads_legacy_npz(tmp_path):
    from knowledge_boundary.storage import save_scores,load_scores
    import numpy as np
    arrays={'base':np.array([0.,-0.,np.inf,-np.inf,np.nan,1e-300,1e200]),
            'compact_boundary':np.random.default_rng(4).normal(size=(120,3))}
    for compressed in (False,True):
        path=tmp_path/f'{compressed}.npz'
        (save_scores if compressed else np.savez_compressed)(path,**arrays)
        with load_scores(path) as saved:
            for key,value in arrays.items():
                assert saved[key].shape==value.shape
                assert saved[key].tobytes()==value.tobytes()


def test_prediction_archive_retains_native_logits_and_identical_scores(tmp_path):
    from knowledge_boundary.storage import save_prediction_scores,load_scores
    from knowledge_boundary.core import prior_adjusted_score
    base=np.array([.01,.8,1.,2.,4.,100.],dtype=np.float64)
    logits={'compact_boundary':np.array([-100.,-10.,0.,1.,30.,100.],np.float32)}
    for prior in (.001,.99,1.):
        expected={'compact_boundary':prior_adjusted_score(logits['compact_boundary'],prior,base,1.)}
        path=tmp_path/f'{prior}.npz';save_prediction_scores(path,base,logits,prior,1.,expected)
        with load_scores(path) as f:
            assert f.raw('compact_boundary').tobytes()==logits['compact_boundary'].tobytes()
            np.testing.assert_array_equal(f['base'],base)
            np.testing.assert_array_equal(f['compact_boundary'],expected['compact_boundary'])
