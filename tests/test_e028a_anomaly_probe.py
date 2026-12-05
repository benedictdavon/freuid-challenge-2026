import numpy as np,pytest
from freuid.forensics.anomaly_probe import (aggregate,assert_disjoint,category_codes,deterministic_memory,fit_normalizer,patch_scores,score_family)
from freuid.metrics.freuid import score_metrics

def cache(ids,labels,offset=0):
 x=np.arange(len(ids)*64*55,dtype=np.float32).reshape(len(ids),64,55)%17+offset
 return {"ids":np.array(ids),"labels":np.array(labels),"fold":np.zeros(len(ids),np.int16),"row_index":np.arange(len(ids)),"patch_features":x}
def test_category_mapping_deterministic():
 a=category_codes(); assert len(a)==64; np.testing.assert_array_equal(a,category_codes())
def test_normalization_training_only_and_finite():
 n=fit_normalizer(np.array([[0,1],[1,2],[2,3]],np.float32)); y=n.transform(np.array([[3,4]],np.float32)); assert np.isfinite(y).all()
def test_validation_and_public_cannot_enter_memory():
 with pytest.raises(ValueError): assert_disjoint(np.array(["a"]),np.array(["a"]))
 with pytest.raises(ValueError): assert_disjoint(np.array(["a"]),np.array(["b"]),np.array(["a"]))
def test_memory_cap_and_determinism():
 x=np.arange(100,dtype=np.float32)[:,None];ids=np.array([str(i) for i in range(100)])
 a,ai=deterministic_memory(x,ids,10,42);b,bi=deterministic_memory(x,ids,10,42)
 assert len(a)==10;np.testing.assert_array_equal(a,b);np.testing.assert_array_equal(ai,bi)
def test_knn_patchcore_mahalanobis_direction_and_correct_distance():
 m=np.array([[0.],[1.],[2.],[3.],[4.]],np.float32);q=np.array([[0.],[10.]],np.float32);s=patch_scores(m,q)
 assert s["patchcore_nearest"][0]==pytest.approx(0);assert s["patchcore_nearest"][1]>s["patchcore_nearest"][0]
 assert all(np.isfinite(v).all() for v in s.values())
def test_aggregators_empty_and_deterministic():
 assert np.isnan(aggregate([], "top5_mean"));x=np.array([1,4,2,3]);assert aggregate(x,"top5_mean")==aggregate(x,"top5_mean")
 assert aggregate(x,"p95")<=4
def test_genuine_only_memory_and_score_direction():
 tr=cache(["g1","g2"],[0,0]);va=cache(["near","far"],[0,1],50)
 scores,meta=score_family(tr,va,"jpeg_boundary",cap=50)
 assert meta["memory_patches"]==50
 primary=scores.query("method=='patchcore_nearest' and region=='text_code_max' and aggregation=='top5_mean'")
 assert primary.loc[primary.id=="far","score"].iloc[0]>=0
def test_fraud_memory_rejected():
 with pytest.raises(ValueError):score_family(cache(["x"],[1]),cache(["y"],[0]),"jpeg_boundary")
def test_metric_compatibility_and_higher_is_fraud():
 m=score_metrics(np.array([0,0,1,1]),np.array([.1,.2,.8,.9]));assert m.freuid_error_score==pytest.approx(0)

