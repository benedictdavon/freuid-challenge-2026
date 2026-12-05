from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.neighbors import NearestNeighbors

from freuid.anomaly.patchcore_categories import CATEGORY_NAMES, CATEGORY_TO_INDEX, assign_patch_categories
from freuid.forensics.patch_features import FAMILIES


@dataclass(frozen=True)
class RobustNormalizer:
    median: np.ndarray
    scale: np.ndarray
    low: np.ndarray
    high: np.ndarray
    keep: np.ndarray

    def transform(self, values: np.ndarray) -> np.ndarray:
        x=np.asarray(values,dtype=np.float32)
        if not np.isfinite(x).all(): raise ValueError("Nonfinite input to normalizer")
        x=np.clip(x,self.low,self.high)
        return ((x-self.median)/self.scale)[...,self.keep].astype(np.float32)


def assert_disjoint(train_ids: np.ndarray, validation_ids: np.ndarray, public_ids: np.ndarray|None=None) -> None:
    source=set(np.asarray(train_ids).astype(str)); valid=set(np.asarray(validation_ids).astype(str))
    if source&valid: raise ValueError("Validation rows cannot enter normalization or memory")
    if public_ids is not None and source&set(np.asarray(public_ids).astype(str)):
        raise ValueError("Public rows cannot enter normalization or memory")


def fit_normalizer(values: np.ndarray, *, q=(.005,.995), minimum_scale=1e-6) -> RobustNormalizer:
    x=np.asarray(values,dtype=np.float32)
    if x.ndim!=2 or not np.isfinite(x).all(): raise ValueError("Normalizer requires finite 2D values")
    low,high=np.quantile(x,q,axis=0); median=np.median(x,axis=0)
    scale=np.quantile(x,.75,axis=0)-np.quantile(x,.25,axis=0)
    keep=scale>=minimum_scale; scale=np.where(keep,scale,1.0)
    if not keep.any(): raise ValueError("All features are constant")
    return RobustNormalizer(median.astype(np.float32),scale.astype(np.float32),low.astype(np.float32),high.astype(np.float32),keep)


def deterministic_memory(values: np.ndarray, source_ids: np.ndarray, cap: int=20000, seed: int=42) -> tuple[np.ndarray,np.ndarray]:
    x=np.asarray(values,dtype=np.float32); ids=np.asarray(source_ids).astype(str)
    if len(x)!=len(ids): raise ValueError("Memory feature/id mismatch")
    if len(x)>cap:
        idx=np.sort(np.random.default_rng(seed).choice(len(x),cap,replace=False)); x=x[idx]; ids=ids[idx]
    return x,ids


def patch_scores(memory: np.ndarray, query: np.ndarray, *, pca_variance=.95, pca_max=32) -> dict[str,np.ndarray]:
    memory=np.asarray(memory,dtype=np.float32); query=np.asarray(query,dtype=np.float32)
    if not np.isfinite(memory).all() or not np.isfinite(query).all(): raise ValueError("Nonfinite anomaly input")
    k=min(20,len(memory)); nn=NearestNeighbors(n_neighbors=k,algorithm="auto",n_jobs=1).fit(memory)
    distances=nn.kneighbors(query,return_distance=True)[0]
    out={"patchcore_nearest":distances[:,0],
         "knn_k5":distances[:,:min(5,k)].mean(1),
         "knn_k20":distances.mean(1)}
    nmax=min(int(pca_max),memory.shape[1],len(memory)-1)
    pca=PCA(n_components=min(float(pca_variance),nmax),svd_solver="full").fit(memory)
    mp=pca.transform(memory); qp=pca.transform(query); cov=LedoitWolf().fit(mp)
    delta=qp-cov.location_; out["pca_mahalanobis"]=np.sqrt(np.maximum(0,np.einsum("ij,jk,ik->i",delta,cov.precision_,delta)))
    return {k:np.asarray(v,dtype=np.float32) for k,v in out.items()}


def aggregate(values: np.ndarray, method: str) -> float:
    x=np.asarray(values,dtype=float)
    if x.size==0: return float("nan")
    if not np.isfinite(x).all(): raise ValueError("Nonfinite patch scores")
    if method=="p95": return float(np.quantile(x,.95))
    if method=="top5_mean": k=min(5,len(x))
    elif method=="top10_mean": k=min(10,len(x))
    elif method=="top10pct_mean": k=max(1,int(np.ceil(.1*len(x))))
    else: raise ValueError(method)
    return float(np.partition(x,len(x)-k)[-k:].mean())


def category_codes() -> np.ndarray:
    return assign_patch_categories(np.arange(64,dtype=np.int64)[None,:],np.array([[8,8]],dtype=np.int64))[0]


def score_family(train_cache: dict[str,np.ndarray], valid_cache: dict[str,np.ndarray], family: str, *, cap=20000, seed=42) -> tuple[pd.DataFrame,dict]:
    assert_disjoint(train_cache["ids"],valid_cache["ids"])
    if np.any(np.asarray(train_cache["labels"],int)!=0): raise ValueError("Anomaly memory must be genuine-only")
    sl=FAMILIES[family]; train=np.asarray(train_cache["patch_features"],np.float32)[...,sl]
    valid=np.asarray(valid_cache["patch_features"],np.float32)[...,sl]
    norm=fit_normalizer(train.reshape(-1,train.shape[-1]))
    tn=norm.transform(train).reshape(-1,int(norm.keep.sum()))
    vn=norm.transform(valid).reshape(-1,int(norm.keep.sum()))
    source=np.repeat(np.asarray(train_cache["ids"]).astype(str),train.shape[1])
    memory,memory_ids=deterministic_memory(tn,source,cap,seed)
    scores=patch_scores(memory,vn); cats=category_codes()
    rows=[]
    aggs=("top5_mean","top10_mean","top10pct_mean","p95")
    for method,flat in scores.items():
        shaped=flat.reshape(len(valid),64)
        for i,image_scores in enumerate(shaped):
            region_values={}
            for region in CATEGORY_NAMES:
                vals=image_scores[cats==CATEGORY_TO_INDEX[region]]
                region_values[region]=vals
                for agg_name in aggs:
                    rows.append({"id":str(valid_cache["ids"][i]),"label":int(valid_cache["labels"][i]),"fold":int(valid_cache["fold"][i]),
                      "family":family,"method":method,"region":region,"aggregation":agg_name,"score":aggregate(vals,agg_name)})
            for agg_name in aggs:
                text=aggregate(region_values["text_like"],agg_name); code=aggregate(region_values["code_like"],agg_name)
                rows.append({"id":str(valid_cache["ids"][i]),"label":int(valid_cache["labels"][i]),"fold":int(valid_cache["fold"][i]),
                  "family":family,"method":method,"region":"text_code_max","aggregation":agg_name,"score":max(text,code)})
    frame=pd.DataFrame(rows)
    primary=frame.region.eq("text_code_max")
    if not np.isfinite(frame.loc[primary,"score"]).all(): raise ValueError("Empty/nonfinite primary region score")
    meta={"family":family,"train_genuine_images":len(train),"memory_patches":len(memory),"kept_features":int(norm.keep.sum()),
      "dropped_constant_features":int((~norm.keep).sum()),"clip_low_rate":float(np.mean(train.reshape(-1,train.shape[-1])<norm.low)),
      "clip_high_rate":float(np.mean(train.reshape(-1,train.shape[-1])>norm.high)),"memory_source_ids":memory_ids}
    return frame,meta


def save_memory_audit(path: Path, metadata: dict) -> None:
    path.parent.mkdir(parents=True,exist_ok=True)
    payload={k:v for k,v in metadata.items() if isinstance(v,(np.ndarray,list,tuple))}
    payload.update({k:np.asarray([v]) for k,v in metadata.items() if isinstance(v,(str,int,float,bool))})
    np.savez_compressed(path,**payload)

