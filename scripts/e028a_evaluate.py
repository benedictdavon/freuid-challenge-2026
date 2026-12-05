from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np,pandas as pd,yaml
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/"src"))
from freuid.anomaly.patchcore_fusion import error_overlap,load_e017_anchor_scores
from freuid.metrics.freuid import score_metrics
from scripts.e024cd2_memory_quality_probe import load_existing_e024c_frame

RUN="E028A_localized_forensic_frequency_anomaly_probe"
PRIMARY_FAMILIES={"highpass_noise","jpeg_boundary","dct_frequency","recompression","combined"}

def eta(values:np.ndarray,groups:pd.Series)->float:
    x=np.asarray(values,dtype=float); g=groups.fillna("missing").astype(str).to_numpy()
    mean=float(np.mean(x)); den=float(np.sum((x-mean)**2))
    if den<=0:return 0.0
    num=sum(len(x[g==key])*(float(np.mean(x[g==key]))-mean)**2 for key in np.unique(g))
    return float(np.sqrt(max(0.0,num/den)))

def corr(a,b)->float:
    x=np.asarray(a,dtype=float); y=pd.to_numeric(pd.Series(b),errors="coerce").to_numpy(dtype=float)
    keep=np.isfinite(x)&np.isfinite(y)
    if keep.sum()<3:return 0.0
    rx=pd.Series(x[keep]).rank(method="average").to_numpy(); ry=pd.Series(y[keep]).rank(method="average").to_numpy()
    if np.std(rx)<=1e-12 or np.std(ry)<=1e-12:return 0.0
    return float(abs(np.corrcoef(rx,ry)[0,1]))

def metric_row(frame:pd.DataFrame,column:str)->dict:
    family,method,region,aggregation=column.split("__")
    y=frame.label.to_numpy(dtype=int); s=frame[column].to_numpy(dtype=float)
    metric=score_metrics(y,s); threshold=metric.threshold_at_1pct_bpcer
    return {"family":family,"method":method,"region":region,"aggregation":aggregation,
      "rows":len(frame),"genuine_rows":int((y==0).sum()),"fraud_rows":int((y==1).sum()),
      "auc":float(roc_auc_score(y,s)),"freuid":metric.freuid_error_score,"audet":metric.audet,
      "apcer":metric.apcer_at_1pct_bpcer,"bpcer":metric.bpcer_at_threshold,"threshold":threshold,
      "false_negatives":int(np.sum((y==1)&(s<threshold))),"false_positives":int(np.sum((y==0)&(s>=threshold))),
      "genuine_mean":float(np.mean(s[y==0])),"fraud_mean":float(np.mean(s[y==1])),
      "separation":float(np.mean(s[y==1])-np.mean(s[y==0])),
      "q01":float(np.quantile(s,.01)),"q50":float(np.quantile(s,.5)),"q99":float(np.quantile(s,.99))}

def load_stage(cfg:dict,stage:str,folds:tuple[int,...])->pd.DataFrame:
    root=Path(cfg["outputs"]["prediction_root"])/stage
    feature=Path(cfg["outputs"]["feature_root"])/stage
    frames=[]
    for fold in folds:
        score=pd.read_csv(root/f"fold{fold}_scores.csv",dtype={"id":str})
        manifest=pd.read_csv(feature/f"fold{fold}_valid_manifest.csv",dtype={"id":str})
        extra=[c for c in ("id","country","type","subtype","is_digital","width","height","megapixels","bytes_per_megapixel","jpeg_quality_estimate_luma") if c in manifest]
        merged=score.merge(manifest[extra],on="id",how="inner",validate="one_to_one")
        if len(merged)!=len(score):raise ValueError(f"fold {fold} score/manifest mismatch")
        frames.append(merged)
    return pd.concat(frames,ignore_index=True)

def load_e024c(cfg:dict,folds:tuple[int,...],ids:set[str])->pd.DataFrame:
    anchor=load_e017_anchor_scores(folds)
    if anchor is None:raise FileNotFoundError("E017 anchor artifacts required for exact E024C reconstruction")
    baseline=load_existing_e024c_frame(Path(cfg["data"]["e024b_prediction_dir"]),folds,anchor)
    baseline=baseline.loc[baseline.id.astype(str).isin(ids),["id","fold","label","candidate_score"]].rename(columns={"candidate_score":"e024c_score"})
    if len(baseline)!=len(ids):raise ValueError(f"E024C alignment mismatch: {len(baseline)} vs {len(ids)}")
    return baseline

def markdown_table(frame:pd.DataFrame,limit:int=30)->str:
    if frame.empty:return "_No rows._"
    view=frame.head(limit).copy()
    for c in view.select_dtypes(include=[np.number]):view[c]=view[c].map(lambda v:f"{v:.6f}" if pd.notna(v) else "")
    headers=[str(c) for c in view.columns]
    def clean(value):return str(value).replace("|","\\|").replace("\n"," ")
    lines=["| "+" | ".join(headers)+" |","| "+" | ".join("---" for _ in headers)+" |"]
    lines.extend("| "+" | ".join(clean(v) for v in row)+" |" for row in view.itertuples(index=False,name=None))
    return "\n".join(lines)

def evaluate(stage:str)->dict:
    cfg=yaml.safe_load(Path(f"configs/{RUN}.yaml").read_text()); folds=tuple(cfg["sampling"]["folds"])
    report=Path(cfg["outputs"]["report_root"]); report.mkdir(parents=True,exist_ok=True)
    frame=load_stage(cfg,stage,folds)
    baseline=load_e024c(cfg,folds,set(frame.id.astype(str)))
    frame=frame.merge(baseline,on=["id","fold","label"],how="inner",validate="one_to_one")
    score_cols=[c for c in frame if c.count("__")==3 and np.isfinite(pd.to_numeric(frame[c],errors="coerce")).all()]
    metric_rows=[]; confound_rows=[]; overlap_rows=[]; score_corr_rows=[]
    for fold,group in frame.groupby("fold",sort=True):
        for col in score_cols:
            row={"stage":stage,"fold":int(fold),**metric_row(group,col)}
            s=group[col].to_numpy(dtype=float); e=group.e024c_score.to_numpy(dtype=float)
            resolution=max(corr(s,group.get("width",np.zeros(len(group)))),corr(s,group.get("height",np.zeros(len(group)))),corr(s,group.get("megapixels",np.zeros(len(group)))))
            conf={"stage":stage,"fold":int(fold),"component":col,"country_correlation":eta(s,group.country),
              "type_correlation":eta(s,group.type),"resolution_correlation":resolution,
              "jpeg_quality_correlation":corr(s,group.jpeg_quality_estimate_luma),
              "bytes_per_megapixel_correlation":corr(s,group.bytes_per_megapixel)}
            conf["max_confound_correlation"]=max(conf[k] for k in conf if k.endswith("_correlation"))
            confound_rows.append(conf)
            pearson=float(np.corrcoef(s,e)[0,1]) if np.std(s)>0 and np.std(e)>0 else 0.0
            rank=float(spearmanr(s,e).statistic) if np.std(s)>0 and np.std(e)>0 else 0.0
            score_corr_rows.append({"stage":stage,"fold":int(fold),"component":col,"e024c_pearson":pearson,"e024c_spearman":rank})
            if col.endswith("__text_code_max__top5_mean"):
                ov=error_overlap(group.label.to_numpy(dtype=int),e,s)
                overlap_rows.append({"stage":stage,"fold":int(fold),"component":col,**ov})
            metric_rows.append(row)
    for col in score_cols:
        s=frame[col].to_numpy(dtype=float); e=frame.e024c_score.to_numpy(dtype=float)
        resolution=max(corr(s,frame.get("width",np.zeros(len(frame)))),corr(s,frame.get("height",np.zeros(len(frame)))),corr(s,frame.get("megapixels",np.zeros(len(frame)))))
        conf={"stage":stage,"fold":"aggregate","component":col,"country_correlation":eta(s,frame.country),"type_correlation":eta(s,frame.type),"resolution_correlation":resolution,"jpeg_quality_correlation":corr(s,frame.jpeg_quality_estimate_luma),"bytes_per_megapixel_correlation":corr(s,frame.bytes_per_megapixel)}
        conf["max_confound_correlation"]=max(conf[k] for k in conf if k.endswith("_correlation"))
        confound_rows.append(conf)
        pearson=float(np.corrcoef(s,e)[0,1]) if np.std(s)>0 and np.std(e)>0 else 0.0
        rank=float(spearmanr(s,e).statistic) if np.std(s)>0 and np.std(e)>0 else 0.0
        score_corr_rows.append({"stage":stage,"fold":"aggregate","component":col,"e024c_pearson":pearson,"e024c_spearman":rank})
    metrics=pd.DataFrame(metric_rows); confounds=pd.DataFrame(confound_rows); overlaps=pd.DataFrame(overlap_rows); correlations=pd.DataFrame(score_corr_rows)
    primary=metrics[(metrics.region=="text_code_max")&(metrics.aggregation=="top5_mean")].copy()
    aggregate_rows=[]
    for col in sorted(c for c in score_cols if c.endswith("__text_code_max__top5_mean")):
        aggregate_rows.append({"stage":stage,"fold":"aggregate",**metric_row(frame,col),"component":col})
    aggregate=pd.DataFrame(aggregate_rows)
    gate_rows=[]
    for component,g in primary.assign(component=lambda x:x.family+"__"+x.method+"__"+x.region+"__"+x.aggregation).groupby("component"):
        if str(g.family.iloc[0]) not in PRIMARY_FAMILIES:continue
        cg=confounds[confounds.component.eq(component)]; og=overlaps[overlaps.component.eq(component)]
        by={int(r.fold):r for _,r in g.iterrows()}
        recover=int(og.recovered_anchor_false_negatives.sum()); new=int(og.new_false_negatives_vs_anchor.sum())
        checks={"meaningful_folds":int((g.auc>=cfg["signal_gate"]["meaningful_auc"]).sum())>=cfg["signal_gate"]["required_folds"],
          "fold1_safe":1 in by and by[1].auc>=cfg["signal_gate"]["fold1_min_auc"],
          "fold4_safe":4 in by and by[4].auc>=cfg["signal_gate"]["fold4_min_auc"],
          "confound_safe":float(cg.max_confound_correlation.max())<=cfg["signal_gate"]["max_confound_correlation"],
          "recovery_min":recover>=cfg["signal_gate"]["min_e024c_recoveries"],
          "new_fn_cap":new<=cfg["signal_gate"]["max_new_false_negatives"],
          "new_fn_ratio":new<=cfg["signal_gate"]["max_new_to_recovery_ratio"]*max(1,recover)}
        gate_rows.append({"component":component,"aggregate_auc":float(aggregate.loc[aggregate.component.eq(component),"auc"].iloc[0]),
          "recoveries":recover,"new_false_negatives":new,"max_confound":float(cg.max_confound_correlation.max()),**checks,"passes":all(checks.values())})
    gates=pd.DataFrame(gate_rows).sort_values(["passes","aggregate_auc"],ascending=[False,False])
    passed=gates[gates.passes] if not gates.empty else gates
    decision="promote_local_diagnostic_only" if not passed.empty else "reject_no_forensic_signal"
    selected=str(passed.iloc[0].component) if not passed.empty else (str(gates.iloc[0].component) if not gates.empty else "")
    metrics.to_csv(report/"feature_family_metrics.csv",index=False)
    primary.to_csv(report/"fold_metrics.csv",index=False)
    aggregate.to_csv(report/"aggregate_metrics.csv",index=False)
    overlaps.to_csv(report/"error_overlap.csv",index=False)
    confounds.to_csv(report/"confound_correlations.csv",index=False)
    correlations.to_csv(report/"score_correlations.csv",index=False)
    pd.DataFrame(columns=["fold","weight","freuid","audet","apcer","auc","recovered_e024c_false_negatives","new_false_negatives"]).to_csv(report/"fusion_metrics.csv",index=False)
    out={"experiment":RUN,"stage":stage,"decision":decision,"selected_diagnostic_component":selected,
      "signal_gate_passed":bool(not passed.empty),"rows":len(frame),"folds":list(folds),"gate_results":gates.to_dict(orient="records"),
      "full_decision_folds_run":False,"fusion_run":False,"full_five_fold_oof_run":False}
    if stage=="smoke":
        lines=["# E028A Smoke Report","",f"Rows: {len(frame)} across folds 0, 1, and 4.","",
          "Feature extraction, compact cache loading, genuine-only memory construction, category scoring, E024C alignment, metrics, and confound diagnostics completed.",
          "Smoke metrics are diagnostic only.","","## Primary diagnostics","",markdown_table(primary[["fold","family","method","auc","freuid","apcer"]],40)]
        (report/"smoke_report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    else:
        summary=["# E028A Bounded Signal Gate","",f"Decision: `{decision}`.","",f"Selected diagnostic row: `{selected or 'none'}`.","",
          "The gate used one fixed component across folds 0/1/4, genuine-only memories, 2,000 deterministic validation rows per fold, and the predeclared AUC/confound/error-overlap checks.",
          "No fusion, full-fold extraction, folds 2/3, E028B, public inference, or submission was run.","","## Gate checks","",markdown_table(gates,40)]
        (report/"bounded_signal_gate.md").write_text("\n".join(summary)+"\n",encoding="utf-8")
        decision_lines=["# E028A Decision-Folds Report","",f"Bounded gate decision: `{decision}`.","",
          "This report contains bounded-sample diagnostics, not full decision-fold results. The signal gate controls whether full folds may run.",
          "","## Primary fold metrics","",markdown_table(primary[["fold","family","method","auc","freuid","audet","apcer","separation"]],60)]
        (report/"decision_folds_report.md").write_text("\n".join(decision_lines)+"\n",encoding="utf-8")
        final=["# E028A Final Report","",f"Final decision: `{decision}`.","",
          "E028A tested deterministic 8x8 localized high-pass/noise, JPEG boundary, DCT/frequency, fixed Q75/Q90 recompression, and local-control features with fold-training-genuine-only anomaly memories.",
          "The bounded gate was applied before expensive full extraction. Conditional downstream work remained prohibited.",
          "","## Gate result","",markdown_table(gates,40),"","## Scientific conclusion","",
          ("A stable bounded forensic signal passed; this is a local diagnostic only and requires full decision-fold evaluation before E028B." if not passed.empty else "No component met the complete stability, confound, and E024C error-recovery gate. E028B is not scientifically justified.")]
        (report/"final_report.md").write_text("\n".join(final)+"\n",encoding="utf-8")
        (report/"decision.json").write_text(json.dumps(out,indent=2)+"\n",encoding="utf-8")
        oof=Path(cfg["outputs"]["oof_root"]);oof.mkdir(parents=True,exist_ok=True)
        if selected:
            frame[["id","fold","label","e024c_score",selected]].rename(columns={selected:"forensic_score"}).to_csv(oof/"bounded_selected_component.csv",index=False)
    return out

def main():
    p=argparse.ArgumentParser();p.add_argument("--stage",choices=["smoke","bounded"],required=True);a=p.parse_args()
    print(json.dumps(evaluate(a.stage),indent=2))
if __name__=="__main__":main()

