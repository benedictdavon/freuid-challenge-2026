from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import pandas as pd,yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from freuid.forensics.patch_features import FAMILIES,load_cache
from freuid.forensics.anomaly_probe import save_memory_audit,score_family
RUN="E028A_localized_forensic_frequency_anomaly_probe"
def main():
 p=argparse.ArgumentParser();p.add_argument("--stage",choices=["smoke","bounded"],required=True);p.add_argument("--folds",nargs="+",type=int,default=[0,1,4]);a=p.parse_args()
 cfg=yaml.safe_load(Path(f"configs/{RUN}.yaml").read_text()); fr=Path(cfg["outputs"]["feature_root"])/a.stage; ar=Path(cfg["outputs"]["anomaly_root"])/a.stage; pr=Path(cfg["outputs"]["prediction_root"])/a.stage;ar.mkdir(parents=True,exist_ok=True);pr.mkdir(parents=True,exist_ok=True)
 summary=[]
 for fold in a.folds:
  train=load_cache(fr/f"fold{fold}_train_genuine_features.npz");valid=load_cache(fr/f"fold{fold}_valid_features.npz");frames=[]
  for family in FAMILIES:
   scores,meta=score_family(train,valid,family,cap=int(cfg["anomaly"]["memory_max_patches"]),seed=42+fold);frames.append(scores);save_memory_audit(ar/f"fold{fold}_{family}_memory_audit.npz",meta)
   summary.append({k:v for k,v in meta.items() if k!="memory_source_ids"});print(summary[-1],flush=True)
  long=pd.concat(frames,ignore_index=True)
  wide=long.pivot(index=["id","label","fold"],columns=["family","method","region","aggregation"],values="score").reset_index()
  wide.columns=["__".join(str(part) for part in col if str(part)) if isinstance(col,tuple) else str(col) for col in wide.columns]
  wide.to_csv(pr/f"fold{fold}_scores.csv",index=False)
 (ar/"scoring_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
if __name__=="__main__":main()

