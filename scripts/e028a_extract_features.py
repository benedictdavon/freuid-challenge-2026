from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import numpy as np,pandas as pd,yaml
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from freuid.forensics.patch_features import extract_frame

RUN="E028A_localized_forensic_frequency_anomaly_probe"
def sample_valid(frame,n,seed):
    if len(frame)<=n:return frame.copy()
    parts=[]
    for label,g in frame.groupby("label",sort=True):
        take=max(1,round(n*len(g)/len(frame))); parts.append(g.sample(n=min(take,len(g)),random_state=seed+int(label)))
    out=pd.concat(parts).sort_values("row_index")
    if len(out)>n:out=out.sample(n=n,random_state=seed).sort_values("row_index")
    return out
def load_frame(cfg,fold,role,n):
    split=pd.read_csv(str(cfg["data"]["split_template"]).format(fold=fold),dtype={"id":str})
    base=pd.read_csv(cfg["data"]["train_csv"],dtype={"id":str})
    jpeg=pd.read_csv(cfg["data"]["jpeg_audit_csv"],dtype={"id":str},low_memory=False)
    jpeg=jpeg.rename(columns={"document_type":"jpeg_document_type"})
    cols=["id","width","height","megapixels","bytes_per_megapixel","jpeg_quality_estimate_luma"]
    x=split.loc[split.role.eq(role)].merge(base[["id","image_path"]],on="id",validate="one_to_one").merge(jpeg[cols],on="id",validate="one_to_one")
    x["fold"]=fold;x["is_digital"]=x["is_digital_normalized"]
    if role=="train":
        x=x.loc[x.label.astype(int).eq(0)].sample(n=min(n,int(x.label.eq(0).sum())),random_state=42+fold).sort_values("row_index")
    else:x=sample_valid(x,n,42+fold)
    return x.reset_index(drop=True)
def main():
    p=argparse.ArgumentParser();p.add_argument("--stage",choices=["smoke","bounded"],required=True);p.add_argument("--folds",nargs="+",type=int,default=[0,1,4]);p.add_argument("--workers",type=int,default=0);p.add_argument("--force",action="store_true");a=p.parse_args()
    cfg=yaml.safe_load(Path(f"configs/{RUN}.yaml").read_text()); root=Path(cfg["outputs"]["feature_root"])/a.stage;root.mkdir(parents=True,exist_ok=True)
    ntrain=cfg["sampling"][f"{a.stage}_train_genuine_images"];nvalid=cfg["sampling"][f"{a.stage}_validation_images"];summary=[]
    for fold in a.folds:
        for role,n,name in (("train",ntrain,"train_genuine"),("valid",nvalid,"valid")):
            frame=load_frame(cfg,fold,role,n); frame.to_csv(root/f"fold{fold}_{name}_manifest.csv",index=False)
            path=root/f"fold{fold}_{name}_features.npz"
            if path.exists() and not a.force: item={"fold":fold,"split":name,"resumed":True,"bytes":path.stat().st_size}
            else:item={"fold":fold,"split":name,"resumed":False,**extract_frame(frame,Path(cfg["data"]["root"]),path,workers=a.workers)}
            summary.append(item);print(item,flush=True)
    (root/"extraction_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
if __name__=="__main__":main()

