from __future__ import annotations
import argparse, csv, json, random, sys, time
from pathlib import Path
import numpy as np
import torch
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
from ssl_methods import METHODS, pretrain, HAREncoder
from baseline_methods import BASELINES, run_baseline

ROOT=Path(__file__).resolve().parents[2]
CACHE_DIR=ROOT/"outputs"/"_cache"
OUT_DIR=ROOT/"outputs"/"phase2"
DEFAULT_SEEDS=[42,123,456]
METHOD_NAMES=list(METHODS)
ALL_METHODS={**METHODS, **BASELINES}

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False

def cache_path(dataset):
    matches = sorted(CACHE_DIR.glob(f"{dataset}_r*_w*_o*.npz"))

    if not matches:
        raise FileNotFoundError(
            f"No preprocessing cache found for {dataset} "
            f"in {CACHE_DIR}. Run Phase 5 to generate it."
        )

    if len(matches) > 1:
        raise RuntimeError(
            f"Multiple preprocessing caches found for {dataset}: "
            f"{[p.name for p in matches]}. "
            "Keep only the cache matching the original Phase 0 configuration."
        )

    return matches[0]

def subject_folds(subjects, folds, seed):
    unique=np.unique(subjects.astype(str))
    if len(unique)<folds: raise ValueError(f"{len(unique)} subjects cannot support {folds} folds.")
    rng=np.random.default_rng(seed); shuffled=unique.copy(); rng.shuffle(shuffled)
    return [set(x.tolist()) for x in np.array_split(shuffled,folds)]

def normalize(train,test):
    flat=train.reshape(-1,train.shape[-1]); mean=flat.mean(0); std=flat.std(0)
    std=np.where(std<1e-8,1.,std)
    return ((train-mean)/std).astype(np.float32),((test-mean)/std).astype(np.float32),mean,std

def fewshot_indices(y, fraction, seed):
    rng=np.random.default_rng(seed); chosen=[]
    for cls in np.unique(y):
        ids=np.flatnonzero(y==cls); rng.shuffle(ids)
        n=max(1,int(round(len(ids)*fraction)))
        if len(ids)>1:n=min(n,len(ids)-1)
        chosen.extend(ids[:n].tolist())
    return np.asarray(sorted(chosen),dtype=np.int64)

def encode(encoder, X, device, batch_size=512):
    encoder.eval(); outputs=[]
    with torch.no_grad():
        for start in range(0,len(X),batch_size):
            outputs.append(encoder(torch.as_tensor(X[start:start+batch_size],dtype=torch.float32,device=device)).cpu().numpy())
    return np.concatenate(outputs,axis=0)

def run_dataset(dataset, cfg, methods, seeds, folds, dry_run=False):
    path=cache_path(dataset); pack=np.load(path)
    X=pack["X"].astype(np.float32); y=pack["y"].astype(str); subjects=pack["subjects"].astype(str)
    if X.ndim!=3: raise ValueError(f"Expected [N,T,C] windows, got {X.shape}")
    out=OUT_DIR/dataset; ckpt_dir=out/"checkpoints"; out.mkdir(parents=True,exist_ok=True); ckpt_dir.mkdir(exist_ok=True)
    csv_path=out/"runs.csv"
    fields=["dataset","method","method_description","seed","fold","train_subjects","test_subjects","train_windows","few_shot_windows","labelled_windows","test_windows","accuracy","macro_f1","pretrain_seconds","probe_seconds","checkpoint"]
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\\n=== {dataset.upper()} | windows={len(X):,} shape={X.shape[1:]} | device={device} ===",flush=True)
    for seed in seeds:
        seed_all(seed)
        heldout_folds=subject_folds(subjects,folds,seed)
        for fold,test_subjects in enumerate(heldout_folds):
            test_mask=np.isin(subjects,list(test_subjects)); train_mask=~test_mask
            Xtr,Xte=X[train_mask],X[test_mask]; ytr,yte=y[train_mask],y[test_mask]
            strn,stst=subjects[train_mask],subjects[test_mask]
            if not len(Xte) or not len(Xtr): raise ValueError("Empty train/test fold.")
            Xtr,Xte,mean,std=normalize(Xtr,Xte)
            le=LabelEncoder(); ytr_enc=le.fit_transform(ytr)
            known=set(le.classes_.tolist()); keep=np.asarray([v in known for v in yte])
            Xte=Xte[keep]; yte_enc=le.transform(yte[keep])
            support=fewshot_indices(ytr_enc,float(cfg.get("few_shot_fraction",.1)),seed+fold)
            Xssl=torch.from_numpy(Xtr)
            Xsupport=Xtr[support]; ysupport=ytr_enc[support]
            print(f"  seed={seed} fold={fold+1}/{folds}: train_sub={len(set(strn))} test_sub={len(test_subjects)} support={len(support)} test={len(Xte)}",flush=True)
            for method in methods:
                seed_all(seed+fold)
                t0=time.time()
                ckpt=ckpt_dir/f"{method}_s{seed}_f{fold}.pt"
                if method in METHODS:
                    encoder=pretrain(method,Xssl,cfg,device,seed+fold)
                    pretrain_s=time.time()-t0
                    t1=time.time()
                    f_support=encode(encoder,Xsupport,device)
                    f_test=encode(encoder,Xte,device)
                    clf=LogisticRegression(max_iter=int(cfg.get("probe_max_iter",1000)),class_weight="balanced",C=float(cfg.get("probe_C",1.0)),random_state=seed)
                    clf.fit(f_support,ysupport)
                    pred=clf.predict(f_test)
                    probe_s=time.time()-t1
                    torch.save({"method":method,"encoder_state_dict":encoder.cpu().state_dict(),"input_channels":int(X.shape[-1]),"sequence_length":int(X.shape[1]),"classes":le.classes_.tolist(),"mean":mean,"std":std,"seed":seed,"fold":fold,"train_subjects":sorted(set(strn)),"test_subjects":sorted(test_subjects),"config":cfg},ckpt)
                    del encoder,clf
                else:
                    pred,pretrain_s,probe_s,extra=run_baseline(
                        method=method, X_train=Xtr, y_train=ytr_enc, support_indices=support,
                        X_test=Xte, y_test=yte_enc, cfg=cfg, device=device, seed=seed+fold,
                        checkpoint_path=ckpt)
                    if extra:
                        ckpt=Path(extra)
                acc=float(accuracy_score(yte_enc,pred)); mf1=float(f1_score(yte_enc,pred,average="macro",zero_division=0))
                row={"dataset":dataset,"method":method,"method_description":ALL_METHODS[method],"seed":seed,"fold":fold,"train_subjects":";".join(sorted(set(strn))),"test_subjects":";".join(sorted(test_subjects)),"train_windows":len(Xtr),"few_shot_windows":len(support),"labelled_windows":(len(Xtr) if method=="supervised_cnn_100pct" else len(support)),"test_windows":len(Xte),"accuracy":acc,"macro_f1":mf1,"pretrain_seconds":round(pretrain_s,3),"probe_seconds":round(probe_s,3),"checkpoint":str(ckpt.relative_to(ROOT))}
                exists=csv_path.exists()
                with csv_path.open("a",newline="",encoding="utf-8") as fh:
                    writer=csv.DictWriter(fh,fieldnames=fields)
                    if not exists: writer.writeheader()
                    writer.writerow(row)
                print(f"    {method:24s} acc={acc:.4f} macroF1={mf1:.4f} pretrain={pretrain_s:.1f}s",flush=True)
                del encoder,clf
                if torch.cuda.is_available(): torch.cuda.empty_cache()
    summarize(csv_path,out,dataset)

def summarize(csv_path,out,dataset):
    import pandas as pd
    df=pd.read_csv(csv_path)
    summary=df.groupby(["dataset","method"],as_index=False).agg(
        accuracy_mean=("accuracy","mean"),accuracy_std=("accuracy","std"),
        macro_f1_mean=("macro_f1","mean"),macro_f1_std=("macro_f1","std"),
        runs=("accuracy","count"),pretrain_seconds_mean=("pretrain_seconds","mean"))
    summary.to_csv(out/"summary.csv",index=False)
    (out/"summary.json").write_text(summary.to_json(orient="records",indent=2),encoding="utf-8")
    print(f"\\nSaved {csv_path} and summary files.",flush=True)

def main():
    ap=argparse.ArgumentParser(description="Phase 2: five SSL methods + four non-SSL baselines.")
    ap.add_argument("--dataset",nargs="+",choices=["motionsense","pamap2","uschad","wisdm"])
    ap.add_argument("--all",action="store_true")
    ap.add_argument("--method",nargs="+",choices=METHOD_NAMES+list(BASELINES),help="Default: all nine methods")
    ap.add_argument("--seeds",nargs="+",type=int,default=DEFAULT_SEEDS)
    ap.add_argument("--folds",type=int,default=5)
    ap.add_argument("--config",help="Optional JSON config override (one dataset)")
    args=ap.parse_args()
    datasets=["motionsense","pamap2","uschad","wisdm"] if args.all else args.dataset
    if not datasets: ap.error("Use --dataset <name> or --all")
    methods=args.method or (METHOD_NAMES+list(BASELINES))
    for dataset in datasets:
        cfg_path=Path(args.config).resolve() if args.config else Path(__file__).resolve().parent/"configs"/f"{dataset}.json"
        cfg=json.loads(cfg_path.read_text(encoding="utf-8"))
        run_dataset(dataset,cfg,methods,args.seeds,args.folds)

if __name__=="__main__": main()
