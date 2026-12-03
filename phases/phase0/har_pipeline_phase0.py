
from __future__ import annotations
import argparse, json, random, re
from pathlib import Path
from typing import List
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report
from sklearn.neighbors import KNeighborsClassifier

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def path_of(v):
    p=Path(v)
    return p if p.is_absolute() else (Path(__file__).resolve().parent/p).resolve()

def clean(df):
    df=df.copy().apply(pd.to_numeric, errors="coerce").replace([np.inf,-np.inf],np.nan)
    df=df.interpolate(limit_direction="both").ffill().bfill().dropna(axis=1,how="all")
    a=df.to_numpy(dtype=np.float32)
    if a.ndim!=2 or not a.size: return np.empty((0,0),np.float32)
    return a[np.isfinite(a).all(axis=1)]

def append(records, frame, label, subject, source):
    if frame is None or len(frame)==0: return
    x=clean(frame)
    if x.ndim==2 and len(x) and x.shape[1]:
        records.append(dict(x=x,y=str(label),subject=str(subject),recording=str(source)))

def subject_from(path, pattern):
    m=re.search(pattern,path.name,re.I)
    if not m: raise ValueError(f"Cannot extract subject ID from {path}")
    return str(m.group(1))

# PAMAP2: 54 columns; acc16g XYZ + gyro XYZ for hand/chest/ankle = 18 features.
PAMAP_COLS=[4,5,6,10,11,12,21,22,23,27,28,29,38,39,40,44,45,46]
def load_pamap2(c):
    root=path_of(c["data_root"]); files=sorted(root.rglob("*.dat"))
    if not files: raise FileNotFoundError(f"No PAMAP2 .dat files under {root}")
    out=[]
    for f in files:
        sid=subject_from(f,c.get("subject_regex",r"subject(\d+)"))
        df=pd.read_csv(f,sep=r"\s+",header=None,engine="python",on_bad_lines="skip")
        if df.shape[1]!=54:
            print(f"[WARN] skip {f.name}: expected 54 cols, got {df.shape[1]}"); continue
        y=pd.to_numeric(df.iloc[:,1],errors="coerce").fillna(0).astype(int)
        runs=y.ne(y.shift()).cumsum()
        for rid,ix in runs.groupby(runs).groups.items():
            ix=list(ix); label=int(y.iloc[ix[0]])
            if label: append(out,df.iloc[ix,PAMAP_COLS],label,sid,f"{f.name}:run{rid}")
    return out

# Original WISDM v1.1 raw format: user, activity, timestamp, x, y, z;
def load_wisdm(c):
    root=path_of(c["data_root"])
    files=[root] if root.is_file() else []
    if root.is_dir():
        for pat in c.get("raw_file_patterns",["WISDM_ar_v1.1_raw.txt"]): files+=list(root.rglob(pat))
    files=sorted({f for f in files if f.is_file()})
    files=[f for f in files if "v1.1_raw" in f.name.lower()] or files
    if not files: raise FileNotFoundError(f"Cannot find WISDM v1.1 raw file under {root}")
    src=files[0]; rows=[]
    with src.open(errors="ignore") as fh:
        for line in fh:
            p=[v.strip() for v in line.strip().rstrip(";").split(",")]
            if len(p)<6: continue
            try: rows.append((str(int(float(p[0]))),p[1],int(float(p[2])),float(p[3]),float(p[4]),float(p[5])))
            except (ValueError,TypeError): continue
    df=pd.DataFrame(rows,columns=["subject","activity","timestamp","x","y","z"])
    if df.empty: raise ValueError(f"No valid rows in {src}")
    expected=c.get("expected_subject_count",36)
    if expected is not None and df.subject.nunique()!=int(expected):
        raise ValueError(f"Expected {expected} WISDM users, found {df.subject.nunique()}. Use original v1.1 raw file.")
    change=df.subject.ne(df.subject.shift())|df.activity.ne(df.activity.shift())
    out=[]
    for rid,ix in change.cumsum().groupby(change.cumsum()).groups.items():
        seg=df.loc[list(ix)]
        append(out,seg[["x","y","z"]],seg.activity.iloc[0],seg.subject.iloc[0],f"{src.name}:run{rid}")
    return out

# MotionSense: same Kaggle source as notebook, now read from its locally extracted files.
MS_ACTS=["dws_1","dws_2","dws_11","ups_3","ups_4","ups_12","jog_9","jog_16","wlk_7","wlk_8","wlk_15","sit_5","sit_13","std_6","std_14"]
MS_COLS=["userAcceleration.x","userAcceleration.y","userAcceleration.z","rotationRate.x","rotationRate.y","rotationRate.z"]
def load_motionsense(c):
    root=path_of(c["data_root"])
    files=sorted(root.rglob("sub_*.csv")) if root.exists() else []
    if not files: raise FileNotFoundError(f"No MotionSense sub_*.csv files under {root}")
    acts=set(c.get("activities",MS_ACTS)); subs=set(map(str,c.get("subjects",range(1,25))))
    out=[]
    for f in files:
        m=re.search(c.get("subject_regex",r"sub_(\d+)"),f.stem,re.I)
        if not m: continue
        sid=str(m.group(1))
        folder=next((p for p in f.parts if re.fullmatch(r"[A-Za-z]+_\d+",p)),f.parent.name)
        if folder not in acts or sid not in subs: continue
        df=pd.read_csv(f); missing=[x for x in MS_COLS if x not in df.columns]
        if missing: raise ValueError(f"{f} missing {missing}; columns={df.columns.tolist()}")
        append(out,df[MS_COLS],folder.split("_")[0],sid,f)
    if not out: raise ValueError("No MotionSense recordings matched configured activity/subject filters.")
    return out

USC_NAMES={1:"Walking Forward",2:"Walking Left",3:"Walking Right",4:"Walking Upstairs",5:"Walking Downstairs",6:"Running Forward",7:"Jumping",8:"Sitting",9:"Standing",10:"Sleeping",11:"Elevator Up",12:"Elevator Down"}

def usc_activity(f):
    # Locate the corresponding README file
    readme_path = f.with_name(f"{f.stem}_README.txt")

    # First preference: extract activity_number from README
    if readme_path.exists():
        text = readme_path.read_text(
            encoding="utf-8",
            errors="ignore"
        )

        match = re.search(
            r"activity_number\s*:\s*\[\s*['\"]?(\d+)",
            text,
            re.IGNORECASE
        )

        if match:
            return int(match.group(1))

    # Fallback: extract activity number from CSV filename
    match = re.match(r"a(\d+)t\d+", f.stem, re.IGNORECASE)

    if match:
        return int(match.group(1))

    return None

def load_uschad(c):
    root = path_of(c["data_root"])
    files = sorted(
    f for f in root.rglob("*.csv")
    if f.parent.name.lower().endswith("-converted")
    )

    if not files:
        raise FileNotFoundError(f"No USC-HAD CSV files under {root}")

    out = []

    sensor_columns = [
        "accelerometer_x",
        "accelerometer_y",
        "accelerometer_z",
        "gyroscope_x",
        "gyroscope_y",
        "gyroscope_z"
    ]

    for f in files:
        # Extract subject ID from parent folder, e.g. Subject1-Converted
        sid = subject_from(
            f.parent,
            c.get("subject_regex", r"(?:subject|s)(\d+)")
        )

        # Extract activity number from the corresponding README
        label = usc_activity(f)

        if label is None or label not in USC_NAMES:
            print(f"[WARN] Skipping {f.name}: invalid or missing activity")
            continue

        # Read CSV and select the six actual sensor columns
        df = pd.read_csv(f)

        missing = [col for col in sensor_columns if col not in df.columns]
        if missing:
            raise ValueError(
                f"{f} is missing sensor columns {missing}. "
                f"Available columns: {df.columns.tolist()}"
            )

        sensor = df[sensor_columns]

        # Existing append function handles cleaning and record creation
        append(out, sensor, label, sid, f)

    if not out:
        raise ValueError("No valid USC-HAD recordings were loaded.")

    return out

LOADERS={"pamap2":load_pamap2,"wisdm":load_wisdm,"motionsense":load_motionsense,"uschad":load_uschad}

def make_windows(records,rate,seconds,overlap):
    size=int(round(rate*seconds)); stride=int(round(size*(1-overlap)))
    if size<2 or stride<1: raise ValueError("Invalid window config")
    X=[]; y=[]; s=[]; channels=None
    for r in records:
        a=r["x"]
        if channels is None: channels=a.shape[1]
        if a.shape[1]!=channels: raise ValueError(f"Channel count mismatch at {r['recording']}")
        for start in range(0,len(a)-size+1,stride):
            X.append(a[start:start+size]); y.append(r["y"]); s.append(r["subject"])
    if not X: raise ValueError(f"No windows generated; requested {size} samples. Check rate/path.")
    return np.asarray(X,np.float32),np.asarray(y,str),np.asarray(s,str)

def subject_split(subjects,c,seed):
    unique=sorted(set(subjects.tolist()),key=lambda x:(not x.isdigit(),int(x) if x.isdigit() else x))
    if c.get("train_subjects") is not None and c.get("test_subjects") is not None:
        tr=set(map(str,c["train_subjects"])); te=set(map(str,c["test_subjects"]))
        if tr&te: raise ValueError(f"Train/test overlap: {tr&te}")
        missing=(tr|te)-set(unique)
        if missing: raise ValueError(f"Configured subject IDs absent: {missing}")
    else:
        random.Random(seed).shuffle(unique)
        n=max(1,int(round(len(unique)*float(c.get("test_subject_fraction",.2)))))
        te=set(unique[:n]); tr=set(unique[n:])
    if not tr or not te: raise ValueError("Empty subject partition")
    return np.isin(subjects,list(tr)),np.isin(subjects,list(te)),sorted(tr),sorted(te)

def normalize_train_only(a,b):
    flat=a.reshape(-1,a.shape[-1]); mean=flat.mean(0); std=flat.std(0)
    std=np.where(std<1e-8,1.,std)
    return ((a-mean)/std).astype(np.float32),((b-mean)/std).astype(np.float32),mean,std

class Encoder(nn.Module):
    def __init__(self,channels,hidden=128,embed=64):
        super().__init__()
        self.conv=nn.Sequential(nn.Conv1d(channels,64,8,padding=4),nn.BatchNorm1d(64),nn.ReLU(),
            nn.Conv1d(64,128,5,padding=2),nn.BatchNorm1d(128),nn.ReLU(),
            nn.Conv1d(128,hidden,3,padding=1),nn.BatchNorm1d(hidden),nn.ReLU(),
            nn.AdaptiveAvgPool1d(1))
        self.fc=nn.Linear(hidden,embed)
    def forward(self,x): return self.fc(self.conv(x.permute(0,2,1)).squeeze(-1))

class Decoder(nn.Module):
    def __init__(self,steps,channels,embed=64):
        super().__init__(); self.steps=steps; self.channels=channels
        self.net=nn.Sequential(nn.Linear(embed,256),nn.ReLU(),nn.Linear(256,steps*channels))
    def forward(self,z): return self.net(z).view(-1,self.steps,self.channels)

def pretrain_masked(X,cfg,device):
    channels=X.shape[-1]; steps=X.shape[1]; embed=int(cfg.get("embed_dim",64))
    enc=Encoder(channels,int(cfg.get("hidden_dim",128)),embed).to(device)
    dec=Decoder(steps,channels,embed).to(device)
    opt=optim.Adam(list(enc.parameters())+list(dec.parameters()),lr=float(cfg.get("learning_rate",1e-3)))
    loader=DataLoader(TensorDataset(X),batch_size=int(cfg.get("batch_size",256)),shuffle=True)
    epochs=int(cfg.get("epochs",30)); ratio=float(cfg.get("mask_ratio",.25))
    for ep in range(epochs):
        enc.train(); dec.train(); total=0.; count=0
        for (batch,) in loader:
            batch=batch.to(device); mask=torch.rand(batch.shape[0],batch.shape[1],1,device=device)<ratio
            masked=batch.masked_fill(mask,0.); mask=mask.expand_as(batch)
            recon=dec(enc(masked)); loss=((recon-batch).pow(2)*mask).sum()/mask.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            total+=loss.item(); count+=1
        if ep==0 or (ep+1)%5==0: print(f"Epoch {ep+1}/{epochs} masked MSE={total/max(count,1):.6f}")
    return enc

def run(config_path):
    config_path=Path(config_path).resolve(); c=json.loads(config_path.read_text(encoding="utf-8"))
    seed=int(c.get("seed",42)); seed_all(seed); name=c["dataset"].lower()
    print(f"\\nDataset: {name.upper()} | config: {config_path}")
    records=LOADERS[name](c)
    print(f"Segments={len(records):,}; subjects={len(set(r['subject'] for r in records))}")
    X,y,subjects=make_windows(records,float(c["sampling_rate_hz"]),float(c.get("window_seconds",2.56)),float(c.get("overlap",.5)))
    print(f"Windows={len(X):,}; shape={X.shape}")
    tm,vm,train_sub,test_sub=subject_split(subjects,c,seed)
    Xtr,Xte=X[tm],X[vm]; ytr,yte=y[tm],y[vm]
    Xtr,Xte,mean,std=normalize_train_only(Xtr,Xte)
    le=LabelEncoder(); ytr=le.fit_transform(ytr)
    known=set(le.classes_.tolist()); keep=np.asarray([v in known for v in yte])
    if not keep.all(): print(f"[WARN] Dropping test-only classes: {sorted(set(yte[~keep]))}")
    Xte=Xte[keep]; yte=le.transform(yte[keep])
    if not len(Xte): raise ValueError("No held-out windows for classes represented in train.")
    rng=np.random.default_rng(seed); support=[]; unlabeled=[]
    for cls in np.unique(ytr):
        ids=np.flatnonzero(ytr==cls); rng.shuffle(ids)
        n=max(1,int(round(len(ids)*float(c.get("few_shot_fraction",.1)))))
        if len(ids)>1: n=min(n,len(ids)-1)
        support.extend(ids[:n].tolist()); unlabeled.extend(ids[n:].tolist())
    if not unlabeled: raise ValueError("No unlabeled windows left; reduce few_shot_fraction.")
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    Xu=torch.from_numpy(Xtr[unlabeled]); Xs=torch.from_numpy(Xtr[support]); ys=torch.from_numpy(ytr[support].astype(np.int64))
    Xt=torch.from_numpy(Xte); yt=torch.from_numpy(yte.astype(np.int64))
    print(f"Train subjects={train_sub}; test subjects={test_sub}")
    print(f"SSL unlabeled={len(Xu):,}; support={len(Xs):,}; test={len(Xt):,}; device={dev}")
    enc=pretrain_masked(Xu,c,dev); enc.eval()
    with torch.no_grad():
        es=enc(Xs.to(dev)).cpu().numpy(); et=enc(Xt.to(dev)).cpu().numpy()
    k=max(1,min(int(c.get("knn_k",5)),len(es)))
    knn=KNeighborsClassifier(n_neighbors=k,metric=c.get("knn_metric","cosine"))
    knn.fit(es,ys.numpy()); pred=knn.predict(et)
    print(classification_report(yt.numpy(),pred,labels=np.arange(len(le.classes_)),target_names=[str(x) for x in le.classes_],zero_division=0))
    acc=float(accuracy_score(yt.numpy(),pred)); print(f"Held-out subject accuracy: {acc*100:.2f}%")
    out=path_of(c.get("output_dir","outputs"))/name; out.mkdir(parents=True,exist_ok=True)
    torch.save({"encoder_state_dict":enc.state_dict(),"input_dim":int(X.shape[2]),"seq_len":int(X.shape[1]),
        "classes":le.classes_.tolist(),"mean":mean,"std":std,"train_subjects":train_sub,"test_subjects":test_sub,
        "seed":seed,"config":c,"test_accuracy":acc},out/"masked_ssl_encoder.pt")
    result={"dataset":name,"seed":seed,"window_samples":int(X.shape[1]),"channels":int(X.shape[2]),
        "train_subjects":train_sub,"test_subjects":test_sub,"train_windows":int(len(Xtr)),
        "unlabeled_windows":len(Xu),"few_shot_windows":len(Xs),"test_windows":len(Xt),
        "accuracy":acc,"classes":le.classes_.tolist()}
    (out/"results.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(f"Saved outputs to {out}")

if __name__=="__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--config",required=True)
    args=ap.parse_args(); run(args.config)
