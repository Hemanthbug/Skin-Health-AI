"""Train linear heads on fresh ImageNet backbones using an audited manifest.

Architecture and regularization selection use validation only. The legacy test
folder is a development benchmark, not independent clinical validation.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import warnings
import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
from torch.utils.data import Dataset, DataLoader

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'backend'))
from app.ml.research_classifier import ResearchClassifier, research_transform
from app.ml.transforms import load_oriented_rgb


def split_training(rows):
    pool=[r for r in rows if r['split']=='train' and not r['reasons']]
    hashes=[r['pixel_sha256'] for r in pool]
    if len(hashes)!=len(set(hashes)): raise ValueError('Training manifest contains duplicates')
    held={r['pixel_sha256'] for r in rows if r['split']=='test'}
    # Ambiguous copies can still share pixels with legitimate training records.
    pool=[r for r in pool if r['pixel_sha256'] not in held]
    train,val=train_test_split(pool,test_size=.2,stratify=[r['label'] for r in pool],random_state=42)
    return train,val


class Images(Dataset):
    def __init__(self, rows): self.rows=rows; self.transform=research_transform()
    def __len__(self): return len(self.rows)
    def __getitem__(self,index):
        row=self.rows[index]
        path=ROOT/'data/raw_images'/row['split']/row['file']
        image=load_oriented_rgb(path)
        digest=hashlib.sha256(str(image.size).encode()+image.tobytes()).hexdigest()
        if digest!=row['pixel_sha256']: raise ValueError(f'Image changed: {row["file"]}')
        return self.transform(image)


def encode(model,rows,device):
    out=[]
    with torch.inference_mode():
        for images in DataLoader(Images(rows),batch_size=32):
            out.append(model.features(images.to(device)).cpu().numpy())
    return np.concatenate(out)


def metrics(truth,pred):
    names=sorted(set(truth)|set(pred))
    return {'accuracy':accuracy_score(truth,pred),
            'macro_f1':f1_score(truth,pred,labels=names,average='macro',zero_division=0),
            'per_class':classification_report(truth,pred,labels=names,output_dict=True,zero_division=0)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest',type=Path,default=ROOT/'outputs/reports/dataset-review/manifest.json')
    parser.add_argument('--output',type=Path,default=ROOT/'models/candidates/fresh-backbones-v1')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(4);torch.manual_seed(42);np.random.seed(42)
    device=torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
    rows=json.loads(args.manifest.read_text());train,val=split_training(rows)
    test=[r for r in rows if r['split']=='test' and not r['reasons']]
    classes=sorted({r['label'] for r in train});indices={v:i for i,v in enumerate(classes)}
    y=np.array([indices[r['label']] for r in train]);yv=np.array([indices[r['label']] for r in val])
    (args.output/'split.json').write_text(json.dumps({'train':train,'validation':val,'test':test},indent=2))
    results=[];best=None
    for name in ['efficientnet_b0.ra_in1k','convnext_tiny.in12k_ft_in1k']:
        print('Loading pretrained backbone:',name,flush=True)
        model=ResearchClassifier(name,len(classes),pretrained=True).to(device).eval()
        X=encode(model,train,device);V=encode(model,val,device)
        for c in [1.,10.,100.]:
            fit=LogisticRegression(C=c,class_weight='balanced',max_iter=2000,random_state=42)
            with warnings.catch_warnings():
                warnings.simplefilter('error',ConvergenceWarning)
                fit.fit(X,y)
            score=f1_score(yv,fit.predict(V),labels=list(range(len(classes))),average='macro',zero_division=0)
            record={'backbone':name,'C':c,'validation_macro_f1':score}
            results.append(record);print(record,flush=True)
            if best is None or score>best['validation_macro_f1']:
                with torch.no_grad():
                    model.head.weight.copy_(torch.tensor(fit.coef_,dtype=torch.float32,device=device))
                    model.head.bias.copy_(torch.tensor(fit.intercept_,dtype=torch.float32,device=device))
                best=record.copy()
                torch.save({'format':'research-classifier-v1','backbone':name,'classes':classes,
                    'state_dict':{k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
                    'preprocessing':'EXIF RGB; full-image padded 224; ImageNet normalization; L2 features',
                    'calibrated':False,'manifest_sha256':hashlib.sha256(args.manifest.read_bytes()).hexdigest()},args.output/'best.pt')
        del model
    # No test predictions are used to select architecture, C, or the saved head.
    from app.ml.research_classifier import load_candidate
    model,classes=load_candidate(args.output/'best.pt');model=model.to(device)
    pred=[]
    with torch.inference_mode():
        for images in DataLoader(Images(test),batch_size=32):
            pred.extend(classes[i] for i in model(images.to(device)).argmax(1).cpu().tolist())
    report={'selected':best,'validation_trials':results,'train_count':len(train),'validation_count':len(val),'test_count':len(test),
        'test':metrics([r['label'] for r in test],pred),'promoted':False,
        'unsupported_test_classes':sorted({r['label'] for r in test}-set(classes)),
        'limitations':['Unreviewed folder labels','No patient-group metadata','Development benchmark, not a pristine test',
                       'Scores uncalibrated','Full-image padding also changes preprocessing; differences are not architecture-only',
                       'Fresh ImageNet backbones; frozen encoder, trained linear head, no end-to-end fine-tuning']}
    (args.output/'report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='test'}),flush=True)
    print('Test accuracy:',report['test']['accuracy'],'macro F1:',report['test']['macro_f1'],flush=True)


if __name__=='__main__':main()
