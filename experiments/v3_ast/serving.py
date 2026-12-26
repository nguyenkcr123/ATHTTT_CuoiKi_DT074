"""Efficient shared encoder for an unchanged CNN baseline and the routed model."""
import sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));HERE=Path(__file__).resolve().parent
import numpy as np,joblib,torch
from src.models import TextCNN,_network
from src.preprocessing import normalize
from .ast_utils import sanitize

class Serving:
    def __init__(self):
        self.word=joblib.load(HERE/'models/representations.joblib').legacy.word;self.lr={};self.nets={};self.encoder=None
        self.gates=json.loads((HERE/'results/cascade_frozen.json').read_text())['selected']
        for seed in [42,123,2026]:
            self.lr[seed]=joblib.load(HERE/f'models/seed{seed}/classifiers.joblib')['token_lr'];ck=torch.load(HERE/f'models/seed{seed}/textcnn.pt',map_location='cpu',weights_only=False);net=_network(len(ck['vocab'])+2);net.load_state_dict(ck['state_dict']);net.eval();self.nets[seed]=net
            if self.encoder is None:self.encoder=TextCNN(seed,length=ck['length']);self.encoder.vocab=ck['vocab']
            else:assert self.encoder.vocab==ck['vocab'] and self.encoder.length==ck['length']
    def cnn(self,codes,seeds):
        if not len(codes):return np.zeros(0)
        encoded=torch.tensor(self.encoder.encode(codes));values=[]
        with torch.inference_mode():
            for seed in seeds:values.append(torch.sigmoid(self.nets[seed](encoded)).numpy().astype(np.float64))
        return np.mean(values,axis=0)
    def predict(self,raw_codes,method='cascade',mode='ensemble',preprocessed=False):
        codes=list(raw_codes) if preprocessed else [normalize(sanitize(c)) for c in raw_codes];seeds=[42,123,2026] if mode=='ensemble' else [42]
        if method=='baseline':return self.cnn(codes,seeds),np.ones(len(codes),dtype=bool)
        v=self.word.transform(codes);p=np.mean([self.lr[s].predict_proba(v)[:,1] for s in seeds],axis=0);g=self.gates[mode if mode=='ensemble' else '42'];hard=(p>g['low'])&(p<g['high']);out=np.where(p<=g['low'],0.,1.)
        if hard.any():out[hard]=self.cnn([codes[i] for i in np.flatnonzero(hard)],seeds)
        return out,hard
