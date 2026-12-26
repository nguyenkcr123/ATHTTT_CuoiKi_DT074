"""CPU-trainable baselines and the proposed multi-view detector.

DT074-MultiView is a project-specific engineering model, not a claim of a new
state-of-the-art architecture. Its trainable fusion combines token/character
TF-IDF with standardized lexical security interactions and an RBF feature map.
"""
import re,time,copy
from collections import Counter
import numpy as np
from scipy import sparse
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import ComplementNB
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score,average_precision_score
from .preprocessing import security_features

def words(s):return s.split()

class FeatureViews:
    def __init__(self,seed):
        self.word=TfidfVectorizer(tokenizer=words,token_pattern=None,lowercase=False,ngram_range=(1,2),min_df=2,max_features=40000,sublinear_tf=True,dtype=np.float32)
        self.char=TfidfVectorizer(analyzer='char',ngram_range=(3,5),min_df=3,max_features=40000,sublinear_tf=True,dtype=np.float32)
        self.scale=StandardScaler();self.rbf=RBFSampler(gamma=.03,n_components=192,random_state=seed)
    def fit_transform(self,codes):
        w=self.word.fit_transform(codes);c=self.char.fit_transform(codes);s=self.scale.fit_transform(security_features(codes));r=self.rbf.fit_transform(s)
        return self.pack(w,c,s,r)
    def transform(self,codes):
        w=self.word.transform(codes);c=self.char.transform(codes);s=self.scale.transform(security_features(codes));r=self.rbf.transform(s)
        return self.pack(w,c,s,r)
    def pack(self,w,c,s,r):
        return {'word':w,'char':c,'structure':s,'v1':sparse.hstack([w,sparse.csr_matrix(s*.1)],format='csr'), 'fused':sparse.hstack([w,c,sparse.csr_matrix(s*.1),sparse.csr_matrix(r*.15)],format='csr')}

THRESHOLDS=np.linspace(.05,.95,61)
def select_threshold(y,p):
    # Only the validation labels enter this function during model selection.
    best=max(((f1_score(y,p>=t,zero_division=0),-abs(t-.5),float(t)) for t in THRESHOLDS))
    return best[2],best[0]

def scores(est,x):
    if hasattr(est,'predict_proba'):return est.predict_proba(x)[:,1]
    return expit(est.decision_function(x))

def make_candidates(name,seed):
    if name in ('word_lr','multiview_v1','fused_lr'):
        return [(f'C={c}',LogisticRegression(C=c,class_weight='balanced',solver='liblinear',max_iter=400,random_state=seed)) for c in [.25,1.,4.]]
    if name=='char_svm':return [(f'C={c}',LinearSVC(C=c,class_weight='balanced',dual='auto',max_iter=5000,random_state=seed)) for c in [.25,1.,4.]]
    if name=='complement_nb':return [(f'alpha={a}',ComplementNB(alpha=a)) for a in [.1,1.,5.]]
    if name=='structural_trees':return [(f'depth={d}',ExtraTreesClassifier(n_estimators=160,max_depth=d,min_samples_leaf=2,class_weight='balanced',n_jobs=4,random_state=seed)) for d in [8,16,None]]
    raise ValueError(name)

VIEW={'word_lr':'word','char_svm':'char','complement_nb':'word','structural_trees':'structure','multiview_v1':'v1','fused_lr':'fused'}

def fit_search(name,seed,train,ytrain,val,yval):
    history=[];best=None
    for setting,est in make_candidates(name,seed):
        started=time.perf_counter();est.fit(train[VIEW[name]],ytrain);p=scores(est,val[VIEW[name]])
        threshold,f1=select_threshold(yval,p);ap=float(average_precision_score(yval,p));sec=time.perf_counter()-started
        row={'model':name,'setting':setting,'validation_f1':f1,'validation_pr_auc':ap,'threshold':threshold,'fit_and_validation_seconds':sec};history.append(row)
        if best is None or (f1,ap)>(best['validation_f1'],best['validation_pr_auc']):
            best=dict(row,estimator=est,validation_scores=p,view=VIEW[name])
    best['search_seconds']=sum(x['fit_and_validation_seconds'] for x in history)
    return best,history

class TextCNN:
    """Kim-style convolution/max-pool baseline, randomly initialized embeddings.

    This is an adaptation for source tokens, not an exact replication of the
    original paper's pretrained word embeddings or published scores.
    """
    def __init__(self,seed,epochs=5,length=256,vocab_size=16000):
        self.seed=seed;self.epochs=epochs;self.length=length;self.vocab_size=vocab_size
    def encode(self,codes):
        a=np.zeros((len(codes),self.length),dtype=np.int64)
        for i,code in enumerate(codes):
            tok=code.split()
            if len(tok)>self.length:tok=tok[:self.length//2]+tok[-self.length//2:]
            ids=[self.vocab.get(t,1) for t in tok];a[i,:len(ids)]=ids
        return a
    def fit(self,train,ytrain,val,yval):
        import torch
        from torch import nn
        from torch.utils.data import TensorDataset,DataLoader
        torch.set_num_threads(4);torch.manual_seed(self.seed)
        count=Counter(t for c in train for t in c.split())
        self.vocab={t:i+2 for i,(t,_) in enumerate(count.most_common(self.vocab_size-2))}
        self.net=_network(len(self.vocab)+2)
        opt=torch.optim.AdamW(self.net.parameters(),lr=.001,weight_decay=.01)
        weight=torch.tensor([(len(ytrain)-sum(ytrain))/max(1,sum(ytrain))],dtype=torch.float32)
        lossfn=nn.BCEWithLogitsLoss(pos_weight=weight)
        data=TensorDataset(torch.tensor(self.encode(train)),torch.tensor(ytrain,dtype=torch.float32))
        gen=torch.Generator().manual_seed(self.seed);loader=DataLoader(data,batch_size=64,shuffle=True,generator=gen)
        best=-1;self.history=[];start=time.perf_counter()
        for epoch in range(1,self.epochs+1):
            self.net.train();losses=[]
            for x,y in loader:
                opt.zero_grad();loss=lossfn(self.net(x),y);loss.backward();nn.utils.clip_grad_norm_(self.net.parameters(),1);opt.step();losses.append(float(loss.detach()))
            p=self.predict_scores(val);thr,f1=select_threshold(yval,p);ap=float(average_precision_score(yval,p))
            self.history.append({'model':'textcnn','epoch':epoch,'train_loss':float(np.mean(losses)),'validation_f1':f1,'validation_pr_auc':ap,'threshold':thr})
            print('CNN_EPOCH',epoch,'val_f1',round(f1,4),flush=True)
            if (f1,ap)>((best,best_ap) if best>=0 else (-1,-1)):
                best=f1;best_ap=ap;state=copy.deepcopy(self.net.state_dict());self.threshold=thr;self.best_epoch=epoch
        self.net.load_state_dict(state);self.search_seconds=time.perf_counter()-start
        return {'model':'textcnn','validation_f1':best,'validation_pr_auc':best_ap,'threshold':self.threshold,'search_seconds':self.search_seconds,'setting':f'epoch={self.best_epoch};length={self.length}'}
    def predict_scores(self,codes):
        import torch
        a=self.encode(codes);self.net.eval();out=[]
        with torch.no_grad():
            for i in range(0,len(a),128):out.extend(torch.sigmoid(self.net(torch.tensor(a[i:i+128]))).numpy().tolist())
        return np.asarray(out)
    def save(self,path):
        import torch
        torch.save({'state_dict':self.net.state_dict(),'vocab':self.vocab,'length':self.length,'seed':self.seed,'threshold':self.threshold,'best_epoch':self.best_epoch},path)

def _network(vocab_size):
    import torch
    from torch import nn
    class Net(nn.Module):
        def __init__(self):
            super().__init__();self.embedding=nn.Embedding(vocab_size,48,padding_idx=0);self.convs=nn.ModuleList([nn.Conv1d(48,48,k) for k in (3,4,5)]);self.drop=nn.Dropout(.3);self.fc=nn.Linear(144,1)
        def forward(self,x):
            x=self.embedding(x).transpose(1,2);v=torch.cat([torch.relu(c(x)).max(dim=2).values for c in self.convs],dim=1)
            return self.fc(self.drop(v)).squeeze(1)
    return Net()

def fit_fusion(yval,views):
    """Validation-selected convex late fusion over trained complementary views.

    Fused trainable LR remains mandatory (weight >= .25). No test feedback.
    """
    names=['fused_lr','char_svm','structural_trees','textcnn'];grid=[];best=None
    for a in range(1,5):
        for b in range(5-a):
            for c in range(5-a-b):
                d=4-a-b-c;weights=np.array([a,b,c,d])/4
                p=sum(w*views[n] for w,n in zip(weights,names))
                threshold,f1=select_threshold(yval,p);ap=float(average_precision_score(yval,p))
                row={'weights':dict(zip(names,map(float,weights))),'validation_f1':f1,'validation_pr_auc':ap,'threshold':threshold}
                grid.append(row)
                if best is None or (f1,ap)>(best['validation_f1'],best['validation_pr_auc']):best=dict(row,validation_scores=p)
    return best,grid
