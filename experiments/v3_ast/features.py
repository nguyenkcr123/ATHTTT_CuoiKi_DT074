import numpy as np
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import TruncatedSVD
from sklearn.kernel_approximation import RBFSampler
from src.models import FeatureViews,words

class Representations:
    def __init__(self):
        self.legacy=FeatureViews(42)
        self.ast=TfidfVectorizer(tokenizer=words,token_pattern=None,lowercase=False,ngram_range=(1,3),max_features=16000,min_df=2,sublinear_tf=True,dtype=np.float32)
        self.semantic=DictVectorizer(sparse=False);self.scale=StandardScaler();self.svd=TruncatedSVD(64,random_state=42,n_iter=5);self.rbf=RBFSampler(gamma=.03,n_components=256,random_state=42)
    def fit_transform(self,rows,flow):
        old=self.legacy.fit_transform([r['code'] for r in rows]);a=self.ast.fit_transform([r['ast_tokens'] for r in rows]);s=self.semantic.fit_transform(flow);s=np.nan_to_num(s).astype(np.float32);sc=self.scale.fit_transform(s);latent=self.svd.fit_transform(a);rb=self.rbf.fit_transform(sc)
        return self.pack(old,a,s,sc,latent,rb)
    def transform(self,rows,flow):
        old=self.legacy.transform([r['code'] for r in rows]);a=self.ast.transform([r['ast_tokens'] for r in rows]);s=np.nan_to_num(self.semantic.transform(flow)).astype(np.float32);sc=self.scale.transform(s);latent=self.svd.transform(a);rb=self.rbf.transform(sc)
        return self.pack(old,a,s,sc,latent,rb)
    def pack(self,old,a,s,sc,latent,rb):
        return dict(old,ast=a,semantic=s,ast_latent=latent,semantic_ast=np.hstack([sc,latent]),semflow_linear=sparse.hstack([old['word'],old['char'],a,sparse.csr_matrix(sc*.2),sparse.csr_matrix(rb*.2)],format='csr'))
