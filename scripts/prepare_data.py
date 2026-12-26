"""Download pinned public corpora and publish audited group-disjoint splits."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import csv,io,json,re,shutil,zipfile,hashlib,time
from concurrent.futures import ThreadPoolExecutor
from collections import Counter,defaultdict
from datetime import datetime,timezone
import requests
import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from src.preprocessing import normalize,digest,template_key,methods

RAW=ROOT/'data/raw'; OUT=ROOT/'data/processed'; RAW.mkdir(parents=True,exist_ok=True);OUT.mkdir(parents=True,exist_ok=True)
SEEDS=[42,123,2026]
SOURCES=[]
def download(url,dest,expected_sha=None):
    dest=RAW/dest
    if not dest.exists():
        print('DOWNLOAD',url,flush=True)
        with requests.get(url,stream=True,timeout=(20,180)) as r:
            r.raise_for_status()
            with dest.with_suffix(dest.suffix+'.part').open('wb') as f:
                for chunk in r.iter_content(1024*1024): f.write(chunk)
        dest.with_suffix(dest.suffix+'.part').replace(dest)
    sha=hashlib.sha256(dest.read_bytes()).hexdigest()
    if expected_sha and sha!=expected_sha: raise ValueError('Source checksum mismatch '+str(dest))
    SOURCES.append({'url':url,'file':str(dest.relative_to(ROOT)),'bytes':dest.stat().st_size,'sha256':sha})
    return dest

def record(dataset,uid,code,label,group,cwe='',language='java',**kwargs):
    text=normalize(code)
    return dict(dataset=dataset,id=uid,code=text,label=int(label),group=group,cwe=str(cwe),language=language,code_sha256=digest(text),template_sha256=template_key(text),**kwargs)

def juliet():
    name='juliet_java_1_3.zip'; cached=Path('C:/Users/CongNguyen/Downloads/ATHTTT_CK/dataset/downloads/2017-10-01-juliet-test-suite-for-java-v1-3.zip')
    if cached.exists() and not (RAW/name).exists(): shutil.copy2(cached,RAW/name)
    z=zipfile.ZipFile(download('https://samate.nist.gov/SARD/downloads/test-suites/2017-10-01-juliet-test-suite-for-java-v1-3.zip',name,'d985f4177c2bcd7b03455a05c1c8f2e755f55c9eb250accd052f05f877347e60'))
    rows=[]; files=0
    # 01-03 are intraprocedural. Exclude multi-file flows requiring unavailable context.
    for member in sorted(z.namelist()):
        if not re.search(r'_0[123]\.java$',member) or '/testcases/' not in member:continue
        raw=z.read(member).decode('utf8',errors='replace'); ms=methods(raw)
        bad=[m for m in ms if m[0]=='bad']; good=[m for m in ms if m[0].startswith('good') and not re.search(r'\bgood\w*\s*\(',m[2])]
        if not bad or not good:continue
        family=re.sub(r'_0[123]\.java$','',Path(member).name)
        cwe=re.search(r'CWE(\d+)',member).group(1)
        for m in bad+good:
            if len(m[2].strip())<12:continue
            rows.append(record('juliet',member+'::'+m[0],m[1],m[0]=='bad',family,cwe,'java',source_file=member))
        files+=1
    print('JULIET',files,'files',len(rows),'methods',flush=True)
    return rows

def owasp():
    meta_path=RAW/'owasp_revision.json'
    if meta_path.exists(): rev=json.loads(meta_path.read_text())['sha']
    else:
        r=requests.get('https://api.github.com/repos/OWASP-Benchmark/BenchmarkJava/commits/master',timeout=40);r.raise_for_status();rev=r.json()['sha'];meta_path.write_text(json.dumps({'sha':rev}),encoding='utf8')
    z=zipfile.ZipFile(download(f'https://codeload.github.com/OWASP-Benchmark/BenchmarkJava/zip/{rev}','owasp_java.zip'))
    csvname=next(n for n in z.namelist() if n.endswith('expectedresults-1.2.csv'))
    truths={}
    for row in csv.reader(io.StringIO(z.read(csvname).decode('utf-8-sig'))):
        if len(row)>=4 and row[0].startswith('BenchmarkTest'):truths[row[0]]=(row[2].strip().lower()=='true',row[3].strip())
    rows=[]
    for member in sorted(z.namelist()):
        stem=Path(member).stem
        if stem not in truths or not member.endswith('.java'):continue
        raw=z.read(member).decode('utf8',errors='replace')
        # Include private helpers to preserve file-level context; remove package/import/annotation metadata.
        raw=re.sub(r'^\s*(?:package|import)\s+[^;]+;','',raw,flags=re.M)
        label,cwe=truths[stem]
        row=record('owasp',stem,raw,label,stem,cwe,'java',source_file=member)
        row['group']='owasp-template-'+row['template_sha256']
        rows.append(row)
    print('OWASP',len(rows),'files',flush=True)
    return rows

def devign():
    metapath=RAW/'devign_revision.json'
    if metapath.exists(): meta=json.loads(metapath.read_text())
    else:
        r=requests.get('https://huggingface.co/api/datasets/google/code_x_glue_cc_defect_detection',timeout=40);r.raise_for_status();meta={'sha':r.json()['sha']}
        metapath.write_text(json.dumps(meta),encoding='utf8')
    rev=meta['sha'];rows=[]
    for split in ['train','validation','test']:
        p=download(f'https://huggingface.co/datasets/google/code_x_glue_cc_defect_detection/resolve/{rev}/data/{split}-00000-of-00001.parquet',f'devign_{split}.parquet')
        df=pd.read_parquet(p)
        for d in df.to_dict('records'):
            rows.append(record('devign','devign-'+str(d['id']),d['func'],d['target'],str(d['project'])+':'+str(d['commit_id']),'unknown','c',original_split=split,project=d['project']))
    print('DEVIGN',len(rows),'functions',flush=True)
    return rows

def audit_and_split(name,rows):
    original=len(rows);by=defaultdict(list)
    for r in rows:by[r['code_sha256']].append(r)
    conflicts={h for h,v in by.items() if len({r['label'] for r in v})>1}
    # Drop ambiguous normalized duplicates from both classes. Never resolve by majority label.
    kept=[v[0] for h,v in sorted(by.items()) if h not in conflicts]
    # Union source families and literal-abstracted templates, including duplicates with multiple origins.
    parent={}
    def find(a):
        parent.setdefault(a,a)
        if parent[a]!=a:parent[a]=find(parent[a])
        return parent[a]
    def union(a,b):parent[find(a)]=find(b)
    for h,v in by.items():
        if h in conflicts:continue
        for r in v: union('g:'+r['group'],'t:'+r['template_sha256'])
    for r in kept:r['group']=find('g:'+r['group'])
    path=OUT/f'{name}.jsonl'
    with path.open('w',encoding='utf8') as f:
        for r in kept:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    y=np.array([r['label'] for r in kept]);g=np.array([r['group'] for r in kept]);idx=np.arange(len(kept))
    audit={'raw_samples':original,'samples':len(kept),'class_counts':dict(Counter(map(int,y))),'groups':len(set(g)),'conflicting_hashes_removed':len(conflicts),'duplicate_or_conflicting_rows_removed':original-len(kept),'cwe_counts':dict(Counter(r['cwe'] for r in kept)),'processed_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'splits':{}}
    for seed in SEEDS:
        tv,te=next(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=seed).split(idx,y,g))
        tr0,va0=next(StratifiedGroupKFold(n_splits=4,shuffle=True,random_state=seed+1).split(tv,y[tv],g[tv]))
        splits={'train':tv[tr0].tolist(),'validation':tv[va0].tolist(),'test':te.tolist()}
        for a,b in [('train','validation'),('train','test'),('validation','test')]:
            assert not set(g[splits[a]]) & set(g[splits[b]])
            assert not {kept[i]['code_sha256'] for i in splits[a]} & {kept[i]['code_sha256'] for i in splits[b]}
            assert not {kept[i]['template_sha256'] for i in splits[a]} & {kept[i]['template_sha256'] for i in splits[b]}
        for k,v in splits.items(): assert len(set(y[v]))==2,(name,seed,k)
        splitfile=OUT/f'{name}_seed{seed}_split.json';splitfile.write_text(json.dumps(splits),encoding='utf8')
        audit['splits'][seed]={k:{'n':len(v),'positive':int(sum(y[v])),'groups':len(set(g[v]))} for k,v in splits.items()}
    print('AUDIT',name,json.dumps({k:v for k,v in audit.items() if k not in ['cwe_counts','splits']}),flush=True)
    return audit

if __name__=='__main__':
    allrows={}
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures={name:pool.submit(fn) for name,fn in [('juliet',juliet),('owasp',owasp),('devign',devign)]}
        for name,f in futures.items():allrows[name]=f.result()
    audits={n:audit_and_split(n,r) for n,r in allrows.items()}
    manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'seeds':SEEDS,'sources':SOURCES,'datasets':audits,'protocol':'60/20/20 approximately, stratified group-disjoint by source family/commit and normalized literal-abstracted template. Devign resplit; not official CodeXGLUE benchmark.'}
    (OUT/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf8')
    print('DATA_READY',flush=True)
