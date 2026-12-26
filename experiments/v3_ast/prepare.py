import sys,json,zipfile,csv,io,re,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));HERE=Path(__file__).resolve().parent
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from src.preprocessing import normalize,digest
from experiments.v3_ast.ast_utils import skeleton,tokens,sanitize
from collections import defaultdict,Counter

if __name__=='__main__':
    old=[json.loads(l) for l in (ROOT/'data/processed/owasp.jsonl').read_text(encoding='utf8').splitlines()]
    old_hashes={r['code_sha256'] for r in old};old_skeleton=set()
    oldzip=zipfile.ZipFile(ROOT/'data/raw/owasp_java.zip')
    for member in oldzip.namelist():
        if '/testcode/' in member and member.endswith('.java'):old_skeleton.add(skeleton(sanitize(oldzip.read(member).decode('utf8',errors='replace'))))
    for l in (ROOT/'data/processed/juliet.jsonl').read_text(encoding='utf8').splitlines():old_hashes.add(json.loads(l)['code_sha256'])
    z=zipfile.ZipFile(HERE/'data/owasp_1_1final.zip');csvname=next(n for n in z.namelist() if n.endswith('expectedresults-1.1.csv'));truth={}
    for r in csv.reader(io.StringIO(z.read(csvname).decode('utf-8-sig'),newline='')):
        if len(r)>=4 and r[0].startswith('BenchmarkTest'):truth[r[0]]=(int(r[2].strip().lower()=='true'),r[3])
    by=defaultdict(list);purged=0;raw_count=0
    for member in sorted(z.namelist()):
        name=Path(member).stem
        if not member.endswith('.java') or name not in truth:continue
        raw_count+=1;raw=sanitize(z.read(member).decode('utf8',errors='replace'));code=normalize(raw);h=digest(code);sk=skeleton(raw)
        if h in old_hashes or sk in old_skeleton:purged+=1;continue
        label,cwe=truth[name];by[h].append({'id':'owasp11:'+name,'code':code,'java':raw,'label':label,'cwe':cwe,'code_sha256':h,'group':sk,'ast_tokens':' '.join(tokens(raw))})
    conflicts={h for h,v in by.items() if len({r['label'] for r in v})>1};data=[v[0] for h,v in sorted(by.items()) if h not in conflicts]
    y=np.array([r['label'] for r in data]);g=np.array([r['group'] for r in data]);ids=np.arange(len(data))
    if len(set(g))<15:raise RuntimeError('Insufficient independent new AST template groups; do not claim an independent confirmation.')
    tv,te=next(StratifiedGroupKFold(5,shuffle=True,random_state=777).split(ids,y,g));tr0,va0=next(StratifiedGroupKFold(4,shuffle=True,random_state=778).split(tv,y[tv],g[tv]));split={'train':tv[tr0].tolist(),'validation':tv[va0].tolist(),'test':te.tolist()}
    for a,b in [('train','validation'),('train','test'),('validation','test')]:assert not set(g[split[a]])&set(g[split[b]])
    # Old Java remains a separate optional development source. Do not augment the
    # primary train: same-version training prevents a hidden budget advantage.
    with (HERE/'data/samples.jsonl').open('w',encoding='utf8') as f:
        for r in data:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    (HERE/'data/split.json').write_text(json.dumps(split),encoding='utf8')
    for part,ix in split.items():
        with (HERE/f'data/{part}.jsonl').open('w',encoding='utf8') as f:
            for i in ix:f.write(json.dumps(data[i],ensure_ascii=False)+'\n')
    manifest={'source_url':'https://github.com/OWASP-Benchmark/BenchmarkJava/tree/da9dbaa896039f9220d6e15ee0efaddb5a479a04','archive_sha256':hashlib.sha256((HERE/'data/owasp_1_1final.zip').read_bytes()).hexdigest(),'raw_rows':raw_count,'old_overlap_rows_purged':purged,'conflicting_hashes_purged':len(conflicts),'samples':len(data),'groups':len(set(g)),'split_seed':777,'splits':{k:{'n':len(v),'positives':int(sum(y[v])),'groups':len(set(g[v]))} for k,v in split.items()},'samples_sha256':hashlib.sha256((HERE/'data/samples.jsonl').read_bytes()).hexdigest(),'test_status':'sealed; no metrics computed','protocol_sha256':hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest()}
    (HERE/'data/manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8');print(json.dumps(manifest,indent=2),flush=True)
