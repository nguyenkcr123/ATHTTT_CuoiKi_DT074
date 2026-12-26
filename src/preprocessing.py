"""Label-blind source normalization and small lexical security features.

These features are heuristics, not an AST parser or a sound taint analysis.
"""
import hashlib
import re
import numpy as np

LEX = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*[\s\S]*?\*/')
TOKEN = re.compile(r'[A-Za-z_$][\w$]*|\d+(?:\.\d+)?|==|!=|<=|>=|&&|\|\||\+\+|--|[^\s]')
MARKERS = re.compile(r'\b(?:\w*(?:good|bad)\w*|CWE\d+\w*|BenchmarkTest\d+|benchmark\d+)\b',re.I)

def strip_comments(code):
    return LEX.sub(lambda m: ' ' if m.group().startswith(('//','/*')) else m.group(),code)

def normalize(code):
    code = strip_comments(code.replace('\r\n','\n').replace('\r','\n'))
    code = re.sub(r'@WebServlet\s*\([^)]*\)','',code)
    code = MARKERS.sub('FLOW_IDENT',code)
    # Test identifiers / filenames / comments never become model features.
    code = re.sub(r'\b(?:POTENTIAL_FLAW|FIX|OMITBAD|OMITGOOD)\b','META',code,flags=re.I)
    code = re.sub(r'\b\d{3,}\b','NUM',code)
    code = re.sub(r'\b(?:public|private|protected)\s+(?:static\s+)?(?:void|int|String|boolean)\s+[\w$]+\s*\(','void ENTRY(',code,count=1)
    return ' '.join(TOKEN.findall(code))

def digest(code):
    return hashlib.sha256(code.encode('utf8')).hexdigest()

def template_key(code):
    # Conservative template audit: abstracts literals and local identifier numbering.
    code = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'','LITERAL',code)
    code = re.sub(r'\b\d+(?:\.\d+)?\b','NUMBER',code)
    return digest(code)

def methods(code):
    """Find Java method spans using balanced braces outside comments and strings."""
    code=strip_comments(code.replace('\r\n','\n').replace('\r','\n'))
    masked=LEX.sub(lambda m:' '*len(m.group()),code)
    pat=re.compile(r'\b(?:public|private|protected)\s+(?:(?:static|final|synchronized)\s+)*(?:[\w<>\[\].]+)\s+(\w+)\s*\([^;{}]*\)\s*(?:throws\s+[\w.,\s]+)?\{')
    out=[]
    for m in pat.finditer(masked):
        start=masked.find('{',m.start(),m.end()); depth=1; end=start+1
        while end<len(masked) and depth:
            depth+=(masked[end]=='{')-(masked[end]=='}'); end+=1
        if depth==0: out.append((m.group(1),code[m.start():end],code[start+1:end-1]))
    return out

PATTERNS={
 'source':r'getParameter|getQueryString|getHeader|getCookies|getenv|readLine|readObject|recv\s*\(|scanf\s*\(|read\s*\(',
 'sql_sink':r'execute(?:Query|Update)?\s*\(|createStatement|rawQuery',
 'sql_safe':r'prepareStatement|setString|setInt|parameterized',
 'cmd_sink':r'Runtime|getRuntime|exec\s*\(|ProcessBuilder|system\s*\(|popen\s*\(',
 'html_sink':r'getWriter|println|print\s*\(|write\s*\(',
 'html_safe':r'encodeForHTML|escapeHtml|htmlEscape|ESAPI|encodeForJavaScript',
 'path_sink':r'FileInputStream|FileOutputStream|new File|Files\s*\.|fopen\s*\(',
 'path_safe':r'normalize\s*\(|getCanonicalPath|startsWith|Paths\s*\.',
 'crypto_weak':r'"\s*(?:MD5|SHA-?1|DES|RC4|ECB)\s*"|java\s*\.\s*util\s*\.\s*Random',
 'crypto_safe':r'SecureRandom|SHA-?256|AES|PBKDF2|bcrypt',
 'memory_sink':r'strcpy|strcat|memcpy|memmove|malloc|calloc|realloc|free\s*\(',
 'memory_safe':r'snprintf|strncpy|strncat|sizeof|av_assert|assert\s*\(',
 'check':r'\bif\b|\bnull\b|\bNULL\b|\blength\b|\bsize\b',
 'concat':r'\+', 'loop':r'\bfor\b|\bwhile\b', 'catch':r'\bcatch\b|\bfinally\b',
 'deserialize':r'ObjectInputStream|readObject|XMLDecoder',
 'hardcoded':r'password\s*=\s*"|passwd\s*=\s*"|getConnection\s*\(',
}
COMPILED={k:re.compile(v,re.I) for k,v in PATTERNS.items()}
FEATURE_NAMES=['log_chars','log_tokens','log_statements','brace_count']+list(PATTERNS)+['source_sql','source_cmd','source_html','source_path','sql_without_safe','html_without_safe','path_without_safe','source_sink_distance','check_per_sink']

def security_features(codes):
    rows=[]
    for code in codes:
        v={k:len(p.findall(code)) for k,p in COMPILED.items()}
        src=v['source']; sink=v['sql_sink']+v['cmd_sink']+v['html_sink']+v['path_sink']+v['memory_sink']
        sm=COMPILED['source'].search(code)
        sinks=[m.start() for k in ['sql_sink','cmd_sink','html_sink','path_sink'] for m in COMPILED[k].finditer(code)]
        dist=min((abs(x-sm.start())/max(1,len(code)) for x in sinks),default=1.) if sm else 1.
        base=[np.log1p(len(code)),np.log1p(len(TOKEN.findall(code))),np.log1p(code.count(';')),code.count('{')]
        base += [np.log1p(v[k]) for k in PATTERNS]
        base += [bool(src and v[k]) for k in ['sql_sink','cmd_sink','html_sink','path_sink']]
        base += [bool(v[a] and not v[b]) for a,b in [('sql_sink','sql_safe'),('html_sink','html_safe'),('path_sink','path_safe')]]
        base += [dist,v['check']/max(1,sink)]
        rows.append(base)
    return np.asarray(rows,dtype=np.float32)
