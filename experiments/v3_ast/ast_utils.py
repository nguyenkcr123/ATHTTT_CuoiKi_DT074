import re,hashlib
import tree_sitter_java
from tree_sitter import Language,Parser
JAVA=Language(tree_sitter_java.language())
API=re.compile(r'^(?:get|set|add|put|read|write|exec|execute|encode|escape|prepare|create|next|send|print|hash|digest|compile|evaluate|search|lookup|doFinal|update|init|random|start|toString|valueOf|replace|contains|startsWith|equals|charAt|substring|trim|length|size|remove|append|insert|parse|decode|normalize|close)')

def sanitize(code):
    from src.preprocessing import strip_comments
    code=strip_comments(code)
    code=re.sub(r'^\s*(?:package|import)\s+[^;]+;','',code,flags=re.M)
    code=re.sub(r'@WebServlet\s*\([^)]*\)','',code)
    code=re.sub(r'\b(?:BenchmarkTest\d+|benchmark\d+|CWE\d+\w*)\b','CASE_ID',code,flags=re.I)
    return code

def parse(code):
    parser=Parser(JAVA);b=code.encode('utf8');tree=parser.parse(b)
    if not any(c.type in ('class_declaration','interface_declaration') for c in tree.root_node.named_children):
        b=('class Sample { '+code+' }').encode('utf8');tree=parser.parse(b)
    return b,tree.root_node

def walk(node):
    stack=[node]
    while stack:
        n=stack.pop();yield n;stack.extend(reversed(n.named_children))

def text(node,b):return b[node.start_byte:node.end_byte].decode('utf8') if node else ''

def roots(root,b):
    ms=[n for n in walk(root) if n.type=='method_declaration']
    has_post=any(text(n.child_by_field_name('name'),b)=='doPost' for n in ms)
    selected=[n for n in ms if text(n.child_by_field_name('name'),b) not in (('doGet','ENTRY') if has_post else ('doGet',))]
    return selected or ms or [root]

def tokens(code):
    b,root=parse(code);out=[]
    for method in roots(root,b):
        for n in walk(method):
            if 'comment' in n.type or n.type in ('modifiers','marker_annotation','annotation'):continue
            if n.type in ('identifier','type_identifier') or 'literal' in n.type:continue
            out.append(n.type)
            if n.parent is not None:out.append(n.parent.type+'>'+n.type)
            if n.type in ('method_invocation','object_creation_expression'):
                name=text(n.child_by_field_name('name') or n.child_by_field_name('type'),b)
                if re.search(r'good|bad|Benchmark|CWE\d',name,re.I):name='CALL'
                out.append('API:'+name)
    return out

def skeleton(code):
    # Node shape plus method API names. No variable names, literal values or metadata.
    return hashlib.sha256(' '.join(tokens(code)).encode()).hexdigest()
