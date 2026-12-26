"""Bounded Java abstract interpretation for learned security features.

Not a sound Java analyzer: heap/context/exception handling are approximations.
No labels, CWE metadata, filenames or testcase IDs are read by this module.
"""
import copy,re,operator
from dataclasses import dataclass,field
from collections import Counter
from .ast_utils import parse,walk,text,roots

CONTEXTS=frozenset(['sql','cmd','html','path','ldap','xpath','trust','deserialize','regex'])
@dataclass
class Value:
    taint:frozenset=field(default_factory=frozenset)
    constant:object=None
    known:bool=False
    props:dict=field(default_factory=dict)
    items:dict=field(default_factory=dict)

def combine(values):
    values=[v for v in values if isinstance(v,Value)]
    return Value(frozenset().union(*(v.taint for v in values)))

class Analyzer:
    def __init__(self,code):
        self.b,self.root=parse(code);self.events=set();self.returns=[];self.stack=[]
        self.methods={text(n.child_by_field_name('name'),self.b):n for n in walk(self.root) if n.type=='method_declaration'}
    def txt(self,n):return text(n,self.b)
    def event(self,name,n):self.events.add((name,n.start_byte if n else -1))
    def field(self,n,name):return n.child_by_field_name(name) if n else None
    def sink(self,kind,v,n):self.event(('tainted_' if kind in v.taint else 'clean_')+kind,n)
    def expr(self,n,env,depth=0):
        if n is None or depth>80:return Value()
        typ=n.type;raw=self.txt(n);kids=n.named_children
        if typ in ('identifier','type_identifier'):return env.get(raw,Value())
        if typ in ('true','false','boolean_literal'):return Value(constant=raw=='true',known=True)
        if typ=='null_literal':return Value(constant=None,known=True)
        if 'integer_literal' in typ or 'floating_point_literal' in typ:
            try:return Value(constant=float(raw.rstrip('fFdDlL').replace('_','')),known=True)
            except ValueError:return Value()
        if typ in ('string_literal','character_literal'):return Value(constant=raw[1:-1],known=True)
        if typ in ('parenthesized_expression','cast_expression'):
            return self.expr(kids[-1],env,depth+1) if kids else Value()
        if typ=='field_access':
            obj=self.expr(self.field(n,'object'),env,depth+1);name=self.txt(self.field(n,'field'))
            if name in ('MAX_VALUE','MIN_VALUE'):return Value(constant=2**31-1 if name=='MAX_VALUE' else -2**31,known=True)
            return obj.props.get(name,obj)
        if typ=='array_initializer':
            vals=[self.expr(c,env,depth+1) for c in kids];v=combine(vals);v.items={i:x for i,x in enumerate(vals)};return v
        if typ=='array_creation_expression':
            init=next((c for c in kids if c.type=='array_initializer'),None)
            return self.expr(init,env,depth+1) if init else Value()
        if typ=='array_access':
            obj=self.expr(self.field(n,'array'),env,depth+1);ix=self.expr(self.field(n,'index'),env,depth+1)
            return obj.items.get(ix.constant,combine([obj]+list(obj.items.values()))) if ix.known else combine([obj]+list(obj.items.values()))
        if typ=='ternary_expression':
            cond=self.expr(self.field(n,'condition'),env,depth+1)
            if cond.known:return self.expr(self.field(n,'consequence') if cond.constant else self.field(n,'alternative'),env,depth+1)
            return combine([self.expr(self.field(n,'consequence'),env,depth+1),self.expr(self.field(n,'alternative'),env,depth+1)])
        if typ=='unary_expression':
            v=self.expr(kids[-1],env,depth+1) if kids else Value()
            if v.known:
                try:return Value(constant=(not v.constant) if raw.startswith('!') else -v.constant if raw.startswith('-') else v.constant,known=True)
                except TypeError:pass
            return v
        if typ=='binary_expression':
            left=self.field(n,'left');right=self.field(n,'right');a=self.expr(left,env,depth+1);b=self.expr(right,env,depth+1);op=self.txt(self.field(n,'operator'))
            if not op and left and right:op=self.b[left.end_byte:right.start_byte].decode().strip()
            if a.known and b.known:
                ops={'+':operator.add,'-':operator.sub,'*':operator.mul,'/':operator.truediv,'%':operator.mod,'==':operator.eq,'!=':operator.ne,'>':operator.gt,'<':operator.lt,'>=':operator.ge,'<=':operator.le,'&&':lambda x,y:bool(x and y),'||':lambda x,y:bool(x or y)}
                try:
                    if op in ops:return Value(constant=ops[op](a.constant,b.constant),known=True)
                except (TypeError,ZeroDivisionError,ValueError):pass
            return combine([a,b])
        if typ=='assignment_expression':
            left=self.field(n,'left');right=self.field(n,'right');v=self.expr(right,env,depth+1);old=self.expr(left,env,depth+1)
            op=self.txt(self.field(n,'operator'))
            if op and op!='=':v=combine([old,v])
            if left and left.type=='identifier':
                if old.taint and not v.taint:self.event('taint_overwritten',n)
                env[self.txt(left)]=v
            elif left and left.type=='array_access':
                obj=self.expr(self.field(left,'array'),env,depth+1);ix=self.expr(self.field(left,'index'),env,depth+1);obj.items[ix.constant if ix.known else '*']=v
            elif left and left.type=='field_access':
                obj=self.expr(self.field(left,'object'),env,depth+1);obj.props[self.txt(self.field(left,'field'))]=v
            return v
        if typ=='object_creation_expression':
            name=self.txt(self.field(n,'type'));argsnode=self.field(n,'arguments');args=[self.expr(c,env,depth+1) for c in (argsnode.named_children if argsnode else [])];v=combine(args);v.props['type']=name
            if re.search(r'(?:^|\.)Random$',name) and 'SecureRandom' not in name:self.event('weak_random',n)
            if name.endswith('Cookie'):v.props['secure']=Value(constant=False,known=True)
            if re.search(r'FileInputStream|FileOutputStream|FileReader|FileWriter|^File$|\.File$',name):self.sink('path',combine(args),n)
            if 'ProcessBuilder' in name:self.sink('cmd',combine(args),n)
            return v
        if typ=='method_invocation':return self.call(n,env,depth+1)
        return combine([self.expr(c,env,depth+1) for c in kids if c.type not in ('modifiers','annotation','marker_annotation')])
    def call(self,n,env,depth):
        name=self.txt(self.field(n,'name'));objnode=self.field(n,'object');obj=self.expr(objnode,env,depth+1);receiver=self.txt(objnode);argnode=self.field(n,'arguments');args=[self.expr(c,env,depth+1) for c in (argnode.named_children if argnode else [])]
        allargs=combine(args);first=args[0] if args else Value()
        if name in ('getParameter','getParameterValues','getParameterMap','getHeader','getHeaders','getQueryString','getCookies','getValue','getenv','readLine','getTheParameter','getInputStream','getReader','getPathInfo','getRemoteAddr') or (name=='getProperty' and 'System' in receiver):
            self.event('source',n);return Value(CONTEXTS)
        safe={'encodeForHTML':'html','encodeForHTMLAttribute':'html','escapeHtml':'html','escapeHtml4':'html','encodeForJavaScript':'html','encodeForLDAP':'ldap','encodeForDN':'ldap','encodeForXPath':'xpath','escapeSql':'sql'}
        if name in safe:
            self.event('sanitizer_'+safe[name],n);v=combine([obj]+args);v.taint=v.taint-{safe[name]};return v
        if name in self.methods and name not in self.stack and len(self.stack)<5:
            self.event('internal_helper',n);return self.method(self.methods[name],args)
        if name in ('execute','executeQuery','executeUpdate','executeLargeUpdate','addBatch','prepareStatement','prepareCall'):
            self.sink('sql',first,n)
        if name in ('exec','execCommand') or (name=='start' and 'ProcessBuilder' in str(obj.props.get('type',''))):self.sink('cmd',allargs if args else obj,n)
        if name in ('print','println','write','format') and ('getWriter' in receiver or obj.props.get('writer')):self.sink('html',allargs,n)
        if name in ('search','lookup','query') and name!='query':self.sink('ldap',allargs,n)
        if name in ('evaluate','compile'):
            if 'Pattern' in receiver:self.sink('regex',first,n)
            else:self.sink('xpath',first,n)
        if name=='setAttribute' and args:self.sink('trust',args[-1],n)
        if name=='readObject':self.sink('deserialize',obj,n)
        if name=='getInstance' and first.known and isinstance(first.constant,str):
            alg=first.constant.upper()
            if re.search(r'MD5|MD2|SHA-?1|^DES|RC[24]|/ECB',alg):self.event('weak_crypto',n)
            else:self.event('strong_crypto',n)
        if name=='random' and ('Math' in receiver or 'Random' in receiver):self.event('weak_random',n)
        if name=='getWriter':return Value(props={'writer':True})
        if name=='setSecure':obj.props['secure']=first;return Value()
        if name=='addCookie':
            secure=first.props.get('secure',Value())
            self.event('secure_cookie' if secure.known and secure.constant else 'insecure_cookie',n)
        if name in ('put','set','add'):
            if len(args)>=2:
                obj.items[args[0].constant if args[0].known else '*']=args[1]
            elif args:obj.items[len(obj.items)]=args[0]
            return Value()
        if name in ('get','elementAt'):
            if first.known and first.constant in obj.items:return obj.items[first.constant]
            return combine([obj]+list(obj.items.values()))
        if name=='clear':obj.items.clear();obj.taint=frozenset();return Value()
        if name in ('append','insert'):
            obj.taint=combine([obj]+args).taint;return obj
        if name=='length' and obj.known and isinstance(obj.constant,str):return Value(constant=len(obj.constant),known=True)
        if name in ('equals','equalsIgnoreCase') and obj.known and first.known:
            a=obj.constant;b=first.constant
            if name=='equalsIgnoreCase':a=str(a).lower();b=str(b).lower()
            return Value(constant=a==b,known=True)
        if name in ('substring','trim','toUpperCase','toLowerCase','toString','valueOf','replace','replaceAll','decode','encode','concat'):
            return combine([obj]+args)
        self.event('unknown_call',n)
        return combine([obj]+args)
    def merge(self,a,b):
        result={}
        for k in set(a)|set(b):
            x=a.get(k,Value());y=b.get(k,Value());v=combine([x,y])
            if x.known and y.known and x.constant==y.constant:v.constant=x.constant;v.known=True
            for prop in set(x.props)|set(y.props):
                xx=x.props.get(prop);yy=y.props.get(prop)
                if isinstance(xx,Value) and isinstance(yy,Value):v.props[prop]=combine([xx,yy])
                elif xx==yy:v.props[prop]=xx
            result[k]=v
        return result
    def stmt(self,n,env):
        if n is None:return
        typ=n.type
        if typ=='block' or typ in ('constructor_body','switch_block_statement_group'):
            for child in n.named_children:
                if self.stmt(child,env)=='return':return 'return'
        elif typ=='local_variable_declaration':
            for child in n.named_children:
                if child.type=='variable_declarator':env[self.txt(self.field(child,'name'))]=self.expr(self.field(child,'value'),env)
        elif typ=='expression_statement':
            for child in n.named_children:self.expr(child,env)
        elif typ=='if_statement':
            cond=self.expr(self.field(n,'condition'),env)
            if cond.known:
                self.event('constant_branch',n);return self.stmt(self.field(n,'consequence') if cond.constant else self.field(n,'alternative'),env)
            self.event('unknown_branch',n);a=copy.deepcopy(env);b=copy.deepcopy(env);ra=self.stmt(self.field(n,'consequence'),a);rb=self.stmt(self.field(n,'alternative'),b);env.update(self.merge(a,b))
            if ra==rb=='return':return 'return'
        elif typ in ('for_statement','while_statement','do_statement','enhanced_for_statement'):
            if typ=='enhanced_for_statement':env[self.txt(self.field(n,'name'))]=self.expr(self.field(n,'value'),env)
            else:
                init=self.field(n,'init')
                if init:self.stmt(init,env) if init.type=='local_variable_declaration' else self.expr(init,env)
                cond=self.expr(self.field(n,'condition'),env)
                if cond.known and not cond.constant and typ!='do_statement':self.event('constant_branch',n);return
            before=copy.deepcopy(env);self.stmt(self.field(n,'body'),env);env.update(self.merge(before,env))
        elif typ=='return_statement':
            self.returns.append(combine([self.expr(c,env) for c in n.named_children]));return 'return'
        elif typ in ('break_statement','continue_statement'):return
        elif typ in ('try_statement','try_with_resources_statement'):
            for child in n.named_children:
                if child.type in ('block','catch_clause','finally_clause'):self.stmt(child,env)
                elif child.type=='resource_specification':
                    for resource in child.named_children:self.expr(resource,env)
        elif typ in ('catch_clause','finally_clause','synchronized_statement'):
            for child in n.named_children:
                if child.type=='block':self.stmt(child,env)
        elif typ in ('switch_expression','switch_statement'):
            cond=self.expr(self.field(n,'condition'),env);body=self.field(n,'body');groups=body.named_children if body else []
            selected=[];default=[]
            for group in groups:
                label=next((c for c in group.named_children if c.type=='switch_label'),None)
                if not label:continue
                if 'default' in self.txt(label):default.append(group)
                vals=[self.expr(c,env) for c in label.named_children]
                if any(v.known and cond.known and v.constant==cond.constant for v in vals):selected.append(group)
            if cond.known:
                self.event('constant_branch',n)
                for group in selected or default:self.stmt(group,env)
            else:
                before=copy.deepcopy(env)
                for group in groups:
                    branch=copy.deepcopy(before);self.stmt(group,branch);env.update(self.merge(env,branch))
        else:
            if typ.endswith('_declaration') and typ not in ('field_declaration',):return
            for c in n.named_children:
                if c.type.endswith('_statement') or c.type=='block':self.stmt(c,env)
                elif typ not in ('switch_label',):self.expr(c,env)
    def method(self,node,args):
        name=self.txt(self.field(node,'name'));self.stack.append(name);env={}
        params=self.field(node,'parameters');ps=[p for p in (params.named_children if params else []) if p.type in ('formal_parameter','spread_parameter')]
        for i,p in enumerate(ps):env[self.txt(self.field(p,'name'))]=args[i] if i<len(args) else Value()
        oldreturns=self.returns;self.returns=[];self.stmt(self.field(node,'body'),env);ret=combine(self.returns);self.returns=oldreturns;self.stack.pop();return ret
    def features(self):
        entry=self.methods.get('doPost') or self.methods.get('ENTRY')
        if entry:self.method(entry,[])
        else:
            for n in roots(self.root,self.b):
                if n.type=='method_declaration':self.method(n,[])
        count=Counter(k for k,_ in self.events);out={'flow:'+k:float(v) for k,v in count.items()}
        out['parse:error']=float(self.root.has_error);out['parse:nodes']=sum(1 for _ in walk(self.root));out['parse:methods']=len(self.methods)
        for k in CONTEXTS:
            out.setdefault('flow:tainted_'+k,0.);out.setdefault('flow:clean_'+k,0.)
        return out

def features(code):return Analyzer(code).features()
