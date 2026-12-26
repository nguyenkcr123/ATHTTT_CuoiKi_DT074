"""Small authored regression cases; not an independent research benchmark."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def build():
    cases = []

    def add(name, body, rule=None, anchor=None, source=None):
        code = 'class Demo {\n void doPost(Request request, Response response) throws Exception {\n' + body + '\n }\n}\n'
        expected = [] if not rule else [dict(rule=rule, line=next(i for i, s in enumerate(code.splitlines(), 1) if anchor in s))]
        if source and expected:
            expected[0]['source_line'] = next(i for i, s in enumerate(code.splitlines(), 1) if source in s)
        cases.append(dict(name=name + '.java', code=code, expected=expected))

    pairs = [
        ('sql', 'sql-injection', '  stmt.executeQuery("select "+x);', '  PreparedStatement p=conn.prepareStatement("select * from t where x=?");\n  p.setString(1,x);\n  p.executeQuery();', 'executeQuery'),
        ('cmd', 'command-injection', '  Runtime.getRuntime().exec(x);', '  Runtime.getRuntime().exec("fixed-command");', '.exec'),
        ('path', 'path-traversal', '  File f=new File(x);', '  File f=new File("fixed.txt");', 'new File'),
        ('xss', 'xss', '  response.getWriter().println(x);', '  response.getWriter().println(encoder.encodeForHTML(x));', 'println'),
        ('ldap', 'ldap-injection', '  ctx.search("base", "(uid="+x+")", controls);', '  ctx.search("base", "(uid=fixed)", controls);', 'ctx.search'),
        ('xpath', 'xpath-injection', '  xpath.evaluate("//user[@id="+x+"]", document);', '  xpath.evaluate("//user[@id=$id]", document);', 'xpath.evaluate'),
    ]
    for name, rule, unsafe, safe, anchor in pairs:
        prefix = '  String x=request.getParameter("x");\n'
        add(name + '_unsafe', prefix + unsafe, rule, anchor, 'getParameter')
        add(name + '_fixed', prefix + safe)
    add('hash_unsafe', '  MessageDigest.getInstance("MD5");', 'weak-hash', 'getInstance')
    add('hash_fixed', '  MessageDigest.getInstance("SHA-256");')
    add('cipher_unsafe', '  Cipher.getInstance("AES/ECB/PKCS5Padding");', 'weak-cipher', 'getInstance')
    add('cipher_fixed', '  Cipher.getInstance("AES/GCM/NoPadding");')
    add('overwrite', '  String x=request.getParameter("x");\n  x="fixed";\n  stmt.executeQuery(x);')
    add('source_only', '  String x=request.getParameter("x");')
    add('comment_only', '  // Runtime.getRuntime().exec(request.getParameter("x"));')
    add('unrelated_source', '  String unused=request.getParameter("unused");\n  String x=request.getHeader("value");\n  stmt.executeQuery(x);', 'sql-injection', 'executeQuery', 'getHeader')
    add('multiline_sql', '  String x=request.getParameter("x");\n  stmt.executeQuery(\n    "select " + x\n  );', 'sql-injection', '"select "', 'getParameter')
    add('unicode_sql', '  // Dữ liệu: tiếng Việt\n  String x=request.getParameter("x");\n  stmt.executeQuery(x);', 'sql-injection', 'executeQuery', 'getParameter')
    return cases


if __name__ == '__main__':
    folder = HERE / 'fixtures'
    folder.mkdir(exist_ok=True)
    cases = build()
    for case in cases:
        (folder / case['name']).write_bytes(case.pop('code').encode('utf8'))
    (HERE / 'fixture_labels.json').write_text(json.dumps(cases, indent=2), encoding='utf8')
    print('Regression fixtures:', len(cases))
