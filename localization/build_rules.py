"""Build the project's upgraded explicit Java rules for Semgrep CE (v2: FQN-aware, regex crypto, propagators, fix diffs)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

SOURCES = [
    *[{'pattern': f'$R.{name}(...)', 'exact': True} for name in [
        'getParameter', 'getParameterValues', 'getParameterNames', 'getParameterMap',
        'getHeader', 'getHeaders', 'getHeaderNames', 'getCookies',
        'getQueryString', 'getPathInfo', 'getRequestURI', 'getRequestURL',
        'getTheParameter', 'getTheValue', 'getTheCookies', 'getTheHeader',
        'getInputStream', 'getReader',
    ]],
    {'pattern': 'System.getenv(...)', 'exact': True},
    {'pattern': '$S.nextLine()', 'exact': True},
    {'pattern': '$B.readLine()', 'exact': True},
]

PROPAGATORS = [
    {'pattern': '$MAP.put($K, $V)', 'from': '$V', 'to': '$MAP'},
    {'pattern': '$LIST.add($V)', 'from': '$V', 'to': '$LIST'},
    {'pattern': '$LIST.add($I, $V)', 'from': '$V', 'to': '$LIST'},
    {'pattern': '$SB.append($V)', 'from': '$V', 'to': '$SB'},
    {'pattern': '$SB.insert($I, $V)', 'from': '$V', 'to': '$SB'},
    {'pattern': 'new StringBuilder($V)', 'from': '$V', 'to': '$SB'},
    {'pattern': '$V = $MAP.get($K)', 'from': '$MAP', 'to': '$V'},
    {'pattern': '$V = $LIST.get($I)', 'from': '$LIST', 'to': '$V'},
    {'pattern': '$ARR[$I] = $V', 'from': '$V', 'to': '$ARR'},
]


def sink(pattern, focus):
    return {'patterns': [{'pattern': pattern}, {'focus-metavariable': focus}]}


def rule(name, cwe, title, advice, fix_before, fix_after, sinks=None, pattern_either=None, sanitizers=None):
    r = {
        'id': 'dt074.java.' + name,
        'languages': ['java'],
        'severity': 'WARNING',
        'message': title,
        'metadata': {
            'cwe': cwe,
            'title_vi': title,
            'advice_vi': advice,
            'fix_before': fix_before,
            'fix_after': fix_after,
            'authorship': 'DT074 project rule v2; Semgrep CE engine',
        },
    }
    if sinks:
        r.update(
            mode='taint',
            **{
                'pattern-sources': SOURCES,
                'pattern-propagators': PROPAGATORS,
                'pattern-sinks': sinks,
            },
        )
        if sanitizers:
            r['pattern-sanitizers'] = [{'pattern': p, 'exact': True} for p in sanitizers]
    else:
        r['pattern-either'] = pattern_either
    return r


def weak_algo_patterns(calls, regex):
    out = []
    for call in calls:
        out.append({
            'patterns': [
                {'pattern': call},
                {'metavariable-regex': {'metavariable': '$ALGO', 'regex': regex}},
            ]
        })
    return out


def build():
    rules = [
        rule(
            'sql-injection', 'CWE-89',
            'Dữ liệu bên ngoài đi vào câu SQL',
            'Dùng PreparedStatement với dấu ? và setString/setInt; không ghép trực tiếp đầu vào vào câu SQL.',
            'String sql = "SELECT * FROM users WHERE name = \'" + user + "\'";\nstmt.executeQuery(sql);',
            'PreparedStatement ps = conn.prepareStatement("SELECT * FROM users WHERE name = ?");\nps.setString(1, user);\nps.executeQuery();',
            sinks=[
                *[sink(f'$S.{m}($QUERY, ...)', '$QUERY') for m in [
                    'executeQuery', 'executeUpdate', 'execute', 'executeLargeUpdate',
                    'addBatch', 'prepareStatement', 'prepareCall',
                ]],
                *[sink(f'$JT.{m}($QUERY, ...)', '$QUERY') for m in [
                    'queryForObject', 'queryForList', 'queryForRowSet', 'queryForMap', 'batchUpdate',
                ]],
            ],
        ),
        rule(
            'command-injection', 'CWE-78',
            'Dữ liệu bên ngoài đi vào lệnh hệ thống',
            'Tránh đưa đầu vào người dùng vào lệnh shell. Dùng danh sách lệnh cố định (allowlist) và truyền tham số tách biệt.',
            'Runtime.getRuntime().exec("ping " + host);',
            'if (!ALLOWED.contains(action)) throw new IllegalArgumentException();\nnew ProcessBuilder("/usr/bin/java", "-version").start();',
            sinks=[
                sink('$R.exec($CMD, ...)', '$CMD'),
                sink('new ProcessBuilder($CMD, ...)', '$CMD'),
                sink('$PB.command($CMD, ...)', '$CMD'),
            ],
        ),
        rule(
            'path-traversal', 'CWE-22',
            'Dữ liệu bên ngoài đi vào đường dẫn tệp',
            'Chuẩn hóa đường dẫn bằng toRealPath()/normalize() và kiểm tra đường dẫn kết quả phải nằm trong thư mục gốc cho phép.',
            'FileInputStream fis = new FileInputStream("/data/" + filename);',
            'Path root = Path.of("/data").toRealPath();\nPath target = root.resolve(filename).toRealPath();\nif (!target.startsWith(root)) throw new SecurityException();\nFiles.newInputStream(target);',
            sinks=[
                *[sink(f'new {cls}($PATH, ...)', '$PATH') for cls in [
                    'File', 'java.io.File',
                    'FileInputStream', 'java.io.FileInputStream',
                    'FileOutputStream', 'java.io.FileOutputStream',
                    'FileReader', 'java.io.FileReader',
                    'FileWriter', 'java.io.FileWriter',
                    'RandomAccessFile', 'java.io.RandomAccessFile',
                ]],
                sink('new File($BASE, $PATH)', '$PATH'),
                sink('new java.io.File($BASE, $PATH)', '$PATH'),
                sink('Paths.get($PATH, ...)', '$PATH'),
                sink('java.nio.file.Paths.get($PATH, ...)', '$PATH'),
                sink('Path.of($PATH, ...)', '$PATH'),
                sink('java.nio.file.Path.of($PATH, ...)', '$PATH'),
            ],
            sanitizers=[
                '$P.toRealPath(...)',
                '$P.getCanonicalPath()',
                '$P.normalize()',
                'FilenameUtils.getName(...)',
            ],
        ),
        rule(
            'xss', 'CWE-79',
            'Dữ liệu bên ngoài được ghi vào phản hồi HTML',
            'Mã hóa dữ liệu theo ngữ cảnh HTML (ESAPI / HtmlUtils / StringEscapeUtils) trước khi xuất ra response và đặt Content-Type rõ ràng.',
            'response.getWriter().println("<p>Hello " + name + "</p>");',
            'String safe = Encode.forHtml(name);\nresponse.getWriter().println("<p>Hello " + safe + "</p>");',
            sinks=[
                sink(f'$R.getWriter().{m}($DATA, ...)', '$DATA')
                for m in ['print', 'println', 'write', 'format', 'printf', 'append']
            ] + [
                sink('$R.getWriter().format($FMT, $DATA, ...)', '$DATA'),
                sink('$R.getWriter().printf($FMT, $DATA, ...)', '$DATA'),
            ],
            sanitizers=[
                '$E.encodeForHTML(...)',
                '$E.encodeForHTMLAttribute(...)',
                '$E.encodeForJavaScript(...)',
                'Encode.forHtml(...)',
                'StringEscapeUtils.escapeHtml4(...)',
                'StringEscapeUtils.escapeHtml(...)',
                'HtmlUtils.htmlEscape(...)',
            ],
        ),
        rule(
            'ldap-injection', 'CWE-90',
            'Dữ liệu bên ngoài đi vào bộ lọc LDAP',
            'Dùng bộ lọc LDAP có tham số (ví dụ "(uid={0})" kèm mảng tham số) hoặc escape đầu vào bằng ESAPI.encoder().encodeForLDAP().',
            'ctx.search("ou=people", "(uid=" + user + ")", controls);',
            'ctx.search("ou=people", "(uid={0})", new Object[]{user}, controls);',
            sinks=[
                sink('$C.search($BASE, $FILTER, $CONTROLS)', '$FILTER'),
                sink('$C.search($BASE, $FILTER, $ARGS, $CONTROLS)', '$FILTER'),
            ],
            sanitizers=['$E.encodeForLDAP(...)'],
        ),
        rule(
            'xpath-injection', 'CWE-643',
            'Dữ liệu bên ngoài đi vào biểu thức XPath',
            'Dùng XPathVariableResolver với biến $var thay vì ghép chuỗi đầu vào vào biểu thức XPath.',
            'xpath.evaluate("//user[@name=\'" + user + "\']", doc);',
            'xpath.setXPathVariableResolver(v -> user);\nxpath.evaluate("//user[@name=$u]", doc);',
            sinks=[
                sink('$X.evaluate($QUERY, ...)', '$QUERY'),
                sink('$X.compile($QUERY)', '$QUERY'),
            ],
        ),
        rule(
            'weak-hash', 'CWE-328',
            'Sử dụng thuật toán băm yếu (MD2/MD5/SHA-1)',
            'Thay MD2/MD5/SHA-1 bằng SHA-256 hoặc SHA-3 để kiểm tra toàn vẹn; với mật khẩu hãy dùng Argon2, BCrypt hoặc PBKDF2.',
            'MessageDigest md = MessageDigest.getInstance("MD5");',
            'MessageDigest md = MessageDigest.getInstance("SHA-256");',
            pattern_either=weak_algo_patterns(
                [
                    'MessageDigest.getInstance($ALGO, ...)',
                    'java.security.MessageDigest.getInstance($ALGO, ...)',
                    'DigestUtils.getDigest($ALGO)',
                    'org.apache.commons.codec.digest.DigestUtils.getDigest($ALGO)',
                ],
                r'(?i)^["\'](MD2|MD4|MD5|SHA-?1)["\']$',
            ) + [
                {'pattern': 'DigestUtils.md5(...)'},
                {'pattern': 'DigestUtils.md5Hex(...)'},
                {'pattern': 'DigestUtils.sha1(...)'},
                {'pattern': 'DigestUtils.sha1Hex(...)'},
                {'pattern': 'DigestUtils.getMd5Digest()'},
                {'pattern': 'DigestUtils.getSha1Digest()'},
                {'pattern': 'org.apache.commons.codec.digest.DigestUtils.md5(...)'},
                {'pattern': 'org.apache.commons.codec.digest.DigestUtils.md5Hex(...)'},
                {'pattern': 'org.apache.commons.codec.digest.DigestUtils.sha1(...)'},
                {'pattern': 'org.apache.commons.codec.digest.DigestUtils.sha1Hex(...)'},
                {'pattern': 'org.apache.commons.codec.digest.DigestUtils.getMd5Digest()'},
                {'pattern': 'org.apache.commons.codec.digest.DigestUtils.getSha1Digest()'},
            ],
        ),
        rule(
            'weak-cipher', 'CWE-327',
            'Sử dụng thuật toán hoặc chế độ mã hóa yếu (DES/RC2/RC4/ECB)',
            'Loại bỏ DES, 3DES, RC2, RC4, Blowfish và chế độ AES/ECB; chuyển sang mã hóa có xác thực AES/GCM/NoPadding kèm nonce ngẫu nhiên 12 byte.',
            'Cipher c = Cipher.getInstance("DES/CBC/PKCS5Padding");',
            'Cipher c = Cipher.getInstance("AES/GCM/NoPadding");\nc.init(Cipher.ENCRYPT_MODE, key, new GCMParameterSpec(128, nonce));',
            pattern_either=weak_algo_patterns(
                [
                    'Cipher.getInstance($ALGO, ...)',
                    'javax.crypto.Cipher.getInstance($ALGO, ...)',
                ],
                r'(?i)^["\'](DES($|/)|DESede($|/)|3DES($|/)|RC2($|/)|RC4($|/)|ARCFOUR($|/)|Blowfish($|/)|AES$|AES/ECB/|PBEWithMD5|PBEWithSHA1)',
            ),
        ),
    ]
    return {'rules': rules}


if __name__ == '__main__':
    (HERE / 'rules.json').write_text(json.dumps(build(), ensure_ascii=False, indent=2), encoding='utf8')
    print('Built 8 upgraded local Java rules (v2)')
