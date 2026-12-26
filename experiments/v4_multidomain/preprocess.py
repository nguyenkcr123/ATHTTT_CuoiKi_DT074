"""Line-preserving, label-blind Java preprocessing and security feature extraction for DT074 V4."""
import hashlib
import re
import numpy as np

LEX = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|//[^\n]*|/\*[\s\S]*?\*/')
TOKEN = re.compile(r'[A-Za-z_$][\w$]*|\d+(?:\.\d+)?|==|!=|<=|>=|&&|\|\||\+\+|--|[^\s]')
MARKERS = re.compile(r'\b(?:\w*(?:good|bad)\w*|CWE\d+\w*|BenchmarkTest\d+|benchmark\d+)\b', re.I)

# Extended lexical security indicators (covering both OWASP and Juliet patterns, unsafe vs safe).
SEC_PATTERNS = {
    'source_web': r'getParameter|getParameterValues|getParameterMap|getParameterNames|getQueryString|getHeader|getHeaders|getCookies|getPathInfo|getRequestURI|getTheParameter|getTheValue|getTheCookies',
    'source_io': r'getenv|getProperty|readLine|readObject|Scanner|BufferedReader|InputStreamReader|Socket|ServerSocket|System\.in',
    'sql_sink': r'executeQuery|executeUpdate|executeLargeUpdate|addBatch|createStatement|execute\s*\(',
    'sql_safe': r'prepareStatement\s*\([^+]*\?|setString\s*\(|setInt\s*\(|setLong\s*\(|setObject\s*\(',
    'cmd_sink': r'Runtime\s*\.\s*getRuntime|exec\s*\(|ProcessBuilder',
    'cmd_safe': r'Arrays\s*\.\s*asList|whitelist|allowed',
    'html_sink': r'getWriter|println\s*\(|print\s*\(|format\s*\(|printf\s*\(|write\s*\(',
    'html_safe': r'encodeForHTML|escapeHtml|htmlEscape|ESAPI|StringEscapeUtils',
    'path_sink': r'new\s+(?:java\.io\.)?File(?:InputStream|OutputStream|Reader|Writer)?\s*\(|Paths\.get|Path\.of|Files\.',
    'path_safe': r'normalize\s*\(|getCanonicalPath|toRealPath|startsWith\s*\(|getName\s*\(',
    'ldap_sink': r'\.search\s*\(|DirContext|InitialDirContext',
    'ldap_safe': r'encodeForLDAP|SearchControls',
    'xpath_sink': r'XPath|evaluate\s*\(|\.compile\s*\(',
    'xpath_safe': r'setXPathVariableResolver|XPathVariableResolver',
    'crypto_weak': r'"[^"]*(?:MD5|MD2|SHA-?1|DES|DESede|RC2|RC4|Blowfish|AES/ECB)[^"]*"|Cipher\.getInstance\s*\(\s*"AES"\s*\)|java\.util\.Random|Math\.random',
    'crypto_safe': r'AES/GCM|GCMParameterSpec|SHA-?256|SHA-?384|SHA-?512|SecureRandom|PBKDF2|BCrypt|Argon2',
    'cookie_unsafe': r'setSecure\s*\(\s*false\s*\)',
    'cookie_safe': r'setSecure\s*\(\s*true\s*\)|setHttpOnly\s*\(\s*true\s*\)',
    'int_check': r'Integer\.MAX_VALUE|Integer\.MIN_VALUE|Long\.MAX_VALUE|!= 0|> 0|>= 0|< \w+\.length',
    'concat': r'\+',
    'branch': r'\bif\b|\bswitch\b|\belse\b',
    'loop': r'\bfor\b|\bwhile\b',
    'try_catch': r'\btry\b|\bcatch\b',
}
COMPILED_SEC = {k: re.compile(v, re.I) for k, v in SEC_PATTERNS.items()}
SEC_FEATURE_NAMES = (
    ['log_chars', 'log_tokens', 'log_lines', 'brace_count']
    + list(SEC_PATTERNS.keys())
    + [
        'src_x_sql', 'src_x_cmd', 'src_x_html', 'src_x_path', 'src_x_ldap', 'src_x_xpath',
        'sql_unsafe_only', 'html_unsafe_only', 'path_unsafe_only', 'crypto_unsafe_only',
        'sql_safe_only', 'crypto_safe_only', 'concat_with_sql',
    ]
)

LINE_PRIORITY = re.compile(
    r'getParameter|getHeader|getCookies|getQueryString|getenv|readLine|'
    r'execute|prepareStatement|setString|ProcessBuilder|getRuntime|\.exec\(|'
    r'FileInputStream|FileOutputStream|new\s+(?:java\.io\.)?File|Paths\.get|toRealPath|normalize|'
    r'getWriter|encodeForHTML|escapeHtml|htmlEscape|'
    r'MessageDigest|Cipher|GCMParameterSpec|SecureRandom|MD5|SHA-?1|DES|AES|'
    r'XPath|DirContext|\.search\(|setSecure|Integer\.MAX_VALUE|==|!=|\+',
    re.I,
)


def strip_comments_keep_lines(code):
    """Strip Java comments while preserving exact line count so line indices remain 1-to-1."""
    code = code.replace('\r\n', '\n').replace('\r', '\n')

    def repl(match):
        text = match.group(0)
        if text.startswith('//'):
            return ''
        if text.startswith('/*'):
            return '\n' * text.count('\n')
        return text

    return LEX.sub(repl, code)


def sanitize_line(line):
    """Label-blind sanitization of a single line without merging lines."""
    line = re.sub(r'@WebServlet\s*\([^)]*\)', '', line)
    line = MARKERS.sub('FLOW_IDENT', line)
    line = re.sub(r'\b(?:POTENTIAL_FLAW|FIX|OMITBAD|OMITGOOD)\b', 'META', line, flags=re.I)
    line = re.sub(r'\b\d{3,}\b', 'NUM', line)
    return line


def extract_clean_lines(raw_code):
    """Return list of (orig_1based_line_no, clean_token_string) preserving original line numbers."""
    stripped = strip_comments_keep_lines(raw_code)
    raw_lines = stripped.split('\n')
    first_entry_done = False
    out = []
    for idx, line in enumerate(raw_lines, start=1):
        s = sanitize_line(line)
        if re.match(r'^\s*(?:package|import)\s+[^;]+;\s*$', s):
            continue
        if not first_entry_done:
            s_new, count = re.subn(
                r'\b(?:public|private|protected)\s+(?:static\s+)?(?:void|int|String|boolean)\s+[\w$]+\s*\(',
                'void ENTRY(',
                s,
                count=1,
            )
            if count:
                s = s_new
                first_entry_done = True
        toks = TOKEN.findall(s)
        if toks:
            out.append((idx, ' '.join(toks)))
    return out


def normalize_multiline(raw_code):
    """Normalized flat token string plus clean (line_no, tokens) sequence."""
    lines = extract_clean_lines(raw_code)
    flat = ' '.join(toks for _, toks in lines)
    return flat, lines


def space_tokens(text):
    return text.split()


def digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def template_key(flat_code):
    abstracted = re.sub(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'', 'LITERAL', flat_code)
    abstracted = re.sub(r'\b\d+(?:\.\d+)?\b', 'NUMBER', abstracted)
    return digest(abstracted)


def select_lines(clean_lines, max_lines=64):
    """Keep all lines if <= max_lines; otherwise keep head, tail, and security-relevant middle lines."""
    n = len(clean_lines)
    if n <= max_lines:
        return clean_lines
    head_n = max_lines // 4
    tail_n = max_lines // 4
    mid_budget = max_lines - head_n - tail_n
    chosen = set(range(head_n)) | set(range(n - tail_n, n))
    mid_indices = list(range(head_n, n - tail_n))
    priority = [i for i in mid_indices if LINE_PRIORITY.search(clean_lines[i][1])]
    others = [i for i in mid_indices if i not in set(priority)]
    if len(priority) >= mid_budget:
        step = len(priority) / mid_budget
        picked = [priority[int(k * step)] for k in range(mid_budget)]
    else:
        picked = list(priority)
        rem = mid_budget - len(picked)
        if rem > 0 and others:
            step = len(others) / rem
            picked.extend(others[int(k * step)] for k in range(min(rem, len(others))))
    chosen.update(picked)
    return [clean_lines[i] for i in sorted(chosen)[:max_lines]]


def security_features_v4(flat_codes):
    """Rich lexical security interaction features for Stage-1 calibrated screener."""
    rows = []
    for code in flat_codes:
        v = {k: len(p.findall(code)) for k, p in COMPILED_SEC.items()}
        src = v['source_web'] + v['source_io']
        base = [
            np.log1p(len(code)),
            np.log1p(len(code.split())),
            np.log1p(code.count(';')),
            np.log1p(code.count('{')),
        ]
        base += [np.log1p(v[k]) for k in SEC_PATTERNS]
        base += [
            float(bool(src and v['sql_sink'])),
            float(bool(src and v['cmd_sink'])),
            float(bool(src and v['html_sink'])),
            float(bool(src and v['path_sink'])),
            float(bool(src and v['ldap_sink'])),
            float(bool(src and v['xpath_sink'])),
            float(bool(v['sql_sink'] and not v['sql_safe'])),
            float(bool(v['html_sink'] and not v['html_safe'])),
            float(bool(v['path_sink'] and not v['path_safe'])),
            float(bool(v['crypto_weak'] and not v['crypto_safe'])),
            float(bool(v['sql_safe'] and not v['sql_sink'])),
            float(bool(v['crypto_safe'] and not v['crypto_weak'])),
            float(bool(v['sql_sink'] and v['concat'] and not v['sql_safe'])),
        ]
        rows.append(base)
    return np.asarray(rows, dtype=np.float32)
