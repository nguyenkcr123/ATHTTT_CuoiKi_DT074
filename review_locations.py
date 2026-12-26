"""Heuristic Java review locations, separate from classifier predictions."""
from experiments.v3_ast.semflow import Analyzer

RULES = {
    'tainted_sql': ('Nghi vấn SQL Injection', ['CWE-89'], 'Dùng PreparedStatement với tham số; tránh ghép đầu vào vào câu SQL.'),
    'tainted_cmd': ('Nghi vấn Command Injection', ['CWE-78'], 'Tránh ghép đầu vào vào lệnh hệ thống; giới hạn lệnh và tham số được phép.'),
    'tainted_html': ('Nghi vấn XSS', ['CWE-79'], 'Mã hóa đầu ra đúng ngữ cảnh HTML trước khi hiển thị dữ liệu người dùng.'),
    'tainted_path': ('Nghi vấn Path Traversal', ['CWE-22'], 'Chuẩn hóa đường dẫn và kiểm tra đường dẫn cuối cùng nằm trong thư mục cho phép.'),
    'tainted_ldap': ('Nghi vấn LDAP Injection', ['CWE-90'], 'Escape đầu vào đúng ngữ cảnh bộ lọc LDAP.'),
    'tainted_xpath': ('Nghi vấn XPath Injection', ['CWE-643'], 'Dùng biến hoặc tham số XPath thay vì ghép chuỗi đầu vào.'),
    'tainted_trust': ('Nghi vấn vi phạm ranh giới tin cậy', ['CWE-501'], 'Kiểm tra dữ liệu trước khi đưa vào vùng tin cậy hoặc thuộc tính phiên.'),
    'tainted_deserialize': ('Nghi vấn giải tuần tự dữ liệu không tin cậy', ['CWE-502'], 'Tránh giải tuần tự dữ liệu không tin cậy; giới hạn kiểu dữ liệu được chấp nhận.'),
    'tainted_regex': ('Đầu vào không tin cậy trong biểu thức chính quy', ['CWE-1333'], 'Kiểm soát mẫu biểu thức và giới hạn đầu vào; cần kiểm tra thêm nguy cơ ReDoS.'),
    'weak_crypto': ('Thuật toán mật mã hoặc băm yếu', ['CWE-327', 'CWE-328'], 'Rà soát thuật toán và mục đích sử dụng; chọn cơ chế hiện đại phù hợp.'),
    'weak_random': ('Bộ sinh ngẫu nhiên cần rà soát', ['CWE-330'], 'Nếu giá trị dùng cho bảo mật, dùng SecureRandom thay cho Random hoặc Math.random.'),
    'insecure_cookie': ('Cookie chưa được xác nhận có cờ Secure', ['CWE-614'], 'Nếu cookie cần bảo vệ qua HTTPS, đặt Secure; rà soát thêm HttpOnly và SameSite.'),
}


def review(code):
    analyzer = Analyzer(code)
    analyzer.features()
    original = code.encode('utf8')
    # The existing parser may wrap a method snippet in a synthetic class.
    prefix = 0 if analyzer.b == original else analyzer.b.find(original)
    lines = code.splitlines()
    findings, sources = [], []
    for kind, position in sorted(analyzer.events, key=lambda event: (event[1], event[0])):
        if prefix < 0 or not prefix <= position < prefix + len(original):
            continue
        offset = position - prefix
        line = original[:offset].count(b'\n') + 1
        column = len(original[:offset].rsplit(b'\n', 1)[-1].decode('utf8')) + 1
        location = dict(line=line, column=column, code=lines[line - 1],
                        context=[dict(line=i + 1, code=lines[i]) for i in range(max(0, line - 2), min(len(lines), line + 1))])
        if kind == 'source':
            sources.append(location)
        elif kind in RULES:
            title, cwe, advice = RULES[kind]
            findings.append(dict(location, kind=kind, title=title, cwe=cwe, advice=advice))
    return dict(findings=findings[:40], total_findings=len(findings), sources=sources[:20],
                parse_has_errors=bool(analyzer.root.has_error),
                method='bounded_static_flow_rules',
                scope='Vị trí do bộ quy tắc phân tích tĩnh gợi ý, không phải vị trí do SelectiveCNN xác định. Chưa đánh giá độ chính xác định vị; có thể báo nhầm hoặc bỏ sót.')
