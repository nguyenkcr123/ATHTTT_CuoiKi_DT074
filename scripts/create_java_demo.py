"""Create paired, authored Java demos without changing classifier or rules."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'DEMO_JAVA'


def examples():
    # Both versions keep the same class/file name: their directory is not model input.
    return [
        ('SqlExample', 'SQL Injection', 'sql-injection', 'CWE-89',
         'import jakarta.servlet.http.HttpServletRequest;\nimport java.sql.*;',
         '    public void search(HttpServletRequest request, Connection connection) throws Exception {',
         '        String user = request.getParameter("user");\n        String query = "SELECT id FROM users WHERE name = \'" + user + "\'";\n        try (Statement statement = connection.createStatement()) {\n            statement.executeQuery(query);\n        }',
         '        String user = request.getParameter("user");\n        try (PreparedStatement statement = connection.prepareStatement("SELECT id FROM users WHERE name = ?")) {\n            statement.setString(1, user);\n            statement.executeQuery();\n        }', 'statement.executeQuery(query)',
         'Ghép đầu vào vào SQL / dùng PreparedStatement và tham số.'),
        ('CommandExample', 'Command Injection', 'command-injection', 'CWE-78',
         'import jakarta.servlet.http.HttpServletRequest;',
         '    public Process run(HttpServletRequest request) throws Exception {',
         '        String command = request.getParameter("command");\n        return Runtime.getRuntime().exec(command);',
         '        String action = request.getParameter("action");\n        if (!"version".equals(action)) {\n            throw new IllegalArgumentException("Unsupported action");\n        }\n        String javaExecutable = java.nio.file.Path.of(System.getProperty("java.home"), "bin", "java").toString();\n        return new ProcessBuilder(javaExecutable, "-version").start();', 'Runtime.getRuntime().exec(command)',
         'Cho đầu vào quyết định lệnh / chỉ cho phép một hành động với lệnh và tham số cố định.'),
        ('PathExample', 'Path Traversal', 'path-traversal', 'CWE-22',
         'import jakarta.servlet.http.HttpServletRequest;\nimport java.io.File;\nimport java.nio.file.*;',
         '    public String read(HttpServletRequest request, Path base) throws Exception {',
         '        String name = request.getParameter("file");\n        File target = new File(base.toString(), name);\n        return Files.readString(target.toPath());',
         '        String name = request.getParameter("file");\n        Path root = base.toRealPath();\n        Path target = root.resolve(name).toRealPath();\n        if (!target.startsWith(root) || !Files.isRegularFile(target)) {\n            throw new SecurityException("Path outside permitted directory");\n        }\n        return Files.readString(target);', 'File target = new File',
         'Đọc đường dẫn do người dùng cung cấp / kiểm tra đường dẫn thực nằm trong thư mục cho phép. Ví dụ giả định thư mục không bị người khác sửa đồng thời.'),
        ('XssExample', 'Cross-Site Scripting', 'xss', 'CWE-79',
         'import jakarta.servlet.http.HttpServletRequest;\nimport jakarta.servlet.http.HttpServletResponse;',
         '    public void display(HttpServletRequest request, HttpServletResponse response) throws Exception {',
         '        response.setContentType("text/html;charset=UTF-8");\n        String name = request.getParameter("name");\n        response.getWriter().println("<p>Hello " + name + "</p>");',
         '        response.setContentType("text/html;charset=UTF-8");\n        String requested = request.getParameter("name");\n        String name;\n        if ("alice".equals(requested)) {\n            name = "Alice";\n        } else {\n            name = "Guest";\n        }\n        response.getWriter().println("<p>Hello " + name + "</p>");', 'response.getWriter().println',
         'Ghi trực tiếp đầu vào vào HTML / chỉ xuất các giá trị hằng thuộc danh sách cho phép. Nếu cần hiển thị văn bản tùy ý, phải mã hóa đúng ngữ cảnh HTML.'),
        ('LdapExample', 'LDAP Injection', 'ldap-injection', 'CWE-90',
         'import jakarta.servlet.http.HttpServletRequest;\nimport javax.naming.directory.*;',
         '    public void lookup(HttpServletRequest request, DirContext context) throws Exception {',
         '        String user = request.getParameter("user");\n        SearchControls controls = new SearchControls();\n        context.search("ou=people", "(uid=" + user + ")", controls);',
         '        String user = request.getParameter("user");\n        SearchControls controls = new SearchControls();\n        context.search("ou=people", "(uid={0})", new Object[] {user}, controls);', 'context.search',
         'Ghép chuỗi bộ lọc LDAP / dùng tham số của bộ lọc.'),
        ('XpathExample', 'XPath Injection', 'xpath-injection', 'CWE-643',
         'import jakarta.servlet.http.HttpServletRequest;\nimport javax.xml.xpath.*;\nimport org.w3c.dom.Document;',
         '    public String lookup(HttpServletRequest request, Document document) throws Exception {',
         '        String user = request.getParameter("user");\n        XPath xpath = XPathFactory.newInstance().newXPath();\n        return xpath.evaluate("/users/user[@name=\'" + user + "\']/id", document);',
         '        String user = request.getParameter("user");\n        XPath xpath = XPathFactory.newInstance().newXPath();\n        xpath.setXPathVariableResolver(name -> "user".equals(name.getLocalPart()) ? user : null);\n        return xpath.evaluate("/users/user[@name=$user]/id", document);', 'return xpath.evaluate',
         'Ghép đầu vào vào biểu thức XPath / truyền giá trị bằng biến XPath. Document là đầu vào đã được parse riêng; ví dụ không kiểm tra XXE.'),
        ('HashExample', 'Hàm băm yếu', 'weak-hash', 'CWE-328',
         'import java.security.MessageDigest;',
         '    public byte[] checksum(byte[] content) throws Exception {',
         '        MessageDigest digest = MessageDigest.getInstance("MD5");\n        return digest.digest(content);',
         '        MessageDigest digest = MessageDigest.getInstance("SHA-256");\n        return digest.digest(content);', 'MessageDigest.getInstance',
         'Dùng MD5 cho mục đích bảo mật / SHA-256 cho ví dụ băm nội dung; không phải ví dụ băm mật khẩu hoặc xác thực nguồn gửi.'),
        ('CipherExample', 'Chế độ mã hóa ECB', 'weak-cipher', 'CWE-327',
         'import javax.crypto.*;\nimport javax.crypto.spec.GCMParameterSpec;\nimport java.security.SecureRandom;\nimport java.nio.ByteBuffer;',
         '    public byte[] encrypt(byte[] content, SecretKey key) throws Exception {',
         '        Cipher cipher = Cipher.getInstance("AES/ECB/PKCS5Padding");\n        cipher.init(Cipher.ENCRYPT_MODE, key);\n        return cipher.doFinal(content);',
         '        byte[] nonce = new byte[12];\n        new SecureRandom().nextBytes(nonce);\n        Cipher cipher = Cipher.getInstance("AES/GCM/NoPadding");\n        cipher.init(Cipher.ENCRYPT_MODE, key, new GCMParameterSpec(128, nonce));\n        byte[] ciphertext = cipher.doFinal(content);\n        return ByteBuffer.allocate(nonce.length + ciphertext.length).put(nonce).put(ciphertext).array();', 'Cipher.getInstance',
         'AES-ECB làm lộ mẫu dữ liệu / AES-GCM với nonce mới, kèm nonce trong kết quả. Quản lý khóa và giới hạn số lần dùng nonce vẫn thuộc trách nhiệm ứng dụng.'),
    ]


if __name__ == '__main__':
    if OUT.exists():
        raise SystemExit('DEMO_JAVA already exists; do not overwrite edited demo files.')
    labels = []
    table = []
    for name, title, rule, cwe, imports, signature, unsafe, fixed, anchor, explanation in examples():
        for folder, body, vulnerable in [('01_CO_LO_HONG', unsafe, True), ('02_DA_KHAC_PHUC', fixed, False)]:
            code = imports + '\n\npublic class ' + name + ' {\n' + signature + '\n' + body + '\n    }\n}\n'
            relative = Path(folder) / (name + '.java')
            target = OUT / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(code.encode('utf8'))
            line = next(i for i, text in enumerate(code.splitlines(), 1) if anchor in text) if vulnerable else None
            labels.append(dict(file=relative.as_posix(), example=name, vulnerable_for_target_cwe=vulnerable,
                               cwe=cwe, expected_rule=rule if vulnerable else None, expected_line=line))
            if vulnerable:
                table.append(f'{name}.java | {title} | {cwe} | Dòng {line}\n  {explanation}')
    (OUT / 'NHAN_KY_VONG.json').write_text(json.dumps(labels, ensure_ascii=False, indent=2), encoding='utf8')
    guide = '''BỘ FILE JAVA DEMO — DT074

01_CO_LO_HONG/: 8 ví dụ có vấn đề bảo mật được xây dựng có chủ đích.
02_DA_KHAC_PHUC/: 8 phiên bản đã sửa vấn đề tương ứng; tên file giống nhau để dễ so sánh.

CÁCH DÙNG
1. Từ thư mục ATHTTT_CuoiKi, chạy .\\demo web.
2. Chọn một file trong 01_CO_LO_HONG, bấm Phân tích.
3. Chọn file cùng tên trong 02_DA_KHAC_PHUC để so sánh.
Không chọn thư mục hoặc nhãn để điều khiển kết quả: hệ thống phân tích chính nội dung file.

ĐÂY LÀ DỮ LIỆU DEMO TỰ XÂY DỰNG, KHÔNG PHẢI DATASET TÁC GIẢ CÔNG BỐ HOẶC KIỂM THỬ ĐỘC LẬP.
Không dùng để train/chọn lại ngưỡng mô hình. Mô hình vẫn có thể báo nhầm trên phiên bản đã sửa.
“Đã khắc phục” chỉ nói về vấn đề/CWE của ví dụ, không chứng nhận toàn bộ ứng dụng an toàn.
File là các lớp Java minh họa, không có main hay máy chủ web; không cần thực thi để quét.
Các ví dụ HTTP dùng Jakarta Servlet API 6.0; các API khác thuộc JDK.

DANH MỤC VÀ DÒNG KỲ VỌNG TRONG BẢN CÓ LỖ HỔNG
'''
    (OUT / 'HUONG_DAN.txt').write_text(guide + '\n\n'.join(table) + '\n', encoding='utf8')
    print('Created', len(labels), 'Java files in', OUT)
