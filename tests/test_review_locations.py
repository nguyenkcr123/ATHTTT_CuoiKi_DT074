import unittest
from review_locations import review


class ReviewLocationTests(unittest.TestCase):
    def test_unicode_and_original_line_numbers(self):
        code = '// Tiếng Việt: vị trí gốc\nclass Demo {\n void doPost(Request request) {\n  String x = request.getParameter("x");\n  stmt.executeQuery("select " + x);\n }\n}'
        result = review(code)
        sql = next(f for f in result['findings'] if f['kind'] == 'tainted_sql')
        self.assertEqual(sql['line'], 5)
        self.assertEqual(sql['column'], 3)
        self.assertEqual(sql['code'], code.splitlines()[4])
        self.assertEqual(sql['cwe'], ['CWE-89'])

    def test_source_alone_is_not_a_finding(self):
        result = review('class D { void doPost(Request r) { String x=r.getParameter("x"); } }')
        self.assertTrue(result['sources'])
        self.assertEqual(result['findings'], [])

    def test_overwrite_has_no_sql_finding(self):
        result = review('class D { void doPost(Request r) { String x=r.getParameter("x"); x="fixed"; stmt.executeQuery(x); } }')
        self.assertFalse(any(f['kind'] == 'tainted_sql' for f in result['findings']))

    def test_method_snippet_keeps_original_columns(self):
        result = review('void run() {\n  MessageDigest.getInstance("MD5");\n}')
        finding = next(f for f in result['findings'] if f['kind'] == 'weak_crypto')
        self.assertEqual((finding['line'], finding['column']), (2, 3))

    def test_invalid_java_is_reported(self):
        self.assertTrue(review('class Broken { void run( {')['parse_has_errors'])


if __name__ == '__main__':
    unittest.main()
