import unittest
from experiments.v3_ast.semflow import features
from experiments.v3_ast.ast_utils import skeleton

def java(body,helpers=''):return 'class Demo { public void doPost(Request request, Response response) { '+body+' } '+helpers+' }'
class FlowTests(unittest.TestCase):
    def test_source_sql(self):self.assertEqual(features(java('String x=request.getParameter("x"); stmt.executeQuery("select "+x);'))['flow:tainted_sql'],1)
    def test_overwrite_removes_taint(self):self.assertEqual(features(java('String x=request.getParameter("x"); x="fixed"; stmt.executeQuery(x);'))['flow:tainted_sql'],0)
    def test_unreachable_branch(self):self.assertEqual(features(java('String x=request.getParameter("x"); if (false) { stmt.executeQuery(x); }'))['flow:tainted_sql'],0)
    def test_constant_folding(self):self.assertEqual(features(java('String x=request.getParameter("x"); if (3*2==6) { x="fixed"; } stmt.executeQuery(x);'))['flow:tainted_sql'],0)
    def test_html_sanitizer_is_context_specific(self):
        d=features(java('String x=request.getParameter("x"); x=ESAPI.encoder().encodeForHTML(x); response.getWriter().println(x); stmt.executeQuery(x);'))
        self.assertEqual(d['flow:tainted_html'],0);self.assertEqual(d['flow:tainted_sql'],1)
    def test_helper_preserves_taint(self):
        d=features(java('String x=helper(request.getParameter("x")); stmt.executeQuery(x);','private String helper(String v) { return v; }'))
        self.assertEqual(d['flow:tainted_sql'],1)
    def test_helper_replaces_taint(self):
        d=features(java('String x=helper(request.getParameter("x")); stmt.executeQuery(x);','private String helper(String v) { v="fixed"; return v; }'))
        self.assertEqual(d['flow:tainted_sql'],0)
    def test_map_overwrite(self):self.assertEqual(features(java('Map m=new Map(); String x=request.getParameter("x"); m.put("k",x); m.put("k","fixed"); stmt.executeQuery(m.get("k"));'))['flow:tainted_sql'],0)
    def test_context_does_not_depend_on_names_or_comments(self):
        a=java('String bad=request.getParameter("x"); /* FLAW */ stmt.executeQuery(bad);')
        b=java('String foo=request.getParameter("x"); /* FIX */ stmt.executeQuery(foo);')
        self.assertEqual(features(a),features(b))
    def test_skeleton_ignores_test_ids_and_literals(self):self.assertEqual(skeleton(java('String abc="MD5";')),skeleton(java('String xyz="SHA256";')))

if __name__=='__main__':unittest.main()
