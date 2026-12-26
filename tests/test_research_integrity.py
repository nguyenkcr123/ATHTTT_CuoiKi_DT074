import unittest
import numpy as np
from src.preprocessing import normalize,methods,security_features,FEATURE_NAMES
from src.models import select_threshold
from src.models import FeatureViews
from src.evaluation import metrics

class IntegrityTests(unittest.TestCase):
    def test_comments_and_access_markers_do_not_reveal_labels(self):
        a='public void bad() throws Throwable { /* POTENTIAL FLAW */ int x=1; }'
        b='private void goodG2B() throws Throwable { /* FIX */ int x=1; }'
        self.assertEqual(normalize(a),normalize(b))
    def test_strings_with_comment_symbols_survive(self):
        self.assertIn('https',normalize('String x="https://a.test/*path*/"; // discard'))
        self.assertNotIn('discard',normalize('String x="https://a.test/*path*/"; // discard'))
    def test_balanced_methods_ignore_quoted_braces(self):
        found=methods('public void bad() { String x="}"; if(true) { f(); } } private void good() { g(); }')
        self.assertEqual([x[0] for x in found],['bad','good'])
        self.assertIn('f()',found[0][2])
    def test_feature_schema_finite(self):
        x=security_features(['','x=getParameter("x"); execute(x);'])
        self.assertEqual(x.shape,(2,len(FEATURE_NAMES)));self.assertTrue(np.isfinite(x).all())
    def test_metrics_detect_false_negatives(self):
        m=metrics([0,0,1,1],[.1,.9,.8,.2],.5)
        self.assertEqual((m['tp'],m['fp'],m['tn'],m['fn']),(1,1,1,1));self.assertEqual(m['f1'],.5)
    def test_threshold_uses_provided_validation(self):
        t,f=select_threshold([0,0,1,1],np.array([.1,.2,.3,.4]));self.assertEqual(f,1.);self.assertGreater(t,.2);self.assertLessEqual(t,.3)
    def test_validation_does_not_expand_train_vocabulary(self):
        views=FeatureViews(42)
        views.fit_transform(['int a = 1 ;','int b = 2 ;','int c = 3 ;'])
        before=dict(views.word.vocabulary_)
        views.transform(['unique_validation_secret = 999 ;'])
        self.assertEqual(before,views.word.vocabulary_)
        self.assertNotIn('unique_validation_secret',views.word.vocabulary_)

if __name__=='__main__':unittest.main()
