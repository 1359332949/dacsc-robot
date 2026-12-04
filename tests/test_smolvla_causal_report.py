import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from report_smolvla_causal_source import association,interval

class ReportTests(unittest.TestCase):
 def test_identical_and_reversed_order(self):
  x=list(range(64))
  self.assertAlmostEqual(association(x,x)['spearman'],1)
  self.assertEqual(association(x,x)['top8_overlap'],1)
  self.assertAlmostEqual(association(x,x[::-1])['spearman'],-1)
  self.assertEqual(association(x,x[::-1])['top8_overlap'],0)
 def test_constant_is_undefined(self):
  self.assertIsNone(association([1]*64,list(range(64)))['spearman'])
 def test_task_bootstrap_constant(self):
  r=interval([.25]*10)
  self.assertEqual(r['n_tasks'],10);self.assertEqual(r['task_bootstrap95'],[.25,.25])

if __name__=='__main__':unittest.main()
