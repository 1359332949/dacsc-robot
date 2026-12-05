import unittest
import torch
from dacsc.route1_priors import fit_source,loto_priors,scores


class Route1PriorTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31);torch.set_num_threads(2)
        self.m=torch.randn(120,2,960);self.s=torch.rand(120,2,960)+.5
        self.energy=torch.rand_like(self.m)*18;self.count=torch.full((120,2),18.)
        self.jac=torch.rand_like(self.m)*.01;self.tasks=torch.arange(10).repeat_interleave(12)
    def test_loto_excludes_held_task_in_reference_fit(self):
        mask=self.tasks!=3
        a,_=fit_source(self.m[mask],self.s[mask],self.energy[mask],self.count[mask],self.jac[mask])
        changed=self.m.clone();changed[~mask]+=1000
        b,_=fit_source(changed[mask],self.s[mask],self.energy[mask],self.count[mask],self.jac[mask])
        self.assertTrue(all(torch.equal(a[k],b[k]) for k in a))
        _,audit=loto_priors(self.tasks,self.m,self.s,self.energy,self.count,self.jac)
        for fold in audit['folds']:
            self.assertNotIn(fold['held_task'],fold['fit_tasks']);self.assertEqual(fold['fit_frames'],108)
    def test_priors_and_linear_threshold_are_finite(self):
        p,a=loto_priors(self.tasks,self.m,self.s,self.energy,self.count,self.jac)
        self.assertTrue(all(torch.isfinite(v).all() for v in p.values()))
        self.assertTrue(((p['pi_prior']>0)&(p['pi_prior']<1)).all())
        torch.testing.assert_close(p['u_prob'].sum(-1),torch.ones(2))
        torch.testing.assert_close(p['tau_src'],torch.quantile(a['oof_clean_scores'],.99,dim=0,interpolation='linear'))
    def test_visible_pair_counts_not_equal_frame_average(self):
        energy=self.energy.clone();count=self.count.clone();energy[0]=0;count[0]=0
        p,a=fit_source(self.m,self.s,energy,count,self.jac)
        expected=energy.double().sum(0)/count.double().sum(0)[:,None]/(self.s.double().mean(0).square()+1e-6)
        torch.testing.assert_close(a['u'],expected)
        count[:,1]=0
        with self.assertRaises(ValueError):fit_source(self.m,self.s,energy,count,self.jac)

if __name__=='__main__':unittest.main()
