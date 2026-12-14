import unittest
from spring_3dkp_long import plateau

class PlateauTests(unittest.TestCase):
    def test_requires_minimum_and_full_window(self):
        h=[{'seconds':0,'best_revenues':[1000,1000]},{'seconds':600,'best_revenues':[1000,1000]}]
        self.assertFalse(plateau(h,600,600,.001,900)[0])
        self.assertFalse(plateau(h,100,600,.001,0)[0])

    def test_rolling_mean_and_threshold(self):
        h=[{'seconds':0,'best_revenues':[1000,1000]},{'seconds':300,'best_revenues':[1100,1100]},
           {'seconds':900,'best_revenues':[1101,1100]}]
        self.assertEqual(plateau(h,900,600,.001,900),(True,.5))
        h[-1]['best_revenues']=[1110,1100]
        self.assertEqual(plateau(h,900,600,.001,900),(False,5.))

if __name__=='__main__':unittest.main()
