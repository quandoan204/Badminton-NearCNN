import unittest
from refine import refine

def sample():
    return [dict(segment=1,track_id=1,x_v3=3.,y_v3=11. if 3<=i<9 else 10.,
            left_px=40,top_px=100,right_px=140,bottom_px=300 if 3<=i<9 else 260,
            box_display='detected',method_v3='measured',break_before=int(i in (0,3,9)))
            for i in range(13)]

class V2Tests(unittest.TestCase):
    def test_bridge(self):
        r=sample();refine(r,[],30)
        self.assertEqual(sum(t['foot_fix'] for t in r),6)
        self.assertEqual(r[4]['before_y'],11.)
        self.assertEqual(r[4]['y_v3'],10.)
    def test_cut(self):
        for kind in ['camera','side','id','missing']:
            r=sample()
            if kind=='side':
                for t in r[5:]:t['segment']=2
            if kind=='id':r[6]['track_id']=2
            if kind=='missing':r[5]['box_display']='none'
            refine(r,[6] if kind=='camera' else [],30)
            self.assertFalse(any(t['foot_fix'] for t in r))
    def test_line(self):
        r=sample();r[0]['y_v3']=13.41
        refine(r,[],30)
        self.assertTrue(r[0]['edge_review'])
        self.assertFalse(r[0]['in_heatmap'])
if __name__=='__main__':unittest.main()
