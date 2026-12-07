import argparse,json,math,time
from fractions import Fraction

def main():
    ap=argparse.ArgumentParser(description='Build and certify an orthogonal-knapsack upper bound.')
    ap.add_argument('input',help='JSON with container, items [[dimensions,profit],...], allow_rotations')
    ap.add_argument('--seconds',type=float,default=5,help='Per LP solve allowance; not an overall process limit')
    args=ap.parse_args()
    if not math.isfinite(args.seconds) or args.seconds<=0:ap.error('--seconds must be positive and finite')
    from . import build,certified_lp
    with open(args.input) as f:x=json.load(f)
    p,A,b,meta=build(x['container'],x['items'],bool(x.get('allow_rotations',False)))
    ub,_,cert=certified_lp(p,A,b,args.seconds)
    previous=meta.get('candidates',{}).get('exact_lp_upper')
    if previous and Fraction(*previous)<ub:
        ub=Fraction(*previous);cert=meta['candidates']['root_lp_certificate']
    out=dict(certified_upper=[ub.numerator,ub.denominator],rows=A.shape[0],columns=A.shape[1],certificate=cert)
    if all(float(v).is_integer() for _,v in x['items']):out['integer_profit_upper']=ub.numerator//ub.denominator
    print(json.dumps(out,indent=2))

if __name__=='__main__':main()
