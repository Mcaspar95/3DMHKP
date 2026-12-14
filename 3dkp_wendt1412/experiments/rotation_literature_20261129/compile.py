import csv, hashlib, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
RUN=ROOT/'experiments/minim4_rotations_20_collected_20261129'
rows=json.loads((RUN/'report_rows.json').read_text())
sources=[
 dict(id=1,year=2026,title='A tree search-based heuristic for the three-dimensional single container loading problem',authors='Guesser, Alves De Queiroz and Miyazawa',url='https://doi.org/10.1016/j.ejor.2026.01.039',evidence='Abstract; Section 4; Tables 1 and 4; downloaded publisher PDF from UFG repository',result='95.91% average volume utilization at 30 seconds and 96.36% at 500 seconds over BR1-BR15 (Table 4); full study covers 1600 BR0-BR15 instances',compatible=False,reason='Different instances and volume objective; not weighted EP3 profit maximization.'),
 dict(id=2,year=2025,title='Improved Approximation Algorithms for Three-Dimensional Knapsack',authors='Jansen, Kar, Khan, Sreenivas and Tutas',url='https://doi.org/10.4230/LIPIcs.SoCG.2025.60',evidence='Published abstract',result='(30/7 + epsilon) approximation guarantee for the rotation variant',compatible=False,reason='Worst-case theoretical guarantee, not experimental EP3 per-instance bounds or solutions.'),
 dict(id=3,year=2019,title='Exact methods for three-dimensional cutting and packing: A comparative study concerning single container problems',authors='Silva, Toffolo and Wauters',url='https://doi.org/10.1016/j.cor.2019.04.020',evidence='Publisher abstract and introduction',result='Over 15000 hours comparing exact methods; difficult instances below 20 boxes remain open after 6 hours',compatible=False,reason='Study uses Loh-Nee, Bischoff-Ratcliff and newly generated instances; no compatible EP3 rotation results verified.'),
 dict(id=4,year=2012,title='Recent Advances in Multi-Dimensional Packing Problems',authors='Crainic, Perboli and Tadei',url='https://doi.org/10.5772/33302',evidence='Section 3.2, printed pages 103-105, Table 5; downloaded full chapter',result='GASP best mean gaps to 1D bound: 15.2%, 18.0%, 14.8% for 20, 40, 60 items respectively; 10 seconds, best of 10 runs',compatible=False,reason='Explicit profits equal volume + 200, and only size-group aggregates in Table 5; incompatible with local EP3 profits.'),
 dict(id=5,year=2012,title='The three-dimensional knapsack problem with balancing constraints',authors='Baldi, Perboli and Tadei',url='https://doi.org/10.1016/j.amc.2012.03.052',evidence='Read authors CIRRELT-2011-51 preprint, Section 6.2 and Table 4',preprint_url='https://www.cirrelt.ca/documentstravail/cirrelt-2011-51.pdf',result='Unbalanced heuristic results available per instance on ep3d benchmark',compatible=False,reason='Table 4 uses ep3d/volume-plus-200 benchmark, not the local ep3 files; balanced UBs also cannot bound the unbalanced problem.'),
 dict(id=6,year=None,title='packingsolver3d 0.0.5: Leaderboards and full results',authors='Project documentation, retrieved 29 November 2026',url='https://packingsolver3d.readthedocs.io/en/latest/benchmarks/leaderboards/index.html',evidence='Egeblad-Pisinger twenty-item definition and cases table',result='Published per-instance table, with fixed and rotation-relaxed participants',compatible=False,reason='Different container dimensions and volume-plus-200 profits; fixed-orientation proof bounds cannot certify rotation-relaxed results.'),
 dict(id=7,year=2009,title='Evolving Reusable 3D Packing Heuristics with Genetic Programming',authors='Allen, Burke, Hyde and Kendall',url='https://www.graham-kendall.com/papers/abhk2009.pdf',evidence='Sections 4 and 5.3, PDF pages 5 and 7',result='Six-orientation heuristic comparisons on newly generated volume and volume-plus-200 datasets',compatible=False,reason='Explicitly distinguishes these datasets from the later width-times-height-times-random-integer profit generator.'),
 dict(id=8,year=2021,title='Three-dimensional guillotine cutting problems with constrained patterns: MILP formulations and a bottom-up algorithm',authors='Martin, Oliveira, Silva, Morabito and Munari',url='https://optimization-online.org/wp-content/uploads/2021/01/8214.pdf',evidence='Abstract and Table 7',result='Weighted EP3 results under guillotine cutting restrictions',compatible=False,reason='Restricted cutting patterns; restricted optima/UBs are not bounds on unrestricted six-orientation packing.'),
]
for r in rows:
    r.pop('paper_best');r.pop('paper_upper');r.pop('fixed_optimum');r.pop('gain_over_fixed_percent')
    r['external_rotation_bks']=None
    r['external_rotation_upper_bound']=None
    r['external_bks_status']='Not verified in reviewed sources; not a zero and not a claim of absence'
    r['input_sha256']=hashlib.sha256((RUN/'inputs'/f"{r['name']}.3kp").read_bytes()).hexdigest()
    assert r['lower_bound']<=r['upper_bound']
    assert (r['lower_bound']==r['upper_bound']) == (r['status']=='OPTIMAL')
summary=dict(search_date='2026-11-29',scope='20 local ep3 instances with original profits and all six axis-aligned orientations',
             external_bks_coverage=0,instances=20,optimal=sum(r['status']=='OPTIMAL' for r in rows),
             mean_gap_percent=sum(r['gap_percent'] for r in rows)/20,
             conclusion='No compatible current per-instance published BKS table was verified. This is a literature audit, not a completed SOTA ranking or a claim that none exists.',
             sources=sources,source_files_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (HERE/'sources').glob('*.pdf')})
(HERE/'comparison.json').write_text(json.dumps(rows,indent=2)+'\n')
(HERE/'literature_audit.json').write_text(json.dumps(summary,indent=2)+'\n')
print('Compiled',len(rows),'rows;',len(sources),'source assessments; external BKS coverage',summary['external_bks_coverage'])
