"""Build the pre-integration coverage ledger and reviewable PDF.

This writes audit artifacts only. No shared bound code or historical run is edited.
"""
import hashlib
import json
from pathlib import Path
from xml.sax.saxutils import escape
import reportlab
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from pypdf import PdfReader

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
probe=json.loads((HERE/'probe_results.json').read_text())
verification=json.loads((HERE/'verification.json').read_text())
assert verification['passed']

sources=[
 ['EP09','Egeblad and Pisinger (2009), Section 6.1 and Table 8',
  'https://doi.org/10.1016/j.cor.2007.12.004','Full local paper; all 60 published 1D values reproduced in the preceding audit.'],
 ['FS04','Fekete and Schepers (2004), A General Framework for Bounds',
  'https://arxiv.org/abs/cs/0402044','Full author PDF; Props. 3-4, Thm. 5, product framework, Thms. 14-15 and Lemma 20 mapped.'],
 ['BKRS13','Belov, Kartak, Rohling and Scheithauer (2013), Conservative scales in packing problems',
  'https://research.monash.edu/en/publications/conservative-scales-in-packing-problems/',
  'Primary author-university abstract plus indexed manuscript equation (24). Full manuscript download remains blocked.'],
 ['BKRS09','Belov, Kartak, Rohling and Scheithauer (2009), One-dimensional relaxations and LP bounds',
  'https://research.monash.edu/en/publications/one-dimensional-relaxations-and-lp-bounds-for-orthogonal-packing/',
  'Primary abstract; bar/slice/scheduling relaxations and probing. Model details cross-checked in M13.'],
 ['BR13','Belov and Rohling (2013), LP Bounds in an Interval-Graph Algorithm',
  'https://doi.org/10.1287/opre.1120.1150','Publisher/author abstract and indexed manuscript; conditional LP bounds.'],
 ['M13','Mesyagutov (2013), Exact Approaches for Higher-Dimensional Orthogonal Packing and Related Problems',
  'https://tud.qucosa.de/api/qucosa%3A27750/attachment/ATT-0/',
  'Full 159-page author dissertation retrieved. Relevant sections 3.1.2 and 4.5 inspected, not a claim to have reviewed every chapter.'],
 ['DFF16','Alves, Clautiaux, Valerio de Carvalho and Rietz (2016), Dual-Feasible Functions',
  'https://link.springer.com/book/10.1007/978-3-319-27604-5',
  'Publisher overview/contents only; full rotation chapter not obtained. Remains an explicit source-access limitation.'],
 ['KCT10','Khanafer, Clautiaux and Talbi (2010), New lower bounds for bin packing problems with conflicts',
  'https://doi.org/10.1016/j.ejor.2010.01.037','Primary abstract and author-PDF indexed text; conflict-aware data-dependent functions.'],
 ['S19','Silva, Toffolo and Wauters (2019), Exact methods for three-dimensional cutting and packing',
  'https://doi.org/10.1016/j.cor.2019.04.020','Publisher abstract/introduction; formulations screened, full text not retrieved.'],
 ['B12','Baldi, Perboli and Tadei (2012), Three-dimensional knapsack with balancing constraints',
  'https://www.cirrelt.ca/documentstravail/cirrelt-2011-51.pdf','Full author preprint reviewed in prior audit; restricted-model UBs not transferable.'],
 ['G21','Martin et al. (2021 preprint), three-dimensional knapsack with guillotine cutting',
  'https://optimization-online.org/wp-content/uploads/2021/01/8214.pdf','Prior audit: guillotine restriction prevents transferring its UBs to unrestricted EP3.'],
 ['J25','Jansen et al. (2025), Improved Approximation Algorithms for Three-Dimensional Knapsack',
  'https://doi.org/10.4230/LIPIcs.SoCG.2025.60','Primary abstract/reference list; approximation guarantees, not a matching EP3 UB table.'],
 ['G26','Guesser, Alves de Queiroz and Miyazawa (2026), tree-search heuristic',
  'https://doi.org/10.1016/j.ejor.2026.01.039','Full paper screened in preceding audit; BR volume-objective data, no compatible EP3 UB table.'],
]

coverage=[
 ['Volume: fractional and exact 0-1','Present, different paths','Both','Keep exact 0-1 baseline as a first-class reusable cap; current geometric initialization is fractional.','EP09'],
 ['Threshold U(epsilon), FS04 Prop. 4','Present','Both','Retain; source-to-code mapping, not a new missing family.','FS04'],
 ['Floor and strengthened rounding maps','Present','Both','Retain mixed products and domain tightening. Not all literature DFFs.','FS04'],
 ['FS04 u(k), Prop. 3','Prototype only','Both','Add to shared candidate inventory. k=0..20 is a finite choice, not exhaustive coverage.','FS04'],
 ['FS04 phi(epsilon), Thm. 5','Partly covered','Both','Integer physical thresholds are dominated by existing rounding. General thresholds need redundancy screening.','FS04'],
 ['Other/composed DFF families','Not systematically covered','Both','Declare finite scope; test candidates for added full-model strength before adding more rows.','FS04; DFF16'],
 ['Finite-item capacity + group lifting','Prototype only','Both','Use each physical item at most once; lift old-map seeds as well as four FS seeds.','BKRS13'],
 ['Cross-products of old and new maps','Missing from prototype union','Both','Include or separate across the combined axis-map pool. A small diagnostic proves added strength.','FS04'],
 ['Lifted covers as conservative scales','Absent as explicit family','Both*','Priority pilot before long rerun. Group/orientation adaptation and validity proof required.','BKRS13'],
 ['Sequential LP optimized scales','Absent','Both*','Priority pilot before long rerun; a stationary heuristic, not guaranteed best possible scales.','BKRS13'],
 ['Bar/slice pattern LP relaxations','Absent','Both*','Record as a separate formulation effort; column generation and safe pricing required.','BKRS09; M13'],
 ['Cumulative/energetic propagation','No explicit implementation in inspected integrated model','Both*','Pilot optional intervals and cross-section demands; complements geometric disjunctions.','M13'],
 ['Cube dissection/projection rows','Present, selected rows','Both','Retain; do not imply all published fragmentation bounds are implemented.','Local code'],
 ['Pair conflicts and item cliques','Present, partial clique search','Both','Greedy item cliques only; stronger orientation cliques/covers are candidates, not assumed covered.','Local code'],
 ['Graph-conditional scale/LP bounds','Partial native path only','Conditional','Native shallow lifting exists; graph LP/probing is absent and not wired into integrated CP-SAT.','FS04; BR13'],
 ['Geometric infeasibility/core cuts','Decomposed path only','Both','Available in Benders/oracle path; integrated solver has geometry but no equivalent explicit core-cut phase.','Local code'],
]

findings=[
 'Do not launch the full long-run suite yet. The two proposed additions are not a complete coverage plan.',
 'There is a concrete additional omission: cross-family products strengthen the rotation LP beyond merely appending the old and new families.',
 'Lifted-cover scales, SLP-optimized scales, and bar/slice LP relaxations are established literature families not implemented in the shared stack.',
 'Native shallow lifting is conditional feasibility pruning and does not reach the current integrated Mac mini runner.',
 'The prior 28/60 improvement count is against EP09, not against the existing full stack. It is not an incremental stack ablation.',
 'A finite, versioned inclusion/exclusion ledger and acceptance gates are required; the label full must not imply all published bounds.',
]
gates=[
 ['1. Freeze the baseline','Record input/profit/orientation hashes, source hashes, allowed poses, solver versions and the exact row-family manifest. Use one shared generator for GUI, package and both integrated runners; keep historical snapshots immutable.'],
 ['2. Complete the small candidate screen','Old stack -> +FS -> +finite-item lifting -> +cross-family products. Also pilot lifted covers and SLP, and screen phi/compositions for full-model redundancy. Compare both orientation modes; include cubes as an invariance control. Record a reason for every deferred family.'],
 ['3. Prove and test validity','Exact axis-pattern tests; one group per physical item; shared orientation assignment across all rows; no 2D projection non-overlap imposed on arbitrary 3D boxes. Test empty, excluded, repeated-shape, half-capacity and boundary cases. Keep old rows and validate known packings against every new row.'],
 ['4. Certify reported bounds','Use rationally checked LP multipliers and exact integer row arithmetic. Check before multiplication/conversion for overflow and representability; CP-SAT row-activity limits too. On timeout use a valid global bound, never a relaxation incumbent; UNKNOWN is not a proof. Keep the best prior valid UB.'],
 ['5. Standardize budgets and starts','One solver worker per instance, seed 0, identical validated start per paired comparison, and one common end-to-end deadline. Record setup, root LP, solve time and deterministic time separately. No asymmetric historical warm starts. Enforce thread limits for LP/MIP backends too.'],
 ['6. Pilot the actual integrated solver','Small stratified pilot across 20/40/60 boxes and both modes. Measure root bound, UB/LB trajectories, final gap, time-to-proof, row count, build cost and memory. Stronger LPs alone do not establish faster CP-SAT. Choose and freeze settings after this pilot.'],
 ['7. Launch a single versioned batch','Only after the preceding checks pass and omissions are explicitly documented. Report published bounds, newly computed relaxation bounds and geometric-search bounds separately. Reuse certified results where the audited target is already proved optimal, unless runtime benchmarking requires a fresh run.'],
]
codepaths=[
 'packing_bounds.py','packing_bound_stack.py','native_packing_class.cpp',
 'experiments/minim4_rotations_20_collected_20261129/src/packing_bounds/models.py',
 'experiments/minim4_rotations_20_collected_20261129/src/packing_bounds/scales.py',
 'experiments/minim4_rotations_20_collected_20261129/src/packing_bounds/solvers.py',
 'experiments/minim4_rotations_20_collected_20261129/src/packing_bounds/exact.py',
 'experiments/minim4_rotations_20_collected_20261129/rotating.py',
 'experiments/cpsat_workers_40_ur90_3600s_20261128/integrated.py',
 'experiments/rotation_bound_audit_20261129/bounds.py',
 'experiments/bound_coverage_audit_20261129/probe.py',
 'experiments/bound_coverage_audit_20261129/verify_probe.py',
]
ledger=dict(date='2026-11-29',scope='Original weighted EP3, fixed orientation and all six axis-aligned orientations; pre-integration audit',
 decision='HOLD full rerun; complete integration gates first',findings=findings,
 coverage=[dict(family=a,status=b,modes=c,action=d,sources=e) for a,b,c,d,e in coverage],
 sources=[dict(id=a,title=b,url=c,access=d) for a,b,c,d in sources],gates=[dict(name=a,requirement=b) for a,b in gates],
 hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in codepaths},
 limitations=['No proof that every published method has been found.',
              'BKRS13 full manuscript, DFF16 full rotation chapter and S19 full text were not retrieved.',
              'Only two instances in two modes received cumulative LP diagnostics; no geometric or runtime benchmark.',
              'Remote Mac mini filesystem/jobs were not contacted or changed by this audit.',
              'Existing tests passing does not prove the full implementation correct for all inputs.'])
(HERE/'coverage.json').write_text(json.dumps(ledger,indent=2)+'\n')

fontdir=Path(reportlab.__file__).parent/'fonts'
pdfmetrics.registerFont(TTFont('Audit',str(fontdir/'Vera.ttf')))
pdfmetrics.registerFont(TTFont('AuditBold',str(fontdir/'VeraBd.ttf')))
pdfmetrics.registerFontFamily('Audit',normal='Audit',bold='AuditBold',italic='Audit',boldItalic='AuditBold')
styles={
 'title':ParagraphStyle('title',fontName='AuditBold',fontSize=19,leading=23,textColor=colors.HexColor('#163e59'),spaceAfter=13),
 'heading':ParagraphStyle('heading',fontName='AuditBold',fontSize=11,leading=15,spaceBefore=11,spaceAfter=5,textColor=colors.HexColor('#163e59')),
 'body':ParagraphStyle('body',fontName='Audit',fontSize=9,leading=12.5,spaceAfter=7),
 'small':ParagraphStyle('small',fontName='Audit',fontSize=8,leading=10.5,spaceAfter=5),
 'cell':ParagraphStyle('cell',fontName='Audit',fontSize=7.6,leading=10),
 'headcell':ParagraphStyle('headcell',fontName='AuditBold',fontSize=7.7,leading=10,textColor=colors.white),
}
story=[]
def p(s,kind='body'):story.append(Paragraph(s,styles[kind]))
def page(title):
    if story:story.append(PageBreak())
    p(title,'title')
def table(data,widths):
    cells=[[Paragraph(escape(str(c)).replace('\n','<br/>'),styles['headcell' if i==0 else 'cell']) for c in row] for i,row in enumerate(data)]
    t=Table(cells,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#163e59')),('VALIGN',(0,0),(-1,-1),'TOP'),
                          ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#eef3f5'),colors.white]),
                          ('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),
                          ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
    story.extend([t,Spacer(1,8)])

page('Bound-stack audit before integration')
p('29 November 2026 | Original weighted EP3 | Fixed orientations and six axis-aligned orientations','small')
p('<b>Recommendation: hold the full rerun.</b> The audit found additional coverage and integration gaps. The proposed FS04 and finite-item lifting additions are useful, but appending those two experiment models is not a complete implementation plan.')
p('The clearest new finding is empirical: mixing old and new axis maps gives a tighter rotation bound than adding their separate product rows. This can be checked cheaply before spending another hour per instance.')
p('Small cumulative LP diagnostic','heading')
data=[['Instance / mode','Existing\nstack','+ FS04','+ lifting','+ mixed\nproducts']]
for r in probe['lp_screen']:
    data.append([r['name'].removeprefix('ep3-')+' / '+('six poses' if r['rotations'] else 'fixed'),
                 *[f"{s['certified_lp_integer_upper']:,}" for s in r['stages']]])
table(data,[167,85,85,85,85])
p('Smaller is better. Each entry is a rationally certified LP upper bound rounded down for integer profits and capped by the exact volume-knapsack UB. The models retain preceding rows. One LP worker; no geometric search or one-hour experiments. These four cases are a diagnostic, not a representative speed benchmark.','small')
p('What this establishes','heading')
p('<b>20-F-C-50, rotations:</b> the mixed bound is 113,879, compared with 114,718 for the existing stack and 114,073 in the preceding standalone-method audit. The existing feasible profit remains 104,724; the gap becomes 8.74% using (UB-LB)/LB. This does not prove the packing optimum.')
p('<b>Fixed orientations benefit too:</b> lifting improves both fixed cases in this screen. Conversely, rotating 40-U-R-90 does not improve here. We must measure marginal benefit against the existing stack, not infer it from performance against volume alone.')
p('<b>The earlier 28/60 count remains a comparison with the published EP09 baseline.</b> It is not evidence of 28 improvements over our existing full stack, nor of faster integrated CP-SAT search.')
p('Audit deliverables','heading')
p('coverage.json records 16 method families, status, sources, next action and source-code hashes. probe.py and verify_probe.py reproduce the small diagnostic and its certificate checks. Existing bound tests: 19 passed. No shared solver code or historical result file was changed; this audit did not contact or restart Mac mini jobs.')

page('Coverage matrix')
p('Present means implemented in the inspected shared code. Prototype means confined to the recent experiment. Both* means the fixed-orientation literature supplies a starting point; a six-pose implementation needs its own grouped formulation and proof.','small')
table([['Family','Current coverage / modes','Required decision']]+[
    [a,b+'; '+c,d+' ['+e+']'] for a,b,c,d,e in coverage],[151,133,223])

page('What was missing, and what was not')
p('The Fekete-Schepers audit','heading')
p('<b>Already present:</b> threshold maps correspond to Proposition 4. Products, floor maps and strengthened rounding are implemented. Cube dissection and selected projection inequalities are also present. The native solver already has a limited form of Lemma 20 lifting. Calling all Fekete-Schepers ideas absent would be wrong.')
p('<b>Incomplete:</b> Proposition 3 u(k) is only in the new prototype. That prototype takes k=0,...,20 and four lifting seeds with two profit orders. It neither exhausts the family nor implements the complete Belov et al. procedure. Applying lifting only to those FS seeds misses potential strengthening of existing maps.')
p('<b>Do not double-count Theorem 5:</b> at physical threshold t=k, K=floor(C/k), the existing rounding map equals the phi map above C/2, is at least 1/K for k&lt;=s&lt;C/2, and is 1/2 at s=C/2. It therefore dominates phi for these thresholds. The diagnostic checks 90 such cases and validates 1,235 rational-threshold maps by exact axis-pattern DP. Some rational maps are not dominated by one existing map; this does not prove they strengthen the whole LP.','body')
p('<b>Assembly matters:</b> the recent prototype combines its FS and lifted maps internally; the old stack combines its own maps internally. Merely joining their final rows omits products such as an old map on x with a new map on y. The mixed stage above explicitly combines the pools and demonstrates extra strength. Same-axis function composition is a separate, still-unscreened extension.')
p('Additional established families','heading')
p('<b>Lifted covers and SLP:</b> BKRS13 describes cover-derived scales and iterative LP optimization of scales, beyond greedy coefficient lifting. Neither is explicitly implemented in the shared stack. They are priority pilot candidates, not established EP3 speed improvements. Rotation groups and selection variables must be respected; SLP is not a guarantee of globally best scales.')
p('<b>Bar/slice LPs and scheduling relaxations:</b> BKRS09, BR13 and M13 supply different relaxations and branch-dependent strengthening. These are more than additional scalar volume formulas. They need pattern generation/pricing or scheduling constraints. A selected set failing a valid feasibility relaxation yields a cut; an arbitrary bin-count lower bound is not directly a profit upper bound.')
p('<b>Priority recommendation:</b> screen lifted covers, SLP and cross-family products before freezing the next stack. Record full bar/slice column generation, graph-conditioned LPs and large exact formulations as explicit deferred projects unless a short prototype justifies their cost. Pilot basic cumulative constraints separately; the integrated code currently uses pairwise geometric disjunctions.')
p('Evidence limits','heading')
p('Some sources are accessible only in abstract/indexed form (listed on page 5). These are known unresolved coverage questions, not evidence of absence. The audit supports a finite, documented implementation scope; it cannot establish that no other published strengthening exists.')

page('Acceptance gates before the next batch')
for title,body in gates:
    p(title,'heading');p(body)
p('Concrete implementation discrepancies to resolve','heading')
p('<b>Budgets:</b> the inspected 40-U-R-90 fixed runner computes remaining time but gives CP-SAT the full time_limit; the rotation runner gives it remaining time. Standardize this before comparing end-to-end speed. Within a same-runner experiment, retain its documented timing convention when interpreting historical results.','small')
p('<b>Certificates and paths:</b> the GUI/package LP bound uses floating multipliers plus an outward nextafter, not the exact rational certificate now used by the audit. No incorrect EP3 bound was found, but the certification levels differ. Native graph lifting is shallow (depth &lt;=5), capacity-limited, and disabled while rotation domains are unresolved. It is not automatically available to either integrated runner.','small')
p(f'<b>Checks completed here:</b> {verification["exact_lp_certificates"]} LP certificates independently recomputed after rebuilding rows; {verification["packing_stage_checks"]} known-packing/stage checks; {verification["rows_checked_including_repeated_stages"]:,} row checks including repeated cumulative stages. All checked coefficients/RHS are below 2^53 and row activities below 2^60. This range check covers only the four diagnostic case/mode pairs.','small')

page('Sources, exclusions and audit limits')
for key,title,url,access in sources:
    p(f'<b>[{key}]</b> <link href="{escape(url)}" color="#245c88">{escape(title)}</link>. {escape(access)}','small')
p('Bounds that must not be transferred','heading')
p('Keep problem identity explicit: original profits and finite item multiplicities, same container, same permitted orientations, unrestricted orthogonal non-overlap. Guillotine, balancing, stability and unlimited-copy models can have different optima. Unconditional 2D non-overlap of projections would also cut off valid 3D packings. Fixed-orientation UBs generally do not bind the rotation model.','small')
p('EP09 Table 8 1D is an exact 0-1 volume-knapsack UB, stronger than the fractional liquid bound and valid in both modes. Its fixed-orientation Bound column also applies to the 12 cube-only instances; retain min(1D, Bound). For 60-C-C-50 this is 363,614, not 373,341. No newer compatible per-instance UB table was verified in the reviewed material.','small')
p('Search scope: foundational conservative scales; their finite-item, cover, LP and conflict extensions; 1D/2D relaxations and CP/graph integration; later exact-method and approximation work through the audit date. Source access limitations remain visible. Further method discoveries should update this ledger and receive a marginal-benefit screen, not trigger an automatic full rerun.','small')

out=ROOT/'output/pdf/ep3_bound_stack_preintegration_audit.pdf'
def footer(c,doc):
    c.setFont('Audit',7);c.setFillColor(colors.HexColor('#62717e'))
    c.drawString(44,22,'EP3 pre-integration audit | 29 November 2026 | No full rerun launched')
    c.drawRightString(A4[0]-44,22,str(doc.page))
SimpleDocTemplate(str(out),pagesize=A4,leftMargin=44,rightMargin=44,topMargin=35,bottomMargin=36,
                  title='EP3 bound-stack pre-integration audit').build(story,onFirstPage=footer,onLaterPages=footer)
r=PdfReader(out)
assert len(r.pages)==5,len(r.pages)
for s in ['113,879','114,718','396,805']:
    assert s in r.pages[0].extract_text()
print(out)
print('Pages:',len(r.pages))
