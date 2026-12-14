"""Screening, integration and pilot report; run only after all verification."""
import json
from collections import defaultdict
from fractions import Fraction
from pathlib import Path
from xml.sax.saxutils import escape
import reportlab
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak
from pypdf import PdfReader

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
screen=json.loads((HERE/'screen/results.json').read_text())
checked=json.loads((HERE/'screen_verification.json').read_text())
profiles=json.loads((HERE/'profile_checks.json').read_text())
pilot=json.loads((HERE/'pilot/results.json').read_text())
pv=json.loads((HERE/'pilot_verification.json').read_text())
protocol=json.loads((HERE/'pilot/protocol.json').read_text())
assert checked['passed'] and pv['passed']
selected={(r['name'],r['rotations']):r for r in profiles if r['profile']=='selected'}
cases=defaultdict(dict)
for r in pilot:cases[(r['name'],r['rotations'])][r['variant']]=r
improved={mode:sum(selected[(r['name'],mode)]['upper']<min(r['volume_ub'],int(Fraction(*r['metadata']['baseline']['exact_lp_upper'])))
                   for r in screen if r['rotations']==mode) for mode in (False,True)}
comparisons={}
for variant in ('enhanced','enhanced_cumulative'):
    rows=[(rs['v1'],rs[variant]) for key,rs in cases.items() if '-C-C-' not in key[0]]
    comparisons[variant]=dict(cases=len(rows),smaller_gap=sum(b['gap']<a['gap']-1e-10 for a,b in rows),
        equal_gap=sum(abs(b['gap']-a['gap'])<=1e-10 for a,b in rows),larger_gap=sum(b['gap']>a['gap']+1e-10 for a,b in rows),
        improved_ub=sum(b['upper_bound']<a['upper_bound'] for a,b in rows),improved_lb=sum(b['lower_bound']>a['lower_bound'] for a,b in rows),
        optimal=sum(b['status']=='OPTIMAL' for a,b in rows))
ab=defaultdict(lambda:dict(better=0,tied=0,worse=0))
for r in profiles:
    if r['profile']=='selected':continue
    base=selected[(r['name'],r['rotations'])]['upper'];d=r['upper']-base
    ab[r['profile']]['better' if d>0 else 'worse' if d<0 else 'tied']+=1
summary=dict(screen_cases=len(screen),screen_improved_fixed=improved[False],screen_improved_rotations=improved[True],
             pilot_comparisons=comparisons,ablation=dict(ab),full_batch_started=False,
             host=protocol['host'],notes=['Finite stratified screen, not exhaustive literature or all EP3 instances.',
              'Ablations are targeted to families with an apparent stage improvement; counts are not full-panel frequencies.',
              'Pilot has one seed and one repeat; timeout gaps are not speedups.',
              'MacMiniM4 was not reachable via its saved hostname. Pilot ran on the recorded local host.'])
(HERE/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')

fonts=Path(reportlab.__file__).parent/'fonts'
for name,file in [('R','Vera.ttf'),('B','VeraBd.ttf')]:pdfmetrics.registerFont(TTFont(name,str(fonts/file)))
pdfmetrics.registerFontFamily('R',normal='R',bold='B',italic='R',boldItalic='B')
styles={k:ParagraphStyle(k,fontName='B' if k in ('title','h') else 'R',fontSize=s,leading=l,spaceAfter=gap,
                         textColor=colors.HexColor('#163e59') if k in ('title','h') else colors.black)
        for k,s,l,gap in [('title',18,22,12),('h',11,15,6),('p',9,12.5,8),('small',8,10.5,6),('cell',7.5,10,0)]}
story=[]
def p(text,style='p'):story.append(Paragraph(text,styles[style]))
def page(title):
    if story:story.append(PageBreak())
    p(title,'title')
def table(rows,widths):
    values=[[Paragraph(escape(str(c)).replace('\n','<br/>'),styles['cell']) for c in row] for row in rows]
    t=Table(values,colWidths=widths,repeatRows=1,hAlign='LEFT')
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#cbdce5')),('VALIGN',(0,0),(-1,-1),'TOP'),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#eef3f5'),colors.white]),
        ('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),
        ('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
    story.extend([t,Spacer(1,8)])

page('EP3 candidate screening and pilot')
p('29 November 2026 | Fixed orientations and six axis-aligned orientations | One worker per instance','small')
p(f'<b>Screening and integration completed; full batch not started.</b> The selected profile tightened the certified LP/integer-profit cap in <b>{improved[False]}/18 fixed</b> and <b>{improved[True]}/18 rotation</b> cases. It is exposed as Enhanced bound stack (v2) and used by the shared integrated runner.')
p('Candidate decisions','h')
data=[['Candidate','Fixed / rotation stage gains','Default decision']]
descriptions={'fs20':'FS04 k up to 20 + mixed products','fs40':'Extend FS04 to k=40','lifting':'Finite-item group lifting','covers':'Lifted literal covers','slp':'SLP axis optimization','phi_composed':'Sampled phi / compositions'}
for family in ('fs20','fs40','lifting','covers','slp','phi_composed'):
    f=checked['family_summary']['false'][family];r=checked['family_summary']['true'][family]
    data.append([descriptions[family],f"{f['improved_cases']} / {r['improved_cases']}", 'Research option; not default' if family=='slp' else 'Included'])
table(data,[210,130,167])
p('Stage gains come from the cumulative screen and include continued row separation. They do not isolate a family by themselves. The follow-up equal-round controls replace an omitted family with two ordinary separation rounds. Every included addition beyond FS20 has at least one positive targeted control; SLP had no integer-bound gain.','small')
p('What the controls also revealed','h')
p('Finite row selection is path-dependent. On rotating 20-U-C-90, omitting lifting improved the final root cap from 161,783 to 160,993, although lifting helped other cases. The larger theoretical family is not a guarantee of a better result under the same finite cut budget. This exception is retained in the results, not hidden by reporting only wins.')
p('Pilot outcome','h')
for variant,title in [('enhanced','Enhanced rows'),('enhanced_cumulative','Enhanced rows + cumulative constraints')]:
    c=comparisons[variant]
    p(f'<b>{title}:</b> smaller final gap in {c["smaller_gap"]}/{c["cases"]} non-cube case/mode pairs, equal in {c["equal_gap"]}, larger in {c["larger_gap"]}; {c["optimal"]} proved optimal. Details are on page 3.')
p(f'Pilot host: <b>{escape(protocol["host"])}</b>, {protocol["machine"]}. The saved MacMiniM4 hostname did not resolve. These are local results, not Mac mini timings. Each search received a {protocol["seconds_per_run"]:g}-second total budget with one worker and seed 0.','small')

page('Stratified screen: both orientation modes')
p('18 original weighted EP3 instances: six selections at each size (20/40/60), covering all five shape families and cube controls. Smaller UBs are better. Existing = legacy v1 rows; Selected = the deployed five-stage profile, with SLP disabled.','small')
data=[['Instance','Existing\nfixed UB','Selected\nfixed UB','Existing\nrotation UB','Selected\nrotation UB']]
for name in sorted({r['name'] for r in screen},key=lambda n:(int(n.split('-')[1]),n)):
    by={r['rotations']:r for r in screen if r['name']==name}
    data.append([name.removeprefix('ep3-'),*[f'{v:,}' for mode in (False,True) for v in
        [min(by[mode]['volume_ub'],int(Fraction(*by[mode]['metadata']['baseline']['exact_lp_upper']))),selected[(name,mode)]['upper']]]])
table(data,[135,93,93,93,93])
p('<b>Validity:</b> exact 0-1 volume caps retained; shared orientation choices; all old rows retained; exact multiple-choice DP checks for lifted and optimized scales. Rational multiplier certificates yield safe LP upper bounds even if the numerical LP terminates early.','small')
p(f'<b>Independent verification:</b> {checked["exact_certificates"]} saved screen LP certificates recomputed from exported matrices; {checked["known_packing_checks"]} previous initial/final packing checks; {checked["cube_controls"]} cube controls agree across modes. The selected-profile check was rerun without SLP.','small')
p('<b>Finite scope:</b> FS k&lt;=40; four FS and two old-map lifting seeds, two orders; four cover-generation recipes before duplicate removal; two SLP cycles / 16 pattern rounds; sampled phi denominators 2,3,4 and selected compositions. Each family gets two product-separation rounds, at most 256 new rows per round. These settings are documented implementation choices, not completeness claims.','small')

page('Paired one-worker geometric pilot')
p(f'Budget: {protocol["seconds_per_run"]:g} seconds including setup, root LP work and search. Fresh process per run; sequential instances; same fresh greedy packing and exact volume cap for each paired case/mode. Variant order rotates across cases. No historical solution or search UB is imported.','small')
data=[['Instance / mode','Variant','LB','UB','Gap %','Setup s','Total s']]
for (name,mode),rs in sorted(cases.items()):
    if '-C-C-' in name:continue
    for variant,short in [('v1','v1'),('enhanced','v2'),('enhanced_cumulative','v2 + cum.')]:
        r=rs[variant];setup=r['stats'].get('setup_seconds',r['stats'].get('bound_build_seconds',0))
        data.append([name.removeprefix('ep3-')+' / '+('rot' if mode else 'fixed'),short,f'{r["lower_bound"]:,}',
                     f'{r["upper_bound"]:,}',f'{100*r["gap"]:.2f}',f'{setup:.2f}',f'{r["seconds"]:.2f}'])
table(data,[127,63,72,72,58,57,58])
controls=[r for r in pilot if '-C-C-' in r['name']]
p(f'<b>Cube controls:</b> {sum(r["status"]=="OPTIMAL" for r in controls)}/{len(controls)} runs proved optimal. All {pv["validated_packings"]} final packings were independently checked, all {pv["paired_case_modes"]} pairs share their initialization hash, and every run used one worker.','small')
p('<b>Interpretation:</b> gap = (UB-LB)/max(1,LB). A smaller root UB may still lead to a worse final gap if construction costs time or search finds a weaker packing. Timeouts do not provide a time-to-optimality speedup ratio. One seed/repeat is a pilot, not a statistical performance ranking.','small')
p('Cumulative constraints use optional orientation intervals with cross-sectional area demand on each axis. They preserve arbitrary axis-aligned placements; no guillotine, balancing, layering or projection non-overlap restriction is introduced.','small')

page('Integration, limits and next-batch decision')
p('Integrated code','h')
p('<b>packing_bound_candidates.py</b> contains finite candidate generation, exact DP checks, mixed-product separation and rational LP certificates. <b>packing_bound_stack.py</b> exposes the enhanced stage. The bounds panel defaults to Enhanced bound stack (v2), while the old Full bound stack entry remains labelled legacy v1.')
p('<b>packing_integrated.py</b> uses that same generator for fixed and rotating cases, one CP-SAT worker and a common end-to-end deadline. <b>packing_geometry.py</b> supplies common initialization and integer validation. Both runners retain the strongest valid known UB on timeout. Historical snapshots and remote jobs were not edited.')
p('Tests and reproducibility','h')
p('27 test methods pass, including exhaustive grouped axis patterns, quantized SLP repair even after one iteration, large intermediate integer arithmetic, exact certificate reconstruction, and 48 independent grid-enumeration comparisons across modes/variants. Invalid starts and tiny-budget fallbacks are tested. Pilot source snapshots and hashes identify precisely what ran.')
p('The experiment directory contains screen.py, verify_screen.py, ablation.py, pilot.py and verify_pilot.py; screen matrices and certificates; selected-profile controls; shared starts; per-run trajectories, setup/search timings and peak process RSS; protocols and source snapshots. RAM and runtimes refer to the recorded host and software versions.','small')
p('Explicitly deferred','h')
p('SLP remains a research option after no extra integer-bound gains in this finite screen. Full bar/slice column generation, graph-conditioned LP/probing, exhaustive cover/clique separation, and unbounded DFF/composition enumeration remain outside v2. The native graph solver keeps its existing conditional lifting; it is not silently treated as part of the integrated CP-SAT model.')
p('Full-batch decision','h')
p('No full batch was launched. Enhanced rows helped the tested fixed cases and rotating 20-F-C-50, but both enhanced variants worsened final gaps on rotating 40-U-R-90 and 60-F-C-50. Keep v1 available for those cases and cumulative constraints opt-in; this single-seed pilot does not justify a blanket switch. A MacMiniM4 deployment still needs a reachable address and a host-specific smoke check. Record the selected profile per instance before the next batch.')
p('Method provenance','h')
p('<link href="https://arxiv.org/abs/cs/0402044" color="#245c88">Fekete and Schepers (2004)</link>: conservative-scale framework and u(k). '
  '<link href="https://doi.org/10.1007/s00291-011-0277-9" color="#245c88">Belov et al. (2013)</link>: finite-item lifting, cover scales and SLP. '
  'The grouped orientation adaptations and finite screening policy are our implementations. The preceding audit records full-text access limits; no new matching published EP3 UB table is claimed.','small')

out=ROOT/'output/pdf/ep3_bound_screening_and_pilot.pdf'
def footer(c,doc):
    c.setFont('R',7);c.setFillColor(colors.HexColor('#62717e'))
    c.drawString(44,22,'EP3 bound screening and one-worker pilot | 29 November 2026')
    c.drawRightString(A4[0]-44,22,str(doc.page))
SimpleDocTemplate(str(out),pagesize=A4,leftMargin=44,rightMargin=44,topMargin=35,bottomMargin=36,
                  title='EP3 candidate screening, integration and one-worker pilot').build(story,onFirstPage=footer,onLaterPages=footer)
assert len(PdfReader(out).pages)==4
print(json.dumps(summary,indent=2));print(out)
