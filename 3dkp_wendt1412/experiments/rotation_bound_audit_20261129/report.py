"""Build the report after run.py and verify.py complete."""
import hashlib
import json
from pathlib import Path
from xml.sax.saxutils import escape
import reportlab
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Table, TableStyle, Spacer, PageBreak
from pypdf import PdfReader

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
rows=json.loads((HERE/'results.json').read_text())
verified=json.loads((HERE/'verification.json').read_text())
assert len(rows)==verified['cases']==60 and verified['passed']
assert len({r['name'] for r in rows})==60
protocol=json.loads((HERE/'protocol.json').read_text())
summary={}
for n in (20,40,60):
    own=[r for r in rows if r['n']==n];assert len(own)==20
    summary[str(n)]=dict(instances=20,
        improved_over_published=sum(r['new_bound']<r['best_verified_published_rotation_ub'] for r in own),
        improved_over_volume=sum(r['new_bound']<r['ep09_1d'] for r in own),
        mean_reduction_vs_published_percent=100*sum(1-r['combined_bound']/r['best_verified_published_rotation_ub'] for r in own)/20,
        max_reduction_vs_published_percent=100*max(1-r['combined_bound']/r['best_verified_published_rotation_ub'] for r in own),
        bkrs_better_integer=sum(r['methods']['bkrs13_group_lifting']['upper_bound']<r['methods']['fs04_rotations']['upper_bound'] for r in own),
        bkrs_better_lp=sum(r['methods']['bkrs13_group_lifting']['lp_upper_bound']<r['methods']['fs04_rotations']['lp_upper_bound'] for r in own),
        total_seconds=sum(r['seconds'] for r in own))
improved_search=[dict(name=r['name'],lower=r['known_search_lower'],old_upper=r['known_search_upper'],
    new_upper=r['best_available_bound'],old_gap_percent=100*(r['known_search_upper']/r['known_search_lower']-1),
    new_gap_percent=100*(r['best_available_bound']/r['known_search_lower']-1))
    for r in rows if r['known_search_upper'] and r['best_available_bound']<r['known_search_upper']]
totals=dict(by_size=summary,improved_existing_search=improved_search,
    improved_over_published=sum(s['improved_over_published'] for s in summary.values()),
    improved_over_volume=sum(s['improved_over_volume'] for s in summary.values()),
    tested_instances=60,completed_method_runs=120,workers_per_method=1,
    new_geometric_optima=sum(r['known_search_lower'] is not None and r['known_search_upper']>r['known_search_lower'] and r['best_available_bound']==r['known_search_lower'] for r in rows),
    source_hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in HERE.glob('*.py')})
(HERE/'summary.json').write_text(json.dumps(totals,indent=2)+'\n')

out=ROOT/'output/pdf/egeblad_ep3_rotations_upper_bound_audit.pdf'
fontdir=Path(reportlab.__file__).parent/'fonts'
for name,file in [('R','Vera.ttf'),('R-Bold','VeraBd.ttf'),('R-Italic','VeraIt.ttf'),('R-BoldItalic','VeraBI.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(fontdir/file)))
pdfmetrics.registerFontFamily('R',normal='R',bold='R-Bold',italic='R-Italic',boldItalic='R-BoldItalic')
S=getSampleStyleSheet()
S.add(ParagraphStyle(name='Title2',fontName='R-Bold',fontSize=18,leading=22,spaceAfter=9,textColor=colors.HexColor('#203b52')))
S.add(ParagraphStyle(name='Note',fontName='R',fontSize=8.3,leading=11.5,spaceAfter=8))
S.add(ParagraphStyle(name='Small',fontName='R',fontSize=7.4,leading=10,spaceAfter=6))
S.add(ParagraphStyle(name='Section2',fontName='R-Bold',fontSize=10.5,leading=14,spaceBefore=5,spaceAfter=6,textColor=colors.HexColor('#203b52')))
story=[]
def p(text,style='Note'):story.append(Paragraph(text,S[style]))
def table(data,widths,heights=None,font=7.6):
    t=Table(data,colWidths=widths,rowHeights=heights,repeatRows=1)
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#203b52')),
        ('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTNAME',(0,0),(-1,0),'R-Bold'),
        ('FONTNAME',(0,1),(-1,-1),'R'),('FONTSIZE',(0,0),(-1,-1),font),('LEADING',(0,0),(-1,-1),10),
        ('ALIGN',(1,0),(-1,-1),'RIGHT'),('VALIGN',(0,0),(-1,-1),'MIDDLE'),
        ('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f0f4f7')])]))
    return t

for n in (20,40,60):
    if n!=20:story.append(PageBreak())
    own=[r for r in rows if r['n']==n];s=summary[str(n)]
    p(f'EP3-{n}: rotation upper bounds','Title2')
    p('Original profits and copy counts | Six axis-aligned orientations | 29 November 2026')
    if n==20:
        p('<b>Published evidence:</b> EP09 remains the best numerical source verified for these exact instances. '
          'Use its <b>1D</b> column generally; on cube-only C-* instances, use the minimum of <b>1D</b> and <b>Bound</b>. '
          'No newer compatible numerical UB table was verified. This does not establish that none exists.')
        p(f'<b>New experiment:</b> two rotation-safe adaptations of published conservative-scale methods improve '
          f'the verified published baseline on <b>{totals["improved_over_published"]}/60</b> instances. '
          'These are newly computed bounds, not published records. Full source and validity notes are on page 4.')
    else:
        p('<b>Published</b> is EP09 1D, except for cube-only C-* rows where we use min(1D, Bound). '
          '<b>FS04</b> and <b>Lifted13</b> are newly computed rotation-safe adaptations. '
          'They do not require feasible packing solutions or completed Mac mini runs.')
    p(f'<b>This size:</b> {s["improved_over_published"]}/20 improve the published baseline; '
      f'{s["improved_over_volume"]}/20 improve the volume bound. Mean reduction against published: '
      f'<b>{s["mean_reduction_vs_published_percent"]:.2f}%</b> (all 20 cases).')
    headers=['Instance','EP09\n1D','Published\nvalid UB','FS04\nnew UB','Lifted13\nnew UB','Best test\n+ published','Previous\n1h UB']
    data=[headers]
    for r in own:
        data.append([r['name'].removeprefix(f'ep3-{n}-'),f"{r['ep09_1d']:,}",
            f"{r['best_verified_published_rotation_ub']:,}",f"{r['methods']['fs04_rotations']['upper_bound']:,}",
            f"{r['methods']['bkrs13_group_lifting']['upper_bound']:,}",f"{r['combined_bound']:,}",
            f"{r['known_search_upper']:,}" if r['known_search_upper'] is not None else '-'])
    t=table(data,[62,77,81,77,77,84,75],[33]+[20]*20)
    for i,r in enumerate(own,1):
        if r['new_bound']<r['best_verified_published_rotation_ub']:
            t.setStyle(TableStyle([('FONTNAME',(5,i),(5,i),'R-Bold'),('TEXTCOLOR',(5,i),(5,i),colors.HexColor('#08745c'))]))
    story.extend([t,Spacer(1,10)])
    p('<b>Reading:</b> smaller is better. Green values improve the verified published baseline. '
      'Best test + published retains the minimum of the three preceding bounds. The final column is the earlier '
      'collected Mac mini geometric-search UB; a dash means not included in this audit, not zero. '
      'An optimum of a relaxation is not necessarily a feasible packing optimum.','Small')
    if n==20:
        if improved_search:
            for r in improved_search:
                p(f'<b>Improvement beyond the previous one-hour run:</b> {r["name"]}: '
                  f'{r["old_upper"]:,} to <b>{r["new_upper"]:,}</b>. Keeping its incumbent '
                  f'{r["lower"]:,}, the gap falls from {r["old_gap_percent"]:.2f}% to '
                  f'<b>{r["new_gap_percent"]:.2f}%</b>.')
        else:p('The new bounds do not beat the existing one-hour geometric-search UBs on the 20-box set.')
    if n==60:
        p('<b>Published-table detail:</b> for C-C-50, EP09 Bound is 373,341, above its 1D bound of '
          '363,614. We retain the smaller valid published bound, 363,614.','Small')
    p(f'<b>Budget:</b> one solver worker, seed 0, sequential instances; up to 10 s for the LP and '
      f'5 s for integer relaxation search per method, plus construction and exact verification. '
      f'Total measured processing time for this size: {s["total_seconds"]:.1f} s. '
      'Both methods start with the volume bound only.','Small')

story.append(PageBreak())
p('Methods, evidence and validation','Title2')
p('What was tested','Section2')
p('<b>FS04:</b> Fekete and Schepers (2004), Proposition 3 and conservative-scale products. '
  'We evaluate k = 0,...,20, retain non-dominated axis maps, and combine them across the three axes. '
  'Our rotation adaptation uses one variable per feasible orientation and at most one orientation per physical item. '
  '<link href="https://arxiv.org/abs/cs/0402044" color="#245c88">Author paper</link>.')
p('<b>Lifted13:</b> Belov, Kartak, Rohling and Scheithauer (2013), conservative-scale maximization, '
  'author-manuscript Section 3.3, equation (24). We adapt the lifting subproblem to a multiple-choice knapsack '
  'over all orientations. Four FS seeds (k = 0, 1, 2, 4), each in ascending and descending profit order, augment '
  'the FS04 family. This is our adaptation of sequential lifting, not the full SLP algorithm or the authors\' software. '
  '<link href="https://doi.org/10.1007/s00291-011-0277-9" color="#245c88">Journal paper</link>; '
  '<link href="https://hdl.handle.net/11343/283194" color="#245c88">author manuscript record</link>.')
p('<b>Why rotations remain valid:</b> for an orientation of axis length s, its lifted weight is the axis capacity '
  'minus the maximum transformed weight of all other items fitting the residual length C-s. The exact subproblem '
  'allows every orientation but at most one per item. Consequently every feasible axis pattern survives. '
  'Fixing the orientations of any actual packing therefore gives valid conservative scales on all three axes, '
  'and hence a valid transformed-volume inequality. Shared orientation variables prevent inconsistent choices between rows.')
p('<b>Strength versus runtime:</b> the lifted family is mathematically at least as strong, but its five-second '
  'integer search can return a weaker bound on timeout. The report retains the better bound. '
  'All original volume constraints remain present. No layering, stability, guillotine or balance restriction is imposed.')
p('What the published comparison establishes','Section2')
p('<b>EP09:</b> all 60 published 1D values were independently reproduced by exact integer-profit dynamic programming '
  'on the local .3kp files. All twelve cube-only instances were checked from their dimensions. Thus fixed-orientation '
  'Bound values are applicable there; we retain min(1D, Bound). For other instances we do not transfer fixed-orientation UBs. '
  '<link href="https://doi.org/10.1016/j.cor.2007.12.004" color="#245c88">Egeblad and Pisinger (2009), Section 6.1 and Table 8</link>.')
p('The reviewed later sources did not supply a verified matching UB table: '
  '<link href="https://doi.org/10.1016/j.amc.2012.03.052" color="#245c88">Baldi et al. (2012)</link> use different ep3d profits or balancing restrictions; '
  '<link href="https://doi.org/10.1016/j.cor.2019.04.020" color="#245c88">Silva et al. (2019)</link> compare exact methods on other named datasets; '
  '<link href="https://optimization-online.org/wp-content/uploads/2021/01/8214.pdf" color="#245c88">Martin et al. (2021 preprint)</link> impose guillotine restrictions. '
  '<link href="https://doi.org/10.4230/LIPIcs.SoCG.2025.60" color="#245c88">Jansen et al. (2025)</link> give approximation guarantees; '
  '<link href="https://doi.org/10.1016/j.ejor.2026.01.039" color="#245c88">Guesser et al. (2026)</link> report volume-loading heuristics on BR instances.')
p('<b>Access limits:</b> the BKRS lifting equation was verified in indexed text of the authors\' manuscript; '
  'direct manuscript downloads were blocked. The Silva study was checked through the publisher abstract and introduction. '
  'The evidence ledger records these limits; this report does not claim an exhaustive literature optimum.','Small')
p('Reproducibility and checks','Section2')
p(f'All five validity tests passed, including exhaustive small patterns, grouped orientation choices and a feasible '
  f'rotated partition. All 20 stored final and initial packings satisfy the new rows. '
  f'<b>{verified["exact_lp_certificates"]}</b> exported LP certificates were recomputed with exact rational arithmetic; '
  f'<b>{verified["lifted_axis_certificates"]}</b> lifted axis certificates were verified by exact knapsack DP. '
  'Integer-relaxation timeouts use the global CP-SAT bound, never the relaxation incumbent.')
p(f'Runtime: Python {protocol["python"]}, OR-Tools {protocol["ortools"]}, HiGHS {protocol["highs"]}; '
  f'host {escape(protocol["host"])}, {protocol["machine"]}. '
  'Code, all 60 input checksums, integer matrices, LP multipliers, axis certificates, per-case timings and source decisions '
  'are in experiments/rotation_bound_audit_20261129/. Run run.py, verify.py, then report.py.','Small')

def footer(c,doc):
    c.setFont('R',7);c.setFillColor(colors.HexColor('#62717e'))
    c.drawString(31,22,'EP3 rotation upper-bound audit | 29 November 2026')
    c.drawRightString(A4[0]-31,22,str(doc.page))
SimpleDocTemplate(str(out),pagesize=A4,leftMargin=31,rightMargin=31,topMargin=26,bottomMargin=35,
                  title='EP3 rotations: published upper bounds and new method tests',author='Benchmark report').build(story,onFirstPage=footer,onLaterPages=footer)
pdf=PdfReader(out);assert len(pdf.pages)==4,len(pdf.pages)
for page,n in zip(pdf.pages,(20,40,60)):
    text=page.extract_text()
    for r in rows:
        if r['n']==n:
            assert r['name'].removeprefix(f'ep3-{n}-') in text
            for key in ('ep09_1d','best_verified_published_rotation_ub','combined_bound'):
                assert f'{r[key]:,}' in text,(r['name'],key)
print(json.dumps(totals,indent=2))
print(out)
