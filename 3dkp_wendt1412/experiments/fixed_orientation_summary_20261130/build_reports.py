"""Build reproducible fixed-orientation reports from the consolidated result snapshot."""
import json
from pathlib import Path
import reportlab
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, PageBreak
from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'output/pdf'
D = json.loads((HERE / 'results.json').read_text())
ROWS, SUMMARY = D['rows'], D['summary']
W = A4[0] - 72
NAVY, TEAL, GRAY, LIGHT = [colors.HexColor(c) for c in ('#17394d', '#087666', '#536772', '#edf3f6')]
for name, file in [('Report','Vera.ttf'),('Report-Bold','VeraBd.ttf'),('Report-Italic','VeraIt.ttf')]:
    pdfmetrics.registerFont(TTFont(name, str(Path(reportlab.__file__).parent / 'fonts' / file)))
pdfmetrics.registerFontFamily('Report', normal='Report', bold='Report-Bold', italic='Report-Italic', boldItalic='Report-Bold')
styles = {
    'label': ParagraphStyle('label', fontName='Report-Bold', fontSize=8, leading=11, textColor=TEAL, spaceAfter=7),
    'title': ParagraphStyle('title', fontName='Report-Bold', fontSize=23, leading=28, textColor=NAVY, spaceAfter=7),
    'sub': ParagraphStyle('sub', fontName='Report', fontSize=9, leading=13, textColor=GRAY, spaceAfter=12),
    'body': ParagraphStyle('body', fontName='Report', fontSize=9, leading=13, textColor=NAVY, spaceAfter=7),
    'small': ParagraphStyle('small', fontName='Report', fontSize=8, leading=11, textColor=GRAY, spaceAfter=7),
    'section': ParagraphStyle('section', fontName='Report-Bold', fontSize=12, leading=16, textColor=NAVY, spaceBefore=10, spaceAfter=6),
    'kpi': ParagraphStyle('kpi', fontName='Report-Bold', fontSize=18, leading=23, textColor=NAVY),
}
def p(text, style='body'): return Paragraph(text, styles[style])
def kpis(values):
    t = Table([[[p(value,'kpi'),p(label,'small')] for value,label in values]], colWidths=[W/len(values)]*len(values))
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),LIGHT),('VALIGN',(0,0),(-1,-1),'TOP'),('TOPPADDING',(0,0),(-1,-1),9),('BOTTOMPADDING',(0,0),(-1,-1),5),('LEFTPADDING',(0,0),(-1,-1),11)]))
    return t

def table(data, widths, row_height=19):
    t=Table(data,colWidths=widths,rowHeights=[30]+[row_height]*(len(data)-1),repeatRows=1)
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),NAVY),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTNAME',(0,0),(-1,0),'Report-Bold'),('FONTNAME',(0,1),(-1,-1),'Report'),('FONTSIZE',(0,0),(-1,-1),8),('LEADING',(0,0),(-1,-1),10),('ALIGN',(1,0),(-1,-1),'RIGHT'),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),6),('RIGHTPADDING',(0,0),(-1,-1),6),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,LIGHT])]))
    return t

def footer(c,doc):
    c.saveState();c.setStrokeColor(colors.HexColor('#cfdae0'));c.line(36,35,A4[0]-36,35)
    c.setFillColor(GRAY);c.setFont('Report',7);c.drawString(36,23,'EP3 | Fixed orientations | Consolidated results | 30 Nov 2026')
    c.drawRightString(A4[0]-36,23,str(doc.page));c.restoreState()

REFERENCE = '<b>Reference:</b> Egeblad and Pisinger (2009), <i>Heuristic approaches for the two- and three-dimensional knapsack packing problem</i>, COR 36, 1026-1049, Table 8. <link href="https://doi.org/10.1016/j.cor.2007.12.004" color="#087666">doi:10.1016/j.cor.2007.12.004</link>. The 2009 columns are historical Best and raw Bound values, not verified current literature records.'
METHOD = {
20: 'The 300-second decomposed CP-SAT cohort proved 17 cases. Later continuations proved L-C-50, U-C-90 and F-C-90, completing all 20. These follow-up results are included here.',
40: 'The one-hour warm-start integrated cohort proved five cases. The three-hour continuation improved F-R-90 to 369,504; a later one-hour, three-worker run improved U-R-90 to 371,625. The mean gap fell from 3.96% to 3.79%, with no additional proofs.',
60: 'The consolidated continuation results retain three proven optima. Compared with the one-hour baseline, six packings and one upper bound improved; the mean gap fell from 6.97% to 6.58%. Continuations include three-hour runs and local/remote follow-ups.'}
SOURCES = {
20: 'full_stack_improved_native_20_fixed_300s_20261124; full_stack_cpsat_unlimited_fixed_20261124.',
40: 'integrated_40_warm_3600s_20261127; integrated_40_overnight_20261127; cpsat_workers_40_ur90_3600s_20261128.',
60: 'ep3_60_consolidated_20261128 (results, summary and validation records).'}

def detail(n):
    rs=[r for r in ROWS if r['boxes']==n];s=SUMMARY[str(n)]
    story=[p('FIXED ORIENTATIONS / CONSOLIDATED RESULTS','label'),p(f'{n}-box packing results','title'),p('Egeblad-Pisinger EP3 | 20 instances | No rotations | 30 November 2026','sub'),kpis([(f"{s['optimal']} / 20",'proven optimal'),(f"{s['mean_gap_percent']:.2f}%",'mean remaining gap'),(str(20-s['optimal']),'unresolved instances')]),Spacer(1,11)]
    data=[['Instance','2009\nbest','2009\nUB','Our\nbest','Our\nUB','Gap','Proven\noptimal']]
    for r in rs:
        data.append([r['name'].removeprefix(f'ep3-{n}-'),f"{r['paper_best']:,}",f"{r['paper_bound']:,}",f"{r['lower_bound']:,}",f"{r['upper_bound']:,}",f"{r['gap_percent']:.2f}%",'Yes' if r['optimal'] else 'No'])
    t=table(data,[65,77,77,80,80,59,W-438],18)
    for i,r in enumerate(rs,1):
        if r['lower_bound']>r['paper_best']:
            t.setStyle(TableStyle([('TEXTCOLOR',(3,i),(3,i),TEAL),('FONTNAME',(3,i),(3,i),'Report-Bold')]))
        if r['optimal']:t.setStyle(TableStyle([('TEXTCOLOR',(6,i),(6,i),TEAL),('FONTNAME',(6,i),(6,i),'Report-Bold')]))
    story += [t,Spacer(1,10),p(f"<b>Historical comparison:</b> Our packing values improve {s['better_than_2009']} cases, match {s['matched_2009']} and remain below {s['below_2009']}. Upper bounds improve in {s['tighter_upper_than_2009']} of 20 cases. Green packing values indicate improvements over the paper.",'small'),p('<b>Follow-up results:</b> '+METHOD[n],'small'),p(f'<b>Reading the table:</b> All names begin ep3-{n}-. UB = upper bound. Gap = 100(UB - best)/best; the mean includes all 20 cases. Equality of best and UB establishes optimality. These are consolidated results from different budgets and hosts; no cumulative runtime is inferred.','small'),p(REFERENCE,'small'),p('<b>Sources under experiments/:</b> '+SOURCES[n]+' Per-instance source paths are recorded in fixed_orientation_summary_20261130/results.json.','small')]
    return story

def overview():
    s=SUMMARY['all']
    story=[p('FIXED ORIENTATIONS / COMPLETE SUMMARY','label'),p('EP3 fixed-orientation results','title'),p('20-, 40- and 60-box instances | Consolidated through 30 November 2026','sub'),kpis([('28 / 60','proven optimal'),('32','unresolved instances'),(f"{s['mean_gap_percent']:.2f}%",'overall mean gap')]),Spacer(1,14),p('All 20-box cases are solved to proven optimality. The 40- and 60-box groups retain 15 and 17 unresolved cases respectively. The tables incorporate saved follow-up improvements; no new solver runs were performed for this report.'),p('Results by problem size','section')]
    data=[['Boxes','Instances','Proven\noptimal','Unresolved','Mean\ngap']]
    for n in (20,40,60):
        v=SUMMARY[str(n)];data.append([str(n),'20',str(v['optimal']),str(20-v['optimal']),f"{v['mean_gap_percent']:.2f}%"])
    data.append(['All','60','28','32',f"{s['mean_gap_percent']:.2f}%"])
    story += [table(data,[65,100,120,120,W-405],28),Spacer(1,9),p('Gap = 100(upper bound - best packing value)/best packing value. Arithmetic means include proven optima with zero gap. Equal cohort sizes make the overall mean the average of the three cohort means.','small'),p('Comparison with the 2009 reference','section'),p('<b>25 packings improve</b> on the paper, 28 match and seven remain below it. Our upper bounds are tighter in <b>56 of 60 cases</b>. Both this report and the historical reference use fixed orientations. These are comparisons with the paper, not claims about current literature records.'),p('What the follow-ups changed','section'),p('For 40 boxes, the mean gap improved from <b>3.96% to 3.79%</b>, incorporating better F-R-90 and U-R-90 packings. For 60 boxes, it improved from <b>6.97% to 6.58%</b>, with six better packings and one tighter upper bound. Neither set of follow-ups added optimality proofs.'),p('Scope and interpretation','section'),p('These results combine earlier searches, warm starts, longer continuations and a separate worker-count experiment. Budgets, starting solutions and hosts differ. They therefore do not provide a matched runtime comparison with the one-hour rotation-enabled miniM4 batch. Per-instance runtime is omitted because cumulative computation is not established.'),p('The report reproduces saved feasible-solution values and upper bounds; PDF generation checks source agreement and arithmetic, and does not independently rerun solver proofs. The 60-box consolidation includes a saved validation record for all final packings.','small'),p(REFERENCE,'small'),p('<b>Evidence:</b> experiments/fixed_orientation_summary_20261130/results.json contains all 60 rows, summary statistics and separate source paths for each packing value and upper bound. The next three pages provide the complete per-instance tables.','small')]
    return story

def verify_sources():
    cache={}
    for r in ROWS:
        for value,source in [('lower_bound','packing_source'),('upper_bound','upper_bound_source')]:
            path=r[source]
            if path not in cache:
                raw=json.loads((ROOT/path).read_text());cache[path]=raw if isinstance(raw,list) else [raw]
            assert any(x.get('name')==r['name'] and x.get(value)==r[value] and not x.get('rotations',False) for x in cache[path]),(r['name'],value)
        assert r['gap_percent']==100*(r['upper_bound']-r['lower_bound'])/r['lower_bound']
    for n in [20,40,60,'all']:
        rs=[r for r in ROWS if n=='all' or r['boxes']==n];s=SUMMARY[str(n)]
        assert len(rs)==s['instances']
        assert sum(r['optimal'] for r in rs)==s['optimal']
        assert abs(sum(r['gap_percent'] for r in rs)/len(rs)-s['mean_gap_percent'])<1e-10

def verify_page(page,n):
    text=page.extract_text()
    for r in ROWS:
        if r['boxes']!=n:continue
        assert r['name'].removeprefix(f'ep3-{n}-') in text
        for key in ['paper_best','paper_bound','lower_bound','upper_bound']:assert f'{r[key]:,}' in text
        assert f"{r['gap_percent']:.2f}%" in text

def build(path,story,pages):
    SimpleDocTemplate(str(path),pagesize=A4,leftMargin=36,rightMargin=36,topMargin=29,bottomMargin=47,title='EP3 fixed-orientation packing results',author='EP3 benchmark report').build(story,onFirstPage=footer,onLaterPages=footer)
    pdf=PdfReader(path);assert len(pdf.pages)==pages,(path,len(pdf.pages));return pdf

if __name__=='__main__':
    verify_sources();OUT.mkdir(parents=True,exist_ok=True);outputs=[]
    for n in (20,40,60):
        path=OUT/f'egeblad_ep3_{n}_fixed_results_comparison.pdf';pdf=build(path,detail(n),1);verify_page(pdf.pages[0],n);outputs.append(str(path))
    story=overview()
    for n in (20,40,60):story += [PageBreak(),*detail(n)]
    path=OUT/'egeblad_ep3_fixed_final_report.pdf';pdf=build(path,story,4)
    for i,n in enumerate((20,40,60),1):verify_page(pdf.pages[i],n)
    outputs.append(str(path));(HERE/'report_checks.json').write_text(json.dumps({'source_values_match':True,'summary_arithmetic_matches':True,'pdf_tables_match':True,'outputs':outputs},indent=2)+'\n')
    print('\n'.join(outputs))
