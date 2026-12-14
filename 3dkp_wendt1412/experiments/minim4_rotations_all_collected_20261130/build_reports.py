"""Build the final three miniM4 reports and a combined summary PDF."""
import json
from datetime import datetime
from pathlib import Path

import reportlab
from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, Spacer, Table, TableStyle, SimpleDocTemplate, PageBreak
from pypdf import PdfReader

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'output/pdf'
ROWS=json.loads((HERE/'report_rows.json').read_text())
SUMMARY=json.loads((HERE/'report_summary.json').read_text())
VALIDATION=json.loads((HERE/'validation.json').read_text())
PROTOCOL=json.loads((HERE/'protocol.json').read_text())
COLLECTION=json.loads((HERE/'collection.json').read_text())
NAVY=colors.HexColor('#17394d')
TEAL=colors.HexColor('#087666')
GRAY=colors.HexColor('#536772')
LIGHT=colors.HexColor('#edf3f6')
WIDTH=A4[0]-72
FONTS=Path(reportlab.__file__).parent/'fonts'
for name,file in [('Report','Vera.ttf'),('Report-Bold','VeraBd.ttf'),('Report-Italic','VeraIt.ttf'),('Report-BoldItalic','VeraBI.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(FONTS/file)))
pdfmetrics.registerFontFamily('Report',normal='Report',bold='Report-Bold',italic='Report-Italic',boldItalic='Report-BoldItalic')
STYLES={
    'label':ParagraphStyle('label',fontName='Report-Bold',fontSize=8,leading=11,textColor=TEAL,spaceAfter=7),
    'title':ParagraphStyle('title',fontName='Report-Bold',fontSize=23,leading=28,textColor=NAVY,spaceAfter=7),
    'subtitle':ParagraphStyle('subtitle',fontName='Report',fontSize=9,leading=13,textColor=GRAY,spaceAfter=12),
    'body':ParagraphStyle('body',fontName='Report',fontSize=9.5,leading=14,textColor=NAVY,spaceAfter=9),
    'small':ParagraphStyle('small',fontName='Report',fontSize=8,leading=11,textColor=GRAY,spaceAfter=7),
    'section':ParagraphStyle('section',fontName='Report-Bold',fontSize=12,leading=16,textColor=NAVY,spaceBefore=13,spaceAfter=7),
    'kpi':ParagraphStyle('kpi',fontName='Report-Bold',fontSize=18,leading=23,textColor=NAVY),
    'kpilabel':ParagraphStyle('kpilabel',fontName='Report',fontSize=8,leading=11,textColor=GRAY),
}


def p(text,style='body'):
    return Paragraph(text,STYLES[style])


def stamp(value):
    return datetime.fromisoformat(value).strftime('%d %b %Y, %H:%M UTC')


def kpis(values):
    cells=[[p(v,'kpi'),p(label,'kpilabel')] for v,label in values]
    t=Table([cells],colWidths=[WIDTH/len(cells)]*len(cells))
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,-1),LIGHT),('VALIGN',(0,0),(-1,-1),'TOP'),
        ('TOPPADDING',(0,0),(-1,-1),9),('BOTTOMPADDING',(0,0),(-1,-1),9),
        ('LEFTPADDING',(0,0),(-1,-1),11)]))
    return t


def footer(canvas,doc):
    canvas.saveState();canvas.setStrokeColor(colors.HexColor('#cfdae0'))
    canvas.line(36,35,A4[0]-36,35)
    canvas.setFillColor(GRAY);canvas.setFont('Report',7)
    canvas.drawString(36,23,'miniM4 | EP3 rotations | Final results | 30 Nov 2026')
    canvas.drawRightString(A4[0]-36,23,str(doc.page));canvas.restoreState()


def result_story(n):
    rows=[r for r in ROWS if r['n']==n];s=SUMMARY[str(n)]
    story=[p('MINIM4 BENCHMARK / FINAL RESULTS','label'),p(f'{n}-box rotation results','title'),
        p('Egeblad-Pisinger EP3 | 20 instances | Up to six axis-aligned orientations','subtitle'),
        kpis([(f"{s['optimal']} / 20",'proven optimal'),(f"{s['mean_gap_percent']:.2f}%",'mean remaining gap'),
              (str(s['time_limit']),'one-hour timeouts')]),Spacer(1,11),
        p('<b>Historical reference:</b> The two 2009 columns use fixed orientations. Those upper bounds do not bound the rotation-enabled problem. They are included for context, not as a like-for-like solver comparison.','small')]
    data=[['Instance','2009 best\nfixed','2009 UB\nfixed','Run best\nrotations','Run UB\nrotations','Gap','Proven\noptimal','Runtime']]
    for r in rows:
        seconds=r['seconds'];sec=round(seconds)
        runtime='1h limit' if r['status']=='TIME_LIMIT' else (f'{seconds:.2f}s' if seconds<60 else f'{sec//60}m {sec%60:02d}s')
        data.append([r['name'].removeprefix(f'ep3-{n}-'),f"{r['paper_best']:,}",f"{r['paper_upper']:,}",
            f"{r['lower_bound']:,}",f"{r['upper_bound']:,}",f"{r['gap_percent']:.2f}%",
            'Yes' if r['status']=='OPTIMAL' else 'No',runtime])
    widths=[58,65,65,71,71,49,56,WIDTH-435]
    assert abs(sum(widths)-WIDTH)<1e-7
    t=Table(data,colWidths=widths,rowHeights=[30]+[17.5]*20,repeatRows=1)
    style=[('BACKGROUND',(0,0),(-1,0),NAVY),('TEXTCOLOR',(0,0),(-1,0),colors.white),
        ('FONTNAME',(0,0),(-1,0),'Report-Bold'),('FONTNAME',(0,1),(-1,-1),'Report'),
        ('FONTSIZE',(0,0),(-1,-1),8),('LEADING',(0,0),(-1,-1),10),
        ('ALIGN',(1,0),(5,-1),'RIGHT'),('ALIGN',(6,0),(-1,-1),'CENTER'),
        ('VALIGN',(0,0),(-1,-1),'MIDDLE'),('LEFTPADDING',(0,0),(-1,-1),5),
        ('RIGHTPADDING',(0,0),(-1,-1),5),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,LIGHT])]
    for i,r in enumerate(rows,1):
        if r['status']=='OPTIMAL':
            style += [('FONTNAME',(3,i),(4,i),'Report-Bold'),('TEXTCOLOR',(3,i),(4,i),TEAL),('TEXTCOLOR',(6,i),(6,i),TEAL)]
    t.setStyle(TableStyle(style));story += [t,Spacer(1,9)]
    largest=s['max_gap_case'].removeprefix(f'ep3-{n}-')
    smallest=s['smallest_open_gap_case'].removeprefix(f'ep3-{n}-')
    story += [p(f'<b>Reading the results:</b> Instance prefix is ep3-{n}-. UB = upper bound. Green values are proven optima for this rotation-enabled model. Gap = 100(UB - best)/best; the mean includes all 20 cases. Largest gap: {s["max_gap_percent"]:.2f}% ({largest}); smallest unresolved: {s["smallest_open_gap_percent"]:.2f}% ({smallest}).','small'),
        p(f'<b>Method:</b> Integrated integer-coordinate CP-SAT geometry with the original full bound stack and shared orientation choices. OR-Tools {PROTOCOL["ortools"]}; seed 0; one solver worker per instance. Fresh greedy starts and volume bounds. Each 3,600-second budget includes initialization and model construction. Runtime is per-instance elapsed time.','small'),
        p(f'<b>Hardware and completion:</b> Mac mini M4, 16 GiB RAM. At most { {20:3,40:2,60:1}[n] } genuinely rotating instances ran concurrently under the fixed memory-credit policy. Phase completed {stamp(s["completed_utc"])}. All 20 final and 20 starting packings passed local integer geometry and profit checks.','small'),
        p('<b>Reference:</b> Egeblad and Pisinger (2009), <i>Heuristic approaches for the two- and three-dimensional knapsack packing problem</i>, COR 36, 1026-1049, Table 8. Historical raw Best and Bound columns. <link href="https://doi.org/10.1016/j.cor.2007.12.004" color="#087666">doi:10.1016/j.cor.2007.12.004</link>.','small'),
        p('<b>Evidence:</b> experiments/minim4_rotations_all_collected_20261130/ contains the frozen sources, inputs, logs, packings, checksum manifest, validation results and report CSV. These are results of this run; no current literature ranking is claimed.','small')]
    return story


def overview_story():
    story=[p('MINIM4 BENCHMARK / COMPLETE BATCH','label'),p('EP3 rotation benchmark','title'),
        p('Final report | 20-, 40- and 60-box instances | 30 November 2026','subtitle'),
        kpis([('60 / 60','runs completed'),('17','proven optima'),('43','one-hour timeouts')]),Spacer(1,15),
        p('All runs finished successfully at <b>01:04 UTC on 30 November 2026</b>. Every final packing and starting packing has been checked locally against the original integer dimensions and profits. No failed runs were recorded.'),
        p('Results by problem size','section')]
    data=[['Items','Completed','Proven optimal','Mean gap','Median gap','Largest gap']]
    for n in (20,40,60):
        s=SUMMARY[str(n)];data.append([str(n),'20 / 20',str(s['optimal']),f"{s['mean_gap_percent']:.2f}%",f"{s['median_gap_percent']:.2f}%",f"{s['max_gap_percent']:.2f}%"])
    t=Table(data,colWidths=[49,83,106,95,95,WIDTH-428],rowHeights=[28]+[31]*3)
    t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),NAVY),('TEXTCOLOR',(0,0),(-1,0),colors.white),
        ('FONTNAME',(0,0),(-1,0),'Report-Bold'),('FONTNAME',(0,1),(-1,-1),'Report'),
        ('FONTSIZE',(0,0),(-1,-1),9),('ALIGN',(1,0),(-1,-1),'RIGHT'),('VALIGN',(0,0),(-1,-1),'MIDDLE'),
        ('ROWBACKGROUNDS',(0,1),(-1,-1),[LIGHT,colors.white])]))
    story += [t,Spacer(1,9),p('Gap = 100(upper bound - best packing value)/best packing value. Means and medians include all 20 instances in each size group, including zero-gap optima.','small'),
        p('What the results establish','section'),
        p('Proofs become less frequent as instance size increases. Time-limited runs retain feasible packings and solver-reported upper bounds. The largest gaps are <b>10.12%</b> on ep3-20-U-C-90, <b>22.99%</b> on ep3-40-F-C-90, and <b>34.05%</b> on ep3-60-F-R-50.'),
        p('Run configuration','section'),
        p(f'Mac mini M4 with 16 GiB RAM; arm64; Python {PROTOCOL["python"]}; OR-Tools {PROTOCOL["ortools"]}. Each instance uses one CP-SAT worker, seed 0, and a total 3,600-second budget including setup. The geometry model uses the original full bound stack. Later enhanced-stack, hybrid and CCM1 experiments are separate from this batch.'),
        p('All distinct fitting axis-aligned orientations are allowed, up to six per item, with original EP3 profits and fresh greedy starts. Size groups ran sequentially. Memory limits allowed up to three, two and one genuinely rotating jobs for 20, 40 and 60 boxes respectively.'),
        p('Verification and provenance','section'),
        p(f'<b>{VALIDATION["downloaded_files_verified"]} downloaded files</b> matched remote SHA-256 checksums, and <b>{VALIDATION["manifest_files_verified"]} source/input files</b> matched the launch manifest. All 60 final packings and 60 starting packings passed local containment, orientation, non-overlap and exact-profit validation. Per-instance files agree with the aggregate results and summaries.'),
        p('Local verification checks feasible packings and result consistency; it does not independently rerun CP-SAT upper-bound proofs.','small'),
        p('The following pages reproduce the per-instance tables. Historical 2009 fixed-orientation columns are reference values for a different feasible set; their upper bounds do not certify rotation-enabled solutions. No current best-known-solution or SOTA comparison is asserted.','small'),
        p(f'Collected {stamp(COLLECTION["collected_utc"])} from worker@miniM4. Detailed evidence: experiments/minim4_rotations_all_collected_20261130/.','small')]
    return story


def build(path,story,title,pages):
    SimpleDocTemplate(str(path),pagesize=A4,leftMargin=36,rightMargin=36,topMargin=29,bottomMargin=47,
        title=title,author='EP3 benchmark report').build(story,onFirstPage=footer,onLaterPages=footer)
    pdf=PdfReader(path)
    assert len(pdf.pages)==pages,(path,len(pdf.pages))
    return pdf


def validate_page(page,n):
    text=page.extract_text()
    for r in [r for r in ROWS if r['n']==n]:
        assert r['name'].removeprefix(f'ep3-{n}-') in text
        for key in ('paper_best','paper_upper','lower_bound','upper_bound'):
            assert f'{r[key]:,}' in text,(r['name'],key)
        assert f'{r["gap_percent"]:.2f}%' in text


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    outputs=[]
    for n in (20,40,60):
        path=OUT/f'egeblad_ep3_{n}_rotations_results_comparison.pdf'
        pdf=build(path,result_story(n),f'EP3-{n}: final miniM4 rotation results',1)
        validate_page(pdf.pages[0],n);outputs.append(str(path))
    combined=overview_story()
    for n in (20,40,60):combined += [PageBreak(),*result_story(n)]
    path=OUT/'egeblad_ep3_rotations_final_report.pdf'
    pdf=build(path,combined,'EP3 rotations: complete miniM4 benchmark report',4)
    for i,n in enumerate((20,40,60),1):validate_page(pdf.pages[i],n)
    outputs.append(str(path))
    (HERE/'report_outputs.json').write_text(json.dumps(outputs,indent=2)+'\n')
    print('\n'.join(outputs))


if __name__=='__main__':main()
