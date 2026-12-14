"""Generate the verified one-hour comparison report."""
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


def main():
    a=json.loads((HERE/'analysis.json').read_text())
    p=json.loads((HERE/'protocol.json').read_text())
    results=json.loads((HERE/'results.json').read_text())
    assert a['passed']
    font=Path(reportlab.__file__).parent/'fonts'
    for name,file in [('R','Vera.ttf'),('B','VeraBd.ttf')]:
        pdfmetrics.registerFont(TTFont(name,str(font/file)))
    pdfmetrics.registerFontFamily('R',normal='R',bold='B',italic='R',boldItalic='B')
    styles={key:ParagraphStyle(key,fontName='B' if key in ('title','h') else 'R',fontSize=size,leading=lead,spaceAfter=gap,
               textColor=colors.HexColor('#163e59') if key in ('title','h') else colors.black)
            for key,size,lead,gap in [('title',18,22,12),('h',11,15,7),('p',9,13,8),('small',8,11,7),('cell',8,11,0)]}
    story=[]
    def para(text,style='p'):story.append(Paragraph(text,styles[style]))
    def table(rows,widths):
        t=Table([[Paragraph(escape(str(c)).replace('\n','<br/>'),styles['cell']) for c in row] for row in rows],
                colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#cbdce5')),('VALIGN',(0,0),(-1,-1),'TOP'),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#eef3f5'),colors.white]),
            ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
        story.extend([t,Spacer(1,9)])
    para('One-hour rotation comparison','title')
    para('29 November 2026 | Six axis-aligned orientations | One worker per instance','small')
    para('Question: did setup overhead cause the 60-second pilot regressions?','h')
    para('Old v1 versus enhanced v2 on rotating 40-U-R-90 and 60-F-C-50. Each run received a 3,600-second end-to-end budget. Cumulative constraints were disabled to isolate the bound-stack change. Both variants reused the exact saved starting packing from the short pilot, with the same seed and geometry code.')
    para('Final results','h')
    rows=[['Instance','Stack','LB','UB','Gap %','Setup s','Search s']]
    for r in results:
        rows.append([r['name'].removeprefix('ep3-'),r['variant'],f"{r['lower_bound']:,}",f"{r['upper_bound']:,}",
                     f"{100*r['gap']:.2f}",f"{r['stats']['setup_seconds']:.1f}",f"{r['stats']['solver_seconds']:.1f}"])
    table(rows,[107,68,76,76,56,62,62])
    for c in a['comparisons']:
        old,new=c['final']['v1'],c['final']['enhanced']
        sign='smaller' if new['gap']<old['gap'] else 'larger' if new['gap']>old['gap'] else 'equal'
        overhead=c['setup_wall_seconds']['enhanced']-c['setup_wall_seconds']['v1']
        para(f"<b>{c['name'].removeprefix('ep3-')}:</b> enhanced has a {sign} final gap. Additional setup cost was {overhead:.1f}s ({100*overhead/3600:.2f}% of the hour). Status: v1 {old['status']}; enhanced {new['status']}.")
    persistent=[c['name'].removeprefix('ep3-') for c in a['comparisons']
        if c['final']['enhanced']['gap']>c['final']['v1']['gap']
        and all(c['at_common_search_'+clock]['enhanced']['gap']>c['at_common_search_'+clock]['v1']['gap'] for clock in ('wall','cpu'))]
    if persistent:
        para('<b>Overhead finding:</b> the enhanced deficit persists at equal search-wall and equal search-CPU checkpoints on '+', '.join(persistent)+'. Setup delay alone therefore does not explain the regression in these runs. The experiment does not isolate which added cut family or changed search decision caused it.')
    para('Why the short pilot was inconclusive','h')
    para('In the prior 60-second pilot, v1/enhanced setup was 6.5/14.9s for 40 boxes and 16.8/51.4s for 60 boxes. Enhanced 60-box search received only 7.5s. At that same search time, v1 had also made no improvement. For 40 boxes, v1 was still ahead at equal 45.2s of search. Thus overhead was a plausible major factor for 60 boxes, but did not fully explain the observed 40-box trajectory.')
    para('Validity and scope','h')
    para(f"All {a['validated_packings']} final packings passed independent integer geometry validation. Input, source and start hashes were verified; both paired starts match exactly. One CP-SAT worker and one LP thread were configured per process. Gap = (UB-LB)/max(1,LB). No full batch was launched.")
    para(f"Host: {escape(p['host'])}, {p['machine']}, four logical CPUs. Four independent runs overlapped; CPU time was logged to help assess contention. These are local results, not MacMiniM4 measurements. One seed/repeat does not establish a general speedup.",'small')
    story.append(PageBreak())
    para('Progress and setup-adjusted comparison','title')
    para('Equal total elapsed time','h')
    rows=[['Instance','Elapsed','v1 LB / gap %','Enhanced LB / gap %']]
    for c in a['comparisons']:
        for seconds,states in c['checkpoints'].items():
            rows.append([c['name'].removeprefix('ep3-'),f'{int(seconds)//60} min',
                *[f"{states[v]['lower']:,} / {100*states[v]['gap']:.2f}" for v in ('v1','enhanced')]])
    table(rows,[127,70,155,155])
    para('Equal search time, excluding setup','h')
    rows=[['Instance / clock','Common s','v1 LB / gap %','Enhanced LB / gap %']]
    for c in a['comparisons']:
        for clock in ('wall','cpu'):
            states=c['at_common_search_'+clock]
            rows.append([c['name'].removeprefix('ep3-')+' / '+clock,f"{c['common_search_'+clock+'_seconds']:.1f}",
                *[f"{states[v]['lower']:,} / {100*states[v]['gap']:.2f}" for v in ('v1','enhanced')]])
    table(rows,[150,67,145,145])
    para('Each common checkpoint is the shorter observed search duration of the pair, measured from solve_started. Bounds and incumbents come from saved event trajectories. CPU time is process CPU time, including callbacks; these are diagnostic slices of the same runs, not independent equal-CPU reruns. Concurrent OS scheduling and per-LP wall-time limits remain possible influences.','small')
    para('Time to a shared solution value','h')
    for c in a['comparisons']:
        hit=c['time_to_common_lower']
        para(f"{c['name'].removeprefix('ep3-')}: both reached at least {c['common_final_lower']:,}. First search-only wall times were {hit['v1']['search_wall_seconds']:.1f}s for v1 and {hit['enhanced']['search_wall_seconds']:.1f}s for enhanced. The target is the smaller final LB, chosen after the runs; this is descriptive, not a prespecified speedup test.",'small')
    para('Reproducibility','h')
    para('The experiment directory contains frozen source modules and input files, original shared starts, protocol and source hashes, per-run event logs with wall/CPU clocks, final packings, analysis.json, and run.py/analyze.py/report.py. Solver versions and host details are recorded in protocol.json. The production solver code was not changed for this comparison.','small')
    out=ROOT/'output/pdf/ep3_rotation_one_hour_comparison.pdf'
    def footer(canvas,doc):
        canvas.setFont('R',7);canvas.setFillColor(colors.HexColor('#62717e'))
        canvas.drawString(44,22,'EP3 one-hour rotation comparison | 29 November 2026')
        canvas.drawRightString(A4[0]-44,22,str(doc.page))
    SimpleDocTemplate(str(out),pagesize=A4,leftMargin=44,rightMargin=44,topMargin=35,bottomMargin=36,
                       title='EP3 one-hour old versus enhanced rotation comparison').build(story,onFirstPage=footer,onLaterPages=footer)
    assert len(PdfReader(out).pages)==2
    print(out)


if __name__=='__main__':main()
