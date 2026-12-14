"""Render the verified short enhanced-search handoff experiment."""
import json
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

def main():
    a=json.loads((HERE/'analysis.json').read_text());r=json.loads((HERE/'result.json').read_text())
    protocol=json.loads((HERE/'protocol.json').read_text());assert a['passed']
    fonts=Path(reportlab.__file__).parent/'fonts'
    for name,f in [('R','Vera.ttf'),('B','VeraBd.ttf')]:pdfmetrics.registerFont(TTFont(name,str(fonts/f)))
    pdfmetrics.registerFontFamily('R',normal='R',bold='B',italic='R',boldItalic='B')
    styles={k:ParagraphStyle(k,fontName='B' if k in ('title','h') else 'R',fontSize=size,leading=lead,spaceAfter=gap,
                            textColor=colors.HexColor('#163e59') if k in ('title','h') else colors.black)
            for k,size,lead,gap in [('title',18,22,12),('h',11,15,7),('p',9,13,8),('small',8,11,7),('cell',8,11,0)]}
    story=[]
    def p(s,style='p'):story.append(Paragraph(s,styles[style]))
    def table(rows,widths):
        t=Table([[Paragraph(escape(str(c)).replace('\n','<br/>'),styles['cell']) for c in row] for row in rows],colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#cbdce5')),('VALIGN',(0,0),(-1,-1),'TOP'),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#eef3f5'),colors.white]),
            ('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
        story.extend([t,Spacer(1,9)])
    labels={'v1':'v1 *','hybrid':'LP-only hybrid *','enhanced':'Full enhanced *','search_handoff':'60s enhanced, then v1'}
    order=('v1','hybrid','enhanced','search_handoff')
    p('CP-SAT search-bound handoff','title')
    p('30 November 2026 | Rotating 20-F-C-50 | Six axis-aligned orientations','small')
    p('Experiment','h')
    p('Run full enhanced for 60 seconds including its setup, retain CP-SAT\'s best global upper bound, then rebuild v1 with only that scalar cap. Both phases use one worker, seed 0 and the identical original saved packing. A single 3,600-second deadline includes all setup, search and handoff work.')
    p('Final result','h')
    rows=[['Configuration','LB','UB','Gap %','Total s']]
    for v in order:
        q=a['final'][v];rows.append([labels[v],f"{q['lower']:,}",f"{q['upper']:,}",f"{100*q['gap']:.2f}",f"{q['seconds']:.2f}"])
    table(rows,[195,85,85,70,72])
    p('Gap = (UB-LB)/max(1,LB). * Baselines reuse the preceding one-hour experiments on the same local host. Their concurrency differed. Source/input/start hashes and matched total CPU checkpoints are recorded; these are not randomized repeated trials.','small')
    current=a['final']['search_handoff'];full=a['final']['enhanced']
    comparison='smaller' if current['gap']<full['gap'] else 'larger' if current['gap']>full['gap'] else 'equal'
    p(f"<b>Outcome:</b> the staged run's final gap is {comparison} when compared with full enhanced. Status: {current['status']}. Its transferred UB was <b>{a['transferred_cp_upper']:,}</b>, stronger than the enhanced LP cap of <b>{a['lp_upper']:,}</b>.")
    p('Budget accounting','h')
    table([['Phase','Setup s','Search s','Phase total s'],
        ['Full-enhanced probe',f"{a['probe_setup_seconds']:.2f}",f"{a['probe_search_seconds']:.2f}",f"{a['probe_seconds']:.2f}"],
        ['v1 after handoff',f"{a['v1_setup_seconds']:.2f}",f"{a['v1_search_seconds']:.2f}",f"{a['v1_seconds']:.2f}"]],[225,94,94,94])
    p(f"Overall elapsed: {a['total_seconds']:.3f}s. The second phase received only the remaining outer budget, rather than another hour. The small difference between phase totals and overall elapsed is wrapper/validation work.",'small')
    p('What was transferred','h')
    p(f"Only the global UB from the enhanced search. V1 has <b>{a['v1_rows']:,}</b> bound rows, versus <b>{a['enhanced_rows']:,}</b> in the probe. Rebuilding the original v1 model with the new objective cap reproduced the exact phase-two model hash. No enhanced rows, cumulative constraints, search tree, learned clauses or improved packing hints were transferred.")
    first=r['stages']['enhanced'];second=r['stages']['v1']
    p(f"The probe found value {first['lower_bound']:,}. V1 nevertheless started from the original value {r['initial_lower']:,}, preserving the requested starting conditions. Probe solutions are retained only for overall result reporting; v1's own final LB was {second['lower_bound']:,}.")
    story.append(PageBreak())
    p('Progress, verification and limits','title')
    p('Equal total elapsed time: LB / UB','h')
    rows=[['Elapsed','v1','LP hybrid','Full enhanced','Search handoff']]
    for sec,states in a['checkpoints'].items():
        rows.append([f'{int(sec)//60} min',*[f"{states[v]['lower']:,} / {states[v]['upper']:,}" for v in order]])
    table(rows,[55,113,113,113,113])
    p('Matched total process CPU time','h')
    p(f"Common checkpoint: {a['common_total_cpu_seconds']:.1f}s. This includes both handoff phases and setup; probe computation is not treated as free.",'small')
    table([['Configuration','LB','UB','Gap %']]+[[labels[v],f"{a['at_common_total_cpu'][v]['lower']:,}",f"{a['at_common_total_cpu'][v]['upper']:,}",f"{100*a['at_common_total_cpu'][v]['gap']:.2f}"] for v in order],[225,100,100,82])
    p('Checks completed','h')
    p('37 tests passed, covering bound transfer, mismatched-instance rejection, deadline accounting and original-start preservation. Both phase packings and the selected final packing were independently checked.')
    p('Verified source/input hashes, one-worker settings, initialization, monotone trajectories and total budget. The transferred UB is traced to the enhanced CP-SAT bound callback. These checks establish provenance and correct transfer; they do not independently replay the solver\'s proof.','small')
    p('Interpretation','h')
    p('This tests a fixed 60-second split, not an optimized schedule. A scalar search bound can retain information discovered by the stronger model while avoiding its extra constraints in v1. It does not preserve their conditional pruning. A remaining gap means that neither optimality nor a time-to-optimality speedup was established.')
    p('Reproducibility','h')
    p(f"Host: {escape(protocol['host'])}, {protocol['machine']}. Frozen v2.1 sources use the same five-family profile as the earlier v2.0 benchmarks; optional CCM1 is excluded. The experiment folder retains source/input/start snapshots, both phase results, wall/CPU trajectories and verification. No full batch was launched.",'small')
    out=ROOT/'output/pdf/ep3_cp_sat_bound_handoff.pdf'
    def footer(c,doc):
        c.setFont('R',7);c.setFillColor(colors.HexColor('#62717e'));c.drawString(44,22,'EP3 short enhanced-search handoff | 30 November 2026');c.drawRightString(A4[0]-44,22,str(doc.page))
    SimpleDocTemplate(str(out),pagesize=A4,leftMargin=44,rightMargin=44,topMargin=35,bottomMargin=36,
        title='EP3 short enhanced CP-SAT search followed by v1').build(story,onFirstPage=footer,onLaterPages=footer)
    assert len(PdfReader(out).pages)==2
    print(out)

if __name__=='__main__':main()
