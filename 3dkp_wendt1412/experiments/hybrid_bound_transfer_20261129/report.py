"""Two-page report for the verified scalar-bound handoff experiment."""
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
    a=json.loads((HERE/'analysis.json').read_text());protocol=json.loads((HERE/'protocol.json').read_text())
    new=json.loads((HERE/'all_results.json').read_text())
    previous=json.loads(Path(protocol['previous_results']).read_text())
    assert a['passed']
    font=Path(reportlab.__file__).parent/'fonts'
    for name,f in [('R','Vera.ttf'),('B','VeraBd.ttf')]:pdfmetrics.registerFont(TTFont(name,str(font/f)))
    pdfmetrics.registerFontFamily('R',normal='R',bold='B',italic='R',boldItalic='B')
    styles={key:ParagraphStyle(key,fontName='B' if key in ('title','h') else 'R',fontSize=size,leading=lead,spaceAfter=gap,
                              textColor=colors.HexColor('#163e59') if key in ('title','h') else colors.black)
            for key,size,lead,gap in [('title',18,22,12),('h',11,15,7),('p',9,13,8),('small',8,11,7),('cell',8,11,0)]}
    story=[]
    def p(text,style='p'):story.append(Paragraph(text,styles[style]))
    def table(rows,widths):
        t=Table([[Paragraph(escape(str(c)).replace('\n','<br/>'),styles['cell']) for c in row] for row in rows],colWidths=widths,repeatRows=1,hAlign='LEFT')
        t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#cbdce5')),('VALIGN',(0,0),(-1,-1),'TOP'),
            ('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.HexColor('#eef3f5'),colors.white]),
            ('TOPPADDING',(0,0),(-1,-1),5),('BOTTOMPADDING',(0,0),(-1,-1),5)]))
        story.extend([t,Spacer(1,9)])
    p('Enhanced scalar bound, legacy CP-SAT','title')
    p('29 November 2026 | Six axis-aligned orientations | 1 worker | 3,600s total budget','small')
    p('What changed','h')
    p("The new <b>hybrid</b> variant builds the enhanced relaxation, obtains an exact rational upper-bound certificate, rounds down for integer profits, and passes only the resulting objective cap to the v1 geometric model. Extra enhanced rows and cumulative constraints do not enter CP-SAT. All setup and bound computation count toward the hour.")
    p('Final results','h')
    rows=[['Instance','Variant','LB','UB','Gap %','Setup s']]
    for pair in a['pairs']:
        name=pair['name']
        rs=[r for r in previous if r['name']==name]+[r for r in new if r['name']==name]
        for r in rs:
            prior=r in previous
            rows.append([name.removeprefix('ep3-'),r['variant']+(' *' if prior else ''),f"{r['lower_bound']:,}",f"{r['upper_bound']:,}",f"{100*r['gap']:.2f}",f"{r['stats']['setup_seconds']:.1f}"])
    table(rows,[115,93,85,85,62,67])
    p('* The 40/60-box v1 and enhanced rows reuse the preceding one-hour batch on the same host. New hybrid runs and the new 20-box v1 control overlap; the full-enhanced 20-box control ran afterward. All share the original saved starts and seed 0. Between-batch timing differences require model hashes and CPU-time checkpoints.','small')
    p('Did a stronger bound transfer?','h')
    for pair in a['pairs']:
        t=pair['transfer'];identity=pair['identical_cp_model'];name=pair['name'].removeprefix('ep3-')
        p(f"<b>{name}:</b> scalar cap {t['previous_upper']:,} to {t['transferred_upper']:,}; {t['discarded_extra_rows']:,} auxiliary rows discarded. "+
          ('No cap improvement: the resulting CP-SAT model hash is exactly identical to v1. This case gains no new search information from the handoff.' if identity else
           'The cap is tighter. CP-SAT retains exactly the v1 row count, with the stronger objective cap as the only model change.'))
    p('Scope','h')
    p(f"{a['validated_new_packings']} new final packings and {a['independent_exact_lp_certificates']} exact LP certificates were independently validated. All 29 pre-run tests passed, including 64 grid-enumeration comparisons and explicit scalar-only/model-identity checks. All 34 current tests also passed after the optional CCM1 addition. No full batch was launched.",'small')
    story.append(PageBreak())
    p('Search comparison and interpretation','title')
    p('Equal search CPU time, excluding setup','h')
    rows=[['Instance','Common CPU s','v1 LB / gap %','Hybrid LB / gap %']]
    for pair in a['pairs']:
        c=pair['comparisons']['cpu'];s=c['states']
        rows.append([pair['name'].removeprefix('ep3-'),f"{c['common_search_seconds']:.1f}",
                     *[f"{s[v]['lower']:,} / {100*s[v]['gap']:.2f}" for v in ('v1','hybrid')]])
    table(rows,[115,100,146,146])
    p('Each comparison uses the shorter observed search-CPU duration of the pair, reconstructed from saved events. It is a diagnostic slice, not a separately scheduled equal-CPU rerun. Setup, LP time limits and process scheduling can differ between batches.','small')
    p('Positive control: rotating 20-F-C-50','h')
    control=a['positive_control']
    rows=[['Total time','v1 LB / UB','Hybrid LB / UB','Enhanced LB / UB']]
    for sec,states in control['checkpoints'].items():
        rows.append([f'{int(sec)//60} min',*[f"{states[v]['lower']:,} / {states[v]['upper']:,}" for v in ('v1','hybrid','enhanced')]])
    table(rows,[66,147,147,147])
    old,new=control['final']['v1'],control['final']['hybrid']
    comparison='smaller' if new['gap']<old['gap'] else 'larger' if new['gap']>old['gap'] else 'equal'
    full=control['final']['enhanced']
    relative='smaller' if new['gap']<full['gap'] else 'larger' if new['gap']>full['gap'] else 'equal'
    p(f"Hybrid's final gap is {comparison} than v1 and {relative} than full enhanced. Status: v1 {old['status']}; hybrid {new['status']}; enhanced {full['status']}.")
    cpu=control['matched_search']['cpu']
    p(f"At the common {cpu['common_search_seconds']:.1f}s search-CPU checkpoint, gaps are "+', '.join(f"{v}: {100*cpu['states'][v]['gap']:.2f}%" for v in ('v1','hybrid','enhanced'))+'. Full enhanced ran in a later batch, so this CPU comparison is particularly relevant.','small')
    dominance=control['first_full_enhanced_dominance_of_final_hybrid']
    if dominance:
        p(f"Full enhanced first matched or exceeded hybrid's final LB and strictly improved its final interval after {dominance['elapsed']:.1f}s total ({dominance['process_cpu_seconds']:.1f}s process CPU). That comparison does not rely on its receiving more CPU over the full hour.",'small')
    p('What the test supports','h')
    p('Scalar handoff is a valid way to separate bound computation from geometric search. It can help only when the certificate improves the scalar cap already available to v1, or when another independent bound source supplies such a cap. It cannot reproduce all pruning from a system of enhanced inequalities: reducing those inequalities to one objective cap discards conditional information.')
    p('This experiment transfers the enhanced LP certificate used by the current integrated runner. Solving an auxiliary integer relaxation, or first running the full geometric model to obtain a stronger search bound, was not part of this handoff test.','small')
    p('On the two regression cases, unchanged scalar caps and identical CP-SAT model hashes mean that any runtime differences cannot be credited to a stronger transferred model. Bound computation adds setup cost. For cases with a genuinely tighter cap, the positive-control result is evidence for this seed/budget, not a universal best-of-both guarantee.')
    p('Reproducibility','h')
    p(f"Host: {escape(protocol['host'])}, {protocol['machine']}; local measurements. Sources, inputs and starts are frozen with hashes. These runs use bound-generator v2.0. The live module acquired optional CCM1 support (v2.1) during the runs; that family is outside this experiment and the default family tuple is unchanged. The experiment directory contains drivers, trajectories, auxiliary matrices and exact certificates. Entry point: packing_integrated.solve(..., variant='hybrid'). The full-batch policy remains unchanged.",'small')
    out=ROOT/'output/pdf/ep3_hybrid_bound_transfer.pdf'
    def footer(c,doc):
        c.setFont('R',7);c.setFillColor(colors.HexColor('#62717e'));c.drawString(44,22,'EP3 scalar-bound handoff experiment | 29 November 2026');c.drawRightString(A4[0]-44,22,str(doc.page))
    SimpleDocTemplate(str(out),pagesize=A4,leftMargin=44,rightMargin=44,topMargin=35,bottomMargin=36,
                      title='EP3 enhanced scalar bound with legacy CP-SAT').build(story,onFirstPage=footer,onLaterPages=footer)
    assert len(PdfReader(out).pages)==2
    print(out)

if __name__=='__main__':main()
