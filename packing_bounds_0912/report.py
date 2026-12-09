"""Validated complete-run PDF and machine-readable comparison tables."""
from pathlib import Path
import sys,json,csv,hashlib,statistics,datetime
from xml.sax.saxutils import escape
R=Path(__file__).resolve().parent
sys.path.insert(0,str(R/'src'))
from packing_geometry import validate_packing,orientations
import reportlab
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4,landscape
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import SimpleDocTemplate,Paragraph,Spacer,Table,TableStyle,PageBreak
from pypdf import PdfReader
protocol=json.loads((R/'protocol.json').read_text());jobs=json.loads((R/'jobs.json').read_text());state=json.loads((R/'status.json').read_text())
assert state['state'] in ('complete','completed_with_failures')
for name,digest in protocol['source_hashes'].items():assert hashlib.sha256((R/name).read_bytes()).hexdigest()==digest,name
fixed=json.loads((R/'reference/fixed_results.json').read_text())['rows'];rot=json.loads((R/'reference/rotations_rows.json').read_text())
prior={(x['name'],False):x for x in fixed};prior.update({(x['name'],True):x for x in rot})
rows=[];checked=0;initials={}
for job in jobs:
 path=R/'runs'/(job['tag']+'.json')
 if not path.exists():continue
 x=json.loads(path.read_text());input_path=R/'inputs'/(x['name']+'.3kp');raw=list(csv.reader(input_path.open()))
 source=dict(container=list(map(int,raw[0][1:4])),allow_rotations=x['rotations'],items=[dict(dimensions=list(map(int,a[2:5])),profit=int(a[5]),copies=int(a[6])) for a in raw[1:] if a])
 payload=dict(container=source['container'],allow_rotations=source['allow_rotations'],items=[(tuple(e['dimensions']),e['profit']) for e in source['items'] if orientations(e['dimensions'],source['container'],source['allow_rotations']) for _ in range(e['copies'])])
 assert validate_packing(payload,x['result']['packing'])==x['lower_bound']
 assert validate_packing(payload,x['initial_packing'])==x['initial_lower']
 assert x['initial_lower']<=x['lower_bound']<=x['upper_bound']
 assert x['input_sha256']==hashlib.sha256(input_path.read_bytes()).hexdigest()
 assert x['validated'] and all(c['checked'] for c in x['certificates'])
 assert abs(x['gap_percent']-100*(x['upper_bound']-x['lower_bound'])/max(1,x['lower_bound']))<1e-8
 key=(x['name'],x['rotations']);ih=initials.setdefault(key,x['initial_hash']);assert ih==x['initial_hash']
 p=prior[key];assert x['lower_bound']<=p['upper_bound'] and p['lower_bound']<=x['upper_bound'],('Inconsistent current/historical bounds',key,x['model'])
 row={k:x[k] for k in ('name','boxes','model','rotations','status','lower_bound','upper_bound','gap_percent','wall_seconds','branches','conflicts','peak_rss_bytes','initial_lower','overrun_seconds')}
 row.update(prior_lower=p['lower_bound'],prior_upper=p['upper_bound'],prior_gap_percent=p['gap_percent'],prior_optimal=p['lower_bound']==p['upper_bound'],prior_source='Nov 30 rotations batch' if x['rotations'] else 'Nov 30 fixed consolidation',validated=True)
 rows.append(row);checked+=1
assert checked==state['completed']
consolidated=[]
for (name,rotation),old in sorted(prior.items()):
 if int(rotation) not in protocol['rotations']:continue
 candidates=[dict(source='November 30 saved results',lower=old['lower_bound'],upper=old['upper_bound'])]
 candidates += [dict(source=x['model']+' fresh run',lower=x['lower_bound'],upper=x['upper_bound']) for x in rows if x['name']==name and x['rotations']==rotation]
 lb=max(candidates,key=lambda x:x['lower']);ub=min(candidates,key=lambda x:x['upper']);assert lb['lower']<=ub['upper']
 consolidated.append(dict(name=name,rotations=rotation,lower_bound=lb['lower'],upper_bound=ub['upper'],packing_value_source=lb['source'],upper_bound_source=ub['source'],optimal=lb['lower']==ub['upper'],gap_percent=100*(ub['upper']-lb['lower'])/max(1,lb['lower'])))
(R/'consolidated_rows.json').write_text(json.dumps(consolidated,indent=2)+'\n')
consolidated_proven=sum(x['optimal'] for x in consolidated)
summary=[]
for rotation in map(bool,protocol['rotations']):
 for n in (20,40,60):
  old=[v for (name,ro),v in prior.items() if ro==rotation and int(name.split('-')[1])==n];assert len(old)==20
  for model in protocol['models']:
   cohort=[x for x in rows if (x['rotations'],x['boxes'],x['model'])==(rotation,n,model)]
   summary.append(dict(rotations=rotation,boxes=n,model=model,completed=len(cohort),expected=20,optimal=sum(x['lower_bound']==x['upper_bound'] for x in cohort),mean_gap_percent=statistics.mean(x['gap_percent'] for x in cohort) if cohort else None,median_gap_percent=statistics.median(x['gap_percent'] for x in cohort) if cohort else None,mean_seconds=statistics.mean(x['wall_seconds'] for x in cohort) if cohort else None,branches=sum(x['branches'] for x in cohort),prior_optimal=sum(x['lower_bound']==x['upper_bound'] for x in old),prior_mean_gap_percent=statistics.mean(x['gap_percent'] for x in old),better_packings=sum(x['lower_bound']>x['prior_lower'] for x in cohort),tighter_upper_bounds=sum(x['upper_bound']<x['prior_upper'] for x in cohort),new_proofs=sum(x['lower_bound']==x['upper_bound'] and not x['prior_optimal'] for x in cohort),not_reproved=sum(x['prior_optimal'] and x['lower_bound']!=x['upper_bound'] for x in cohort),worse_packings=sum(x['lower_bound']<x['prior_lower'] for x in cohort),looser_upper_bounds=sum(x['upper_bound']>x['prior_upper'] for x in cohort)))
(R/'report_rows.json').write_text(json.dumps(rows,indent=2)+'\n');(R/'report_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
with (R/'report_rows.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
NAVY,TEAL,GRAY,LIGHT=[colors.HexColor(c) for c in ('#17394d','#087666','#536772','#edf3f6')]
PAGE=landscape(A4);WIDTH=PAGE[0]-64
for name,file in [('Report','Vera.ttf'),('Report-Bold','VeraBd.ttf')]:pdfmetrics.registerFont(TTFont(name,str(Path(reportlab.__file__).parent/'fonts'/file)))
pdfmetrics.registerFontFamily('Report',normal='Report',bold='Report-Bold',italic='Report',boldItalic='Report-Bold')
styles={name:ParagraphStyle(name,fontName='Report-Bold' if name in ('label','title','section') else 'Report',fontSize=size,leading=leading,textColor=TEAL if name=='label' else NAVY,spaceAfter=after) for name,size,leading,after in [('label',8,10,5),('title',22,26,8),('sub',9,13,9),('body',9,13,8),('small',7.5,10,6),('section',12,16,6)]}
def p(text,style='body'):return Paragraph(text,styles[style])
def table(data,widths,fontsize=8,rowheight=23):
 t=Table(data,colWidths=widths,rowHeights=[31]+[rowheight]*(len(data)-1),repeatRows=1)
 t.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),NAVY),('TEXTCOLOR',(0,0),(-1,0),colors.white),('FONTNAME',(0,0),(-1,0),'Report-Bold'),('FONTNAME',(0,1),(-1,-1),'Report'),('FONTSIZE',(0,0),(-1,-1),fontsize),('LEADING',(0,0),(-1,-1),fontsize+2),('VALIGN',(0,0),(-1,-1),'MIDDLE'),('ALIGN',(1,0),(-1,-1),'RIGHT'),('LEFTPADDING',(0,0),(-1,-1),4),('RIGHTPADDING',(0,0),(-1,-1),4),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,LIGHT])]))
 return t
def footer(c,doc):
 c.saveState();c.setStrokeColor(colors.HexColor('#cfdae0'));c.line(32,29,PAGE[0]-32,29);c.setFillColor(GRAY);c.setFont('Report',7);c.drawString(32,17,'Bisorossus | EP3 current enhanced stack | 8 December 2026');c.drawRightString(PAGE[0]-32,17,str(doc.page));c.restoreState()
proven=sum(x['lower_bound']==x['upper_bound'] for x in rows)
distinct_proven=len({(x['name'],x['rotations']) for x in rows if x['lower_bound']==x['upper_bound']})
story=[p('BISOROSSUS BENCHMARK / UPDATED SUMMARY','label'),p('Egeblad-Pisinger: current Branch & Bound','title'),p(f"20-, 40- and 60-box instances | {checked}/{len(jobs)} completed runs | {distinct_proven} distinct instance/settings proved | One hour per run",'sub')]
head=['Mode','Boxes','Model','Done','Optimal','Mean gap','Nov 30\noptimal','Nov 30\nmean gap','Packings\n+ / -','Upper bounds\n+ / -','Proofs\n+ / -']
data=[head]
for s in summary:data.append(['Rotate' if s['rotations'] else 'Fixed',str(s['boxes']),s['model'].title(),f"{s['completed']}/20",str(s['optimal']),f"{s['mean_gap_percent']:.2f}%" if s['mean_gap_percent'] is not None else '-',str(s['prior_optimal']),f"{s['prior_mean_gap_percent']:.2f}%",f"{s['better_packings']} / {s['worse_packings']}",f"{s['tighter_upper_bounds']} / {s['looser_upper_bounds']}",f"{s['new_proofs']} / {s['not_reproved']}"])
widths=[55,40,87,46,54,76,76,83,83,83,WIDTH-783] if WIDTH>783 else [50,38,86,44,52,71,71,77,77,77,WIDTH-743]
# Proportional widths keep the full summary readable across configurations.
weights=[.07,.05,.115,.06,.07,.095,.095,.105,.1,.1,.04];widths=[WIDTH*x/sum(weights) for x in weights]
story += [table(data,widths,7.5,22),Spacer(1,10),p('Gap = 100(upper bound - best packing value)/best packing value. Means include zero-gap optima. + / - counts show better/worse packing values, tighter/looser upper bounds, and newly proved/not re-proved cases relative to November 30. A proof not repeated in a fresh run remains valid from the earlier work. Optimal counts in the table are per model; duplicate proofs are not distinct solved instances.','small'),p('The November 30 rotation reference is a one-hour integrated run on miniM4 using the original full stack. Fixed-orientation references consolidate different hosts, warm starts and longer continuations. Current runs are fresh starts on bisorossus. Value/gap comparisons are meaningful for matching orientation settings; runtime differences are not isolated algorithm speedups.','small')]
story.append(p(f'<b>Retaining earlier evidence:</b> Taking the best feasible value and tightest upper bound across these runs and the saved November 30 results gives <b>{consolidated_proven} certified optima out of {len(consolidated)} distinct instance/settings</b>. This consolidated count retains earlier proofs even when a fresh run does not repeat them; it is separate from the current-run counts and runtimes above. Source attribution is saved in consolidated_rows.json.','small'))
if state['failed']:story.append(p(f"<b>Incomplete evidence:</b> {len(state['failed'])} jobs failed. Failed jobs are omitted from current means and shown as missing in the detail tables; these are not solver timeouts.",'small'))
story += [PageBreak(),p('METHOD / VALIDATION / PROVENANCE','label'),p('What was run and checked','title'),p('Current implementation','section'),p('Integrated search uses shared orientation and exact geometry variables with the enhanced native bound stack, compact redundant rows and exact-certificate row support. Decomposed search uses the enhanced bound master, selection caching and the current validated geometric-oracle cascade. Its large-placement strategy is MIM coordinates; the optional two-axis bar oracle remains disabled because the preceding tests showed no additional 60-second proofs.'),p('Parallel execution','section'),p(f"AMD Ryzen Threadripper PRO 7965WX, 24 physical cores / 48 logical CPUs, 251 GiB RAM. Up to {protocol['max_concurrent']} independent one-worker jobs share a queue across all three sizes. Memory admission reserves 24 GiB and caps estimated active use at 200 GiB. Seed 0; one run per configuration. Native solver and BLAS thread counts are limited. Actual peak concurrency: {state['peak_concurrent']}."),p('Timing and initialization','section'),p('Each 3,600-second budget includes fresh deterministic greedy initialization, bound and model construction, presolve, search and in-search validation. Imports, compilation/loading, a tiny warmup and independent final checks are excluded. Both models receive identical initial packings for each instance/orientation pair. No saved incumbent or historical upper bound enters the search. Branch counts sum CP-SAT counters across solves; they are not unique tree nodes and should not be compared as equal-cost work units.'),p('Native compatibility','section'),p('The Linux highspy wheel hides its C API. A native shared HiGHS 1.16.0 library was built from the matching official source release; a recorded loader-only adapter selects it and checks the version. Its private library name avoids a collision with the HiGHS bundled inside OR-Tools. The native C++/GMP bound calculations are unchanged. The integer-interface ABI check remains enabled. Solver versions, source hashes and the adapter diff are archived.'),p('Verification','section'),p(f"Remote preflight passed {json.loads((R/'preflight_result.json').read_text())['tests']} regression methods, including independent exhaustive small-grid checks. Six short end-to-end pilot searches passed witness and exact rational root-certificate validation. This report independently rechecks {checked} final packings, {checked} starting packings, input/source hashes, objective arithmetic and agreement with historical intervals. CP-SAT upper-bound proofs are solver-trusted, not independently replayed."),p('Evidence','section'),p('protocol.json; source_snapshot.json; original_source_snapshot.json; linux_loader.patch; runtime.json; jobs.json; runs/; logs/; report_rows.csv; report_summary.json; validation.json. Historical sources are frozen under reference/. The 2009 paper values are not treated as current best-known solutions or as upper bounds for rotation-enabled packing.','small')]
page_checks=[]
for rotation in map(bool,protocol['rotations']):
 for n in (20,40,60):
  models=protocol['models'];names=sorted(name for name,ro in prior if ro==rotation and int(name.split('-')[1])==n)
  story += [PageBreak(),p('PER-INSTANCE RESULTS / '+('ROTATIONS ALLOWED' if rotation else 'FIXED ORIENTATIONS'),'label'),p(f'{n}-box instances: current results and November 30 reference','title')]
  header=['Instance','Nov 30\nbest','Nov 30\nUB']
  for model in models:header += [model.title()+'\nbest','Current\nUB','Gap','Seconds','Branches']
  data=[header];records=[]
  for name in names:
   old=prior[(name,rotation)];line=[name.removeprefix(f'ep3-{n}-'),f"{old['lower_bound']:,}",f"{old['upper_bound']:,}"]
   records.append([])
   for model in models:
    found=next((x for x in rows if (x['name'],x['rotations'],x['model'])==(name,rotation,model)),None);records[-1].append(found)
    if found:line += [f"{found['lower_bound']:,}",f"{found['upper_bound']:,}",f"{found['gap_percent']:.2f}%",f"{found['wall_seconds']:.1f}",f"{found['branches']:,}"]
    else:line += ['FAILED','-','-','-','-']
   data.append(line)
  base=[54,61,61];remaining=WIDTH-sum(base);each=remaining/len(models);w=base+sum(([each*.215,each*.215,each*.15,each*.15,each*.27] for model in models),[])
  t=table(data,w,7.0,18)
  for i,rs in enumerate(records,1):
   for j,x in enumerate(rs):
    if x and x['lower_bound']==x['upper_bound']:t.setStyle(TableStyle([('TEXTCOLOR',(3+j*5,i),(4+j*5,i),TEAL),('FONTNAME',(3+j*5,i),(4+j*5,i),'Report-Bold')]))
  story += [t,Spacer(1,9),p('Green best/UB pairs are proven optima. All other completed rows retain a valid feasible packing and an upper bound at termination. Seconds are measured end-to-end runtime, including any small deadline overrun. Branch counts aggregate all CP-SAT calls.','small'),p('Reference: '+('one-hour miniM4 integrated rotation batch, original full stack.' if rotation else 'consolidated fixed-orientation results from varied budgets, warm starts and hosts.')+' Comparison does not transfer historical incumbents or bounds into these fresh runs.','small')]
  page_checks.append((n,rotation,names,data))
OUT=R/'output/pdf';OUT.mkdir(parents=True,exist_ok=True);pdf=OUT/'egeblad_ep3_bisorossus_updated_summary_20261208.pdf'
SimpleDocTemplate(str(pdf),pagesize=PAGE,leftMargin=32,rightMargin=32,topMargin=26,bottomMargin=40,title='Egeblad-Pisinger EP3: updated Branch and Bound benchmark',author='3DKP benchmark').build(story,onFirstPage=footer,onLaterPages=footer)
reader=PdfReader(pdf);assert len(reader.pages)==2+len(page_checks),(len(reader.pages),2+len(page_checks))
for index,(n,rotation,names,data) in enumerate(page_checks,2):
 text=reader.pages[index].extract_text()
 for line in data[1:]:
  for value in line:assert value in text,(index,value)
validation=dict(completed_runs=checked,proven_run_results=proven,distinct_instance_settings_proven=distinct_proven,consolidated_certified_optima=consolidated_proven,final_packings_checked=checked,initial_packings_checked=checked,source_and_input_hashes_match=True,initial_packing_pairs_match=True,root_certificates_verified_during_workers=True,pdf_tables_match=True,pages=len(reader.pages),pdf_sha256=hashlib.sha256(pdf.read_bytes()).hexdigest(),report_source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),failures=state['failed'],visual_review='pending')
(R/'validation.json').write_text(json.dumps(validation,indent=2)+'\n')
print(pdf);print(json.dumps(validation,indent=2))
