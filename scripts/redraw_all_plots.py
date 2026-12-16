#!/usr/bin/env python3
"""Refresh existing plot bundles from saved data, recording coverage and failures.

Uses CPU only; never evaluates CLIP or launches an experiment. Run with --apply
for rendering; without it, only inventory the existing PNG/PDF files and bundles.
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import yaml

from overall_progress import OverallProgress

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = {
 'plot_single_spectrum.py': ('plot_single_spectrum.py','sample_config.yaml'),
 'plot_dataset_gallery.py': ('plot_dataset_gallery.py','gallery_config.yaml'),
 'plot_clip_rank_distribution.py': ('plot_clip_rank_distribution.py','rank_distribution_config.json'),
 '3_plot_tpt_ablations.py': ('3_plot_tpt_ablations.py','selection_fraction_plots_config.json'),
 '3_plot_tpt_selection_ablation.py': ('3_plot_tpt_ablations.py','selection_fraction_plots_config.json'),
 '3_plot_tpt_lr_steps_ablation.py': ('3_plot_tpt_lr_steps_ablation.py','lr_steps_plots_config.json'),
 '6_plot_tpt_lr_steps_ablation.py': ('3_plot_tpt_lr_steps_ablation.py','lr_steps_plots_config.json'),
 '4_plot_datawise_lr_tpt.py': ('4_plot_datawise_lr_tpt.py','datawise_lr_plots_config.json'),
 '7_plot_datawise_lr_tpt.py': ('4_plot_datawise_lr_tpt.py','datawise_lr_plots_config.json'),
 '5_plot_tpt_transition_stats.py': ('5_plot_tpt_transition_stats.py','transition_stats_plots_config.json'),
 '8_plot_tpt_transition_stats.py': ('5_plot_tpt_transition_stats.py','transition_stats_plots_config.json'),
 '6_plot_tpt_gradient_alignment.py': ('6_plot_tpt_gradient_alignment.py','plot_config.yaml'),
 '9_plot_tpt_gradient_alignment.py': ('6_plot_tpt_gradient_alignment.py','plot_config.yaml'),
 'plot_prompt_svd.py': ('8_plot_tpt_prompt_svd.py','plot_config.json'),
 '10_plot_tpt_directional_curvature.py': ('10_plot_tpt_directional_curvature.py','plot_config.yaml'),
 '13_plot_tpt_directional_curvature.py': ('10_plot_tpt_directional_curvature.py','plot_config.yaml'),
 '11_plot_tpt_em_path.py': ('11_plot_tpt_em_path.py','plot_config.yaml'),
 '14_plot_tpt_em_path.py': ('11_plot_tpt_em_path.py','plot_config.yaml'),
 'plot_delta_energy.py': ('12_plot_delta_energy_and_entropy.py','plot_config.json'),
 'plot_delta_energy_and_entropy.py': ('12_plot_delta_energy_and_entropy.py','plot_config.json'),
 'plot_loss_accuracy.py': ('13_plot_loss_accuracy.py','plot_config.json'),
 'plot_rank_correlation.py': ('14_plot_entropy_energy_rank_correlation.py','plot_config.yaml'),
 'plot_rank_correlation_summary.py': ('14_plot_rank_correlation_summary.py','plot_config.yaml'),
 'plot_correlation_matrix.py': ('14_plot_correlation_matrix.py','plot_config.yaml'),
 'plot_reference_correlations.py': ('14_plot_reference_correlations.py','plot_config.yaml'),
 'plot_energy_entropy_accuracy.py': ('15_plot_energy_entropy_accuracy.py','plot_config.yaml'),
}
LEGACY_COLORS = {
 '#BA6580':'#971B49','#A75B73':'#971B49','#C76B6B':'#971B49','#C74E52':'#971B49',
 '#5E887E':'#004E51','#4F7C65':'#004E51','#4F806B':'#004E51','#59A18A':'#004E51',
 '#5B7CA7':'#4C79A2','#4C78A8':'#4C79A2','#587FA3':'#4C79A2',
 '#C48755':'#BE8747','#B5823A':'#BE8747','#D08C3F':'#BE8747',
 '#75668A':'#80587E','#7A6B9A':'#80587E','#8F6AAE':'#80587E','#7D709D':'#80587E',
 '#C794A5':'#CC95A1','#8AA79F':'#7FB1B1','#C9CED3':'#9BBEC0','#AEB5BC':'#182024',
 '#3A3D42':'#283236','#303236':'#182024','#30343B':'#283236','#DADDE2':'#DCE3E5','#D8DCE2':'#DCE3E5',
 '#5C8FA3':'#02797C','#7F8956':'#BE8747','#8A6A58':'#80587E','#7C858D':'#9BBEC0',
}


def modernize(value, key=''):
 if isinstance(value,dict): return {k:modernize(v,k) for k,v in value.items()}
 if isinstance(value,list): return [modernize(v,key) for v in value]
 if isinstance(value,str):
  if value.upper() in LEGACY_COLORS:return LEGACY_COLORS[value.upper()]
  if key in {'marker','before_marker','after_marker'} and value in {'s','^','D','v'}:return 'o'
 if key=='transparent':return True
 if key=='face_alpha':return .52
 if key=='marker_face_alpha':return .30
 if key=='marker_edge_width':return 1.65
 if key in {'minor_alpha','minor_grid_alpha'}:return 0.
 return value


def identify(path):
 if path.name in SCRIPTS:return SCRIPTS[path.name]
 if path.name.startswith('accuracy_comparison__') and path.name.endswith('_plot.py'):
  return ('7_plot_ce_probe_tta.py',path.name.replace('_plot.py','_config.json'))
 return None


def discover(roots):
 jobs=[];seen=set()
 for root in roots:
  for script in sorted(root.rglob('*.py')):
   identified=identify(script)
   if not identified:continue
   bundle=script.parent
   if bundle in seen or not any(bundle.rglob('*.png')):continue
   source,config_name=identified
   config=bundle/config_name
   if not config.exists():
    choices=[bundle/'plot_config.yaml',bundle/'plot_config.json',config.with_suffix('.yaml')]
    config=next((p for p in choices if p.is_file()),config)
   seen.add(bundle)
   jobs.append({'bundle':str(bundle),'script':script.name,'source':source,'config':config.name})
 return jobs


def upgrade_legacy_script(source):
 """Retain a historical measurement schema while updating rendering only.

 This is used for saved selected-view experiments. It never relabels their
 measurements as original-view results or bypasses the current evaluators.
 """
 tree=ast.parse(source);lines=source.splitlines(keepends=True);offsets=[];offset=0
 for line in lines:offsets.append(offset);offset+=len(line)
 edits=[]
 for node in tree.body:
  if isinstance(node,(ast.Assign,ast.AnnAssign)):
   targets=node.targets if isinstance(node,ast.Assign) else [node.target]
   if any(isinstance(t,ast.Name) and t.id in {'DEFAULTS','DEFAULT_CONFIG'} for t in targets) and isinstance(node.value,ast.Dict):
    n=node.value;edits.append((offsets[n.lineno-1]+n.col_offset+1,offsets[n.lineno-1]+n.col_offset+1,
                             '"publication": dict(PUBLICATION_DEFAULTS), '))
  if isinstance(node,ast.FunctionDef) and node.name in {'load_config','load_plot_config'}:
   edits.append((offsets[node.lineno-1],offsets[node.lineno-1],'@publication_config\n'))
 for node in ast.walk(tree):
  if not isinstance(node,ast.Call) or not isinstance(node.func,ast.Attribute):continue
  func=node.func;start=offsets[func.lineno-1]+func.col_offset;end=offsets[func.end_lineno-1]+func.end_col_offset
  if func.attr=='savefig':
   owner=ast.get_source_segment(source,func.value);edits.append((start,end,'save_publication_figure'))
   arg=node.args[0];pos=offsets[arg.lineno-1]+arg.col_offset;edits.append((pos,pos,owner+', '))
   pos=offsets[node.end_lineno-1]+node.end_col_offset-1
   prefix='' if source[:pos].rstrip().endswith(',') else ','
   edits.append((pos,pos,prefix+' config=config'))
  elif isinstance(func.value,ast.Name) and func.value.id=='shutil' and func.attr in {'copy2','copyfile'}:
   edits.append((start,end,'copy_plot_asset'))
 for start,end,text in sorted(edits,reverse=True):source=source[:start]+text+source[end:]
 tree=ast.parse(source)
 first=next(n for n in tree.body if not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Constant)
            and isinstance(n.value.value,str)) and not(isinstance(n,ast.ImportFrom) and n.module=='__future__'))
 lines=source.splitlines(keepends=True)
 lines.insert(first.lineno-1,'# Historical measurement schema retained; only rendering was refreshed.\n'
              'from publication_style import (PUBLICATION_DEFAULTS, publication_config,\n'
              '                               save_publication_figure, copy_plot_asset)\n\n')
 source=''.join(lines)
 # Legacy plotters may normalize/re-export their input CSV while drawing.
 # Existing portable bundles must keep the saved input intact.
 tree=ast.parse(source);lines=source.splitlines(keepends=True)
 for node in sorted((n for n in ast.walk(tree) if isinstance(n,ast.With)
                     and 'csv.DictWriter' in ast.get_source_segment(source,n)),
                    key=lambda n:n.lineno,reverse=True):
  text=ast.get_source_segment(source,node)
  if 'distribution_data.csv' not in text and 'point_metrics.csv' not in text:continue
  owner='destination' if 'destination' in text else 'output_dir'
  filename='distribution_data.csv' if 'distribution_data.csv' in text else 'point_metrics.csv'
  indent=' '*node.col_offset
  lines[node.lineno-1:node.end_lineno]=[
   indent+f'if not (config_path.parent == {owner} and ({owner}/"{filename}").is_file()):\n'
  ]+['    '+line for line in lines[node.lineno-1:node.end_lineno]]
 return ''.join(lines).replace('alpha=0.72','alpha=0.52').replace('alpha=.72','alpha=0.52')


def hashes(paths):
 return {str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def redraw(job, audit_dir):
 start=time.monotonic();bundle=Path(job['bundle']);config=bundle/job['config']
 record={**job,'status':'failed'}
 try:
  # Archive the small editable inputs, not duplicate the experiment measurements.
  backup=Path(audit_dir)/'previous_inputs'/bundle.relative_to(ROOT)
  backup.mkdir(parents=True,exist_ok=True)
  for path in list(bundle.glob('*.py'))+list(bundle.glob('*config*.json'))+list(bundle.glob('*config*.yaml')):
   if not (backup/path.name).exists():shutil.copy2(path,backup/path.name)
  data=list(bundle.glob('*.csv'))+list(bundle.glob('*.jsonl'))
  before=hashes(data)
  record['data_sha256']=before
  data_times={str(p):(p.stat().st_atime_ns,p.stat().st_mtime_ns) for p in data}
  # A legacy script must never be able to destroy its only chart input.
  data_bytes={str(p):p.read_bytes() for p in data}
  pngs=[p for p in bundle.rglob('*.png') if 'assets' not in p.parts];pdfs=list(bundle.rglob('*.pdf'))
  image_before=hashes(pngs+pdfs)
  settings=modernize(yaml.safe_load(config.read_text()))
  from publication_style import PUBLICATION_DEFAULTS
  settings['publication']={**PUBLICATION_DEFAULTS,**settings.get('publication',{})}
  if job['source'] in {'7_plot_ce_probe_tta.py','13_plot_loss_accuracy.py'}:
   settings['publication']['best_star']=True
  # Align all custom green/red bar fills with loss_accuracy (#9BBEC0 / #971B49 @ 0.52).
  if job['source']=='3_plot_tpt_ablations.py':
   settings.setdefault('bar',{})['face_alpha']=0.52
   for s in settings.get('data',{}).get('series',[]):
    if isinstance(s,dict) and str(s.get('color','')).upper()=='#004E51':s['bar_color']='#9BBEC0'
  if job['source']=='3_plot_tpt_lr_steps_ablation.py':
   for s in settings.get('series',[]):
    if isinstance(s,dict) and str(s.get('color','')).upper()=='#004E51':s['bar_color']='#9BBEC0'
  if job['source']=='4_plot_datawise_lr_tpt.py':
   settings.setdefault('bars',{})['face_alpha']=0.52
   settings['colors']=['#9BBEC0' if str(c).upper()=='#004E51' else c for c in settings.get('colors',[])]
  if job['source']=='5_plot_tpt_transition_stats.py':
   settings.setdefault('bars',{})['face_alpha']=0.52
   for k in ('accuracy','loss','direction','rates'):
    if k in settings.get('colors',{}):
     settings['colors'][k]=['#9BBEC0' if str(c).upper()=='#004E51' else c for c in settings['colors'][k]]
  if job['source']=='6_plot_tpt_gradient_alignment.py':
   settings.setdefault('histogram',{})['bar_alpha']=0.52
   settings.setdefault('colors',{})['positive_bar']='#9BBEC0'
   settings.setdefault('colors',{})['negative_bar']='#971B49'
  if job['source']=='7_plot_ce_probe_tta.py':
   settings.setdefault('bars',{})['face_alpha']=0.52
   for m in settings.get('methods',[]):
    if isinstance(m,dict) and str(m.get('color','')).upper()=='#004E51':m['color']='#9BBEC0'
  if job['source'] in {'10_plot_tpt_directional_curvature.py','11_plot_tpt_em_path.py'}:
   settings.setdefault('colors',{})['positive']='#9BBEC0'
   settings.setdefault('colors',{})['negative']='#971B49'
  if job['source']=='12_plot_delta_energy_and_entropy.py':
   settings.setdefault('bars',{})['face_alpha']=0.52
   settings['bars']['colors']=['#9BBEC0','#4C79A2','#CC95A1','#80587E','#971B49']
  if job['source']=='13_plot_loss_accuracy.py':
   settings.setdefault('bars',{})['face_alpha']=0.52
   if 'colors' in settings.get('bars',{}):
    settings['bars']['colors']=['#9BBEC0' if str(c).upper()=='#004E51' else '#7FB1B1' if str(c).upper()=='#02797C' else c for c in settings['bars']['colors']]
   if isinstance(settings.get('combined'),dict) and 'colors' in settings['combined']:
    settings['combined']['colors']=['#9BBEC0' if str(c).upper()=='#004E51' else c for c in settings['combined']['colors']]
  if job['source']=='14_plot_entropy_energy_rank_correlation.py':
   settings['alpha']=0.52
   settings['color']='#971B49'
  if job['source']=='14_plot_rank_correlation_summary.py':
   settings.setdefault('bars',{})['face_alpha']=0.52
   settings['bars']['colors']=['#9BBEC0','#4C79A2','#CC95A1','#80587E','#971B49','#BE8747','#7FB1B1']
  if job['source']=='15_plot_energy_entropy_accuracy.py':
   settings.setdefault('bars',{})['face_alpha']=0.52
   settings.setdefault('colors',{})['entropy']='#9BBEC0'
   settings.setdefault('colors',{})['normalized_entropy']='#971B49'
  if config.suffix=='.json':config.write_text(json.dumps(settings,indent=2,ensure_ascii=False)+'\n')
  else:config.write_text(yaml.safe_dump(settings,sort_keys=False,allow_unicode=True))
  # Keep twin YAML/JSON snapshots consistent when the bundle has both.
  twin=config.with_suffix('.yaml' if config.suffix=='.json' else '.json')
  if twin.is_file():
   twin.write_text(yaml.safe_dump(settings,sort_keys=False,allow_unicode=True) if twin.suffix=='.yaml' else json.dumps(settings,indent=2,ensure_ascii=False)+'\n')
  if job.get('legacy_script'):
   (bundle/job['script']).write_text(upgrade_legacy_script(Path(job['legacy_script']).read_text()))
   record['measurement_schema']='historical; retained from the original standalone plotter'
  elif 'Historical measurement schema retained' not in (bundle/job['script']).read_text():
   shutil.copy2(ROOT/'scripts'/job['source'],bundle/job['script'])
  else:
   hist_src=(bundle/job['script']).read_text().replace('alpha=0.72','alpha=0.52').replace('alpha=.72','alpha=0.52')
   hist_src=hist_src.replace(
    'bar_colors = [color["C"] if right <= 0 else color["T"] for right in edges[1:]]',
    'bar_colors = [color.get("negative_bar", color["C"]) if right <= 0 else color.get("positive_bar", "#9BBEC0") for right in edges[1:]]'
   )
   (bundle/job['script']).write_text(hist_src)
   record['measurement_schema']='historical; retained from the original standalone plotter'
  shutil.copy2(ROOT/'scripts/publication_style.py',bundle/'publication_style.py')
  command=[sys.executable,str(bundle/job['script'])]
  if job['source'] in {'14_plot_entropy_energy_rank_correlation.py','14_plot_rank_correlation_summary.py','14_plot_correlation_matrix.py','14_plot_reference_correlations.py'}:
   command+=['--bundle',str(bundle)]
  else:command+=['--config',str(config)]
  env={**os.environ,'MPLBACKEND':'Agg','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'}
  result=subprocess.run(command,cwd='/tmp',env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
  log=Path(audit_dir)/'logs'/bundle.relative_to(ROOT)/'redraw.log'
  log.parent.mkdir(parents=True,exist_ok=True);log.write_text(result.stdout)
  record.update(returncode=result.returncode,log=str(log),original_png=len(pngs),original_pdf=len(pdfs))
  if result.returncode:raise RuntimeError(result.stdout[-3500:])
  after=hashes(data)
  changed=[p for p in before if before[p]!=after.get(p)]
  if changed:
   for p in changed:
    Path(p).write_bytes(data_bytes[p]);os.utime(p,ns=data_times[p])
   raise RuntimeError('Chart data changed during redraw; original bytes restored: '+repr(changed))
  for p in before:
   if Path(p).stat().st_mtime_ns!=data_times[p][1]:os.utime(p,ns=data_times[p])
  unchanged=[p for p,h in image_before.items() if Path(p).exists() and hashlib.sha256(Path(p).read_bytes()).hexdigest()==h]
  record.update(status='ok',data_sha256=before,unchanged_images=unchanged,
                rendered_png=len([p for p in bundle.rglob('*.png') if 'assets' not in p.parts]),rendered_pdf=len(list(bundle.rglob('*.pdf'))))
 except Exception as error:record['error']=str(error)
 record['seconds']=round(time.monotonic()-start,2)
 return record


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--roots',type=Path,nargs='+',default=[ROOT/'runs',ROOT/'smoke_test/outputs'])
 parser.add_argument('--apply',action='store_true')
 parser.add_argument('--jobs',type=int,default=6)
 parser.add_argument('--report-dir',type=Path)
 parser.add_argument('--limit',type=int)
 parser.add_argument('--match',default='')
 parser.add_argument('--retry-report',type=Path,help='Retry failed bundles from an earlier refresh report')
 args=parser.parse_args();roots=[p.resolve() for p in args.roots]
 jobs=[j for j in discover(roots) if args.match in j['bundle']]
 if args.retry_report:
  previous=json.loads(args.retry_report.read_text())
  jobs=[{k:r[k] for k in ('bundle','script','source','config')} for r in previous['results'] if r['status']!='ok']
  for job in jobs:
   config=Path(job['bundle'])/job['config']
   if not config.exists():
    job['config']=next((p.name for p in [config.with_suffix('.yaml'),config.parent/'plot_config.yaml',
                                        config.parent/'plot_config.json'] if p.is_file()),job['config'])
   if job['source'] in {'10_plot_tpt_directional_curvature.py','11_plot_tpt_em_path.py'}:
    original=args.retry_report.resolve().parent/'previous_inputs'/Path(job['bundle']).relative_to(ROOT)/job['script']
    if original.is_file() and 'from publication_style import' not in original.read_text():
     job['legacy_script']=str(original)
 if args.limit:jobs=jobs[:args.limit]
 inventory={str(p) for root in roots for ext in ('*.png','*.pdf','*.svg') for p in root.rglob(ext) if 'assets' not in p.parts}
 covered={str(p) for j in jobs for p in Path(j['bundle']).rglob('*') if p.suffix in {'.png','.pdf','.svg'}}
 report={'roots':list(map(str,roots)),'bundles':len(jobs),'existing_images':len(inventory),
         'uncovered_images':sorted(inventory-covered),'plan':jobs,'results':[]}
 if not args.apply:
  print(json.dumps(report,ensure_ascii=False,indent=2));return
 audit=(args.report_dir or ROOT/'smoke_test/outputs/plot_style_refresh'/datetime.now().strftime('run_%Y%m%d_%H%M%S')).resolve()
 audit.mkdir(parents=True,exist_ok=True)
 report_path=audit/'report.json'
 def save():report_path.write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
 save();print(f'Redrawing {len(jobs)} bundles; report: {report_path}',flush=True)
 with OverallProgress(len(jobs),desc='Overall redraw',unit='bundles') as overall:
  with ProcessPoolExecutor(max_workers=args.jobs) as pool:
   futures=[pool.submit(redraw,j,audit) for j in jobs]
   for future in as_completed(futures):
    result=future.result();report['results'].append(result);save()
    overall.write(f"[{len(report['results'])}/{len(jobs)}] {result['status']} {result['bundle']} ({result['seconds']}s)")
    overall.advance(1,ok=1 if result['status']=='ok' else 0,failed=0 if result['status']=='ok' else 1)
 print(f"Completed: {sum(r['status']=='ok' for r in report['results'])}/{len(jobs)} bundles",flush=True)
 if any(r['status']!='ok' for r in report['results']):raise SystemExit(1)


if __name__=='__main__':main()
