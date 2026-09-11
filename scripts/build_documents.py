#!/usr/bin/env python3
"""Build the anonymous main paper and separate supplement with companion-PDF links."""
from pathlib import Path
import argparse,hashlib,json,re,shutil,subprocess
ROOT=Path(__file__).resolve().parents[1];P=ROOT/'paper'

def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--only-cached',action='store_true');args=parser.parse_args()
 engine=shutil.which('tectonic')
 if not engine:raise SystemExit('Install Tectonic and place it on PATH.')
 # main.tex is the canonical main-paper source; main_paper is the companion-link job name.
 if (P/'main.tex').exists():shutil.copy2(P/'main.tex',P/'main_paper.tex')
 build=P/'document_build';src=build/'source';src.mkdir(parents=True,exist_ok=True);seen=set()
 def copy(p):
  if p in seen:return
  seen.add(p);q=src/p.relative_to(P);q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
  s=p.read_text()
  for f in re.findall(r'\\input\{([^}]+)\}',s):copy(P/(f+'.tex'))
  for f in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}',s):
   q=src/f;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(P/f,q)
 for name in ['main_paper','supplementary']:copy(P/(name+'.tex'))
 for p in P.iterdir():
  if p.is_file() and p.suffix in ['.bib','.sty','.bst','.cls']:shutil.copy2(p,src/p.name)
 owned=set()
 def collect(s):
  owned.update(re.findall(r'\\label\{([^}]+)\}',s))
  for f in re.findall(r'\\input\{([^}]+)\}',s):
   if not f.endswith('_references'):collect((src/(f+'.tex')).read_text())
 collect((src/'main_paper.tex').read_text())
 def export(name):
  lines=[]
  for line in (src/(name+'.aux')).read_text().splitlines():
   m=re.match(r'\\newlabel\{([^}]+)\}',line)
   if not m or ((name=='main_paper')!=(m.group(1) in owned)):continue
   assert line.endswith('{}}'),line
   lines.append(line[:-3]+'{'+name+'.pdf}}')
  (src/(name+'_references.tex')).write_text('\n'.join(lines)+'\n')
 previous=None
 for cycle in range(4):
  for name in ['main_paper','supplementary']:
   command=[engine,'-X','compile',name+'.tex','--keep-logs','--keep-intermediates']
   if args.only_cached:command.append('--only-cached')
   with (build/(name+f'-{cycle}.log')).open('w') as stream:subprocess.run(command,cwd=src,stdout=stream,stderr=subprocess.STDOUT,check=True)
   export(name)
  state={name:hashlib.sha256((src/(name+'.aux')).read_bytes()).hexdigest() for name in ['main_paper','supplementary']}
  if cycle>=1 and state==previous:break
  previous=state
 else:raise AssertionError('Cross-document labels did not stabilize.')
 report={}
 for name in ['main_paper','supplementary']:
  log=(src/(name+'.log')).read_text()
  assert not re.search(r'Overfull \\[hv]box|LaTeX Warning:.*undefined|Float too large|multiply defined',log),name+' has layout/reference warnings'
  if shutil.which('pdfinfo'):
   info=subprocess.check_output(['pdfinfo',str(src/(name+'.pdf'))],text=True)
   report[name]={'pages':int(re.search(r'Pages:\s+(\d+)',info).group(1))}
  if shutil.which('pdftotext'):
   text=subprocess.check_output(['pdftotext',str(src/(name+'.pdf')),'-'],text=True);assert '??' not in text
 m=re.search(r'\\newlabel\{sec:main-end\}\{\{[^{}]*\}\{(\d+)\}',(src/'main_paper.aux').read_text());assert m and int(m.group(1))<=9
 report['main_text_pages']=int(m.group(1));report['stable_cross_document_references']=True
 for name in ['main_paper','supplementary']:
  for suffix in ['.pdf','_references.tex']:shutil.copy2(src/(name+suffix),P/(name+suffix))
 shutil.copy2(P/'main_paper.pdf',P/'main.pdf')
 (build/'build_check.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
