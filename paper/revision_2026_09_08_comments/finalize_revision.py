"""Snapshot and verify the completed four-comment revision after its final build."""
from pathlib import Path
import hashlib
import json
import re
import shutil
import subprocess
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / 'paper'
HERE = Path(__file__).resolve().parent
RUN = ROOT / 'results/review_revision/smoothing_schedule/815bc0dfe2a7989b'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    complete = json.loads((RUN/'completion.json').read_text())
    independent = json.loads((HERE/'smoothing_independent_audit.json').read_text())
    serving = json.loads((HERE/'root_union_serving/independent_audit.json').read_text())
    assert complete['complete'] and complete['rows'] == 1575
    assert independent['passed'] and independent['rows'] == 1575
    assert complete['results_sha256'] == independent['results_sha256'] == sha(RUN/'results.csv')
    assert serving['passed']

    # Follow the actual TeX input graph, not every historical source in paper/.
    source_paths = set()
    def visit(path):
        if path in source_paths:
            return
        assert path.exists(), path
        source_paths.add(path)
        content = path.read_text()
        for name in re.findall(r'\\input\{([^}]+)\}', content):
            visit(PAPER/(name if name.endswith('.tex') else name+'.tex'))
        for names in re.findall(r'\\bibliography\{([^}]+)\}', content):
            for name in names.split(','):
                source_paths.add(PAPER/(name+'.bib'))
        for name in re.findall(r'\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}', content):
            source_paths.add(PAPER/name)
    visit(PAPER/'main.tex')
    source_paths.add(PAPER/'iclr2027_conference.sty')
    assert PAPER/'smoothing_schedule_results.tex' in source_paths
    assert PAPER/'root_union_tradeoff_results.tex' in source_paths
    before = json.loads((HERE/'before_manifest.json').read_text())
    unchanged = ['paper/iclr2027_conference.sty', 'paper/references.bib', 'paper/bib_additions.bib',
                 'paper/figures/revision_objective.pdf', 'paper/figures/main_deployment_trajectory.pdf']
    for name in unchanged:
        original = next(item for item in before['files'] if item['source'] == name)
        assert sha(ROOT/name) == original['sha256'], name

    aux = (PAPER/'main.aux').read_text()
    main_end = re.search(r'\\newlabel\{sec:main-end\}\{\{[^}]*\}\{(\d+)\}', aux)
    assert main_end and int(main_end.group(1)) <= 9, 'Main scientific text exceeds nine pages'
    for label in ['tab:matched', 'tab:clean', 'tab:teacher-control', 'tab:deployment-quality',
                  'tab:root-union-tradeoff', 'fig:objective', 'fig:trajectory']:
        found = re.search(r'\\newlabel\{'+re.escape(label)+r'\}\{\{[^}]*\}\{(\d+)\}', aux)
        assert found and int(found.group(1)) <= 9, label
    labels = re.findall(r'\\newlabel\{([^}]+)\}', aux)
    assert len(labels) == len(set(labels)), 'Duplicate LaTeX labels'
    log = (PAPER/'main.log').read_text()
    assert not re.search(r'Overfull \\[hv]box|(?:Reference|Citation).*undefined|multiply defined', log)
    info = subprocess.check_output(['pdfinfo', str(PAPER/'main.pdf')], text=True)
    pages = int(re.search(r'^Pages:\s+(\d+)', info, re.M).group(1))
    pdf_text = subprocess.check_output(['pdftotext', '-layout', str(PAPER/'main.pdf'), '-'], text=True)
    (HERE/'final_main.txt').write_text(pdf_text)

    expected_ledgers = {
        'deployment_combined': '30da7997ef639c33e47108165d32408a15692db5eee5019c217d68caadd18ce6',
        'deployment_natural_groups': 'c0e1d186fca13349a7bbdd7ebf2b2f904c6fcd402092fd5f59b85c8f39130a22',
        'deployment_large_table': '2e3f65b0a21284d23de0de451f369a669e2c246c10d37f601c87209a64760e88',
    }
    for name, digest in expected_ledgers.items():
        assert sha(ROOT/'results/review_revision'/name/'deployment_raw.csv') == digest, name
    source_paths.update([PAPER/'main.pdf', PAPER/'main.log', PAPER/'main.aux'])
    final = HERE/'final'
    final.mkdir(exist_ok=True)
    manifest = []
    for path in sorted(source_paths):
        relative = path.relative_to(PAPER)
        copy = final/relative
        copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, copy)
        manifest.append({'source': str(path.relative_to(ROOT)), 'archive': str(copy.relative_to(ROOT)),
                         'sha256': sha(path)})
    checks = {
        'generated_utc': datetime.now(timezone.utc).isoformat(), 'complete': True,
        'main_scientific_end_page': int(main_end.group(1)), 'total_pdf_pages': pages,
        'new_smoothing_fits': independent['rows'], 'new_smoothing_metrics_checked': independent['metrics_checked'],
        'smoothing_protocol': RUN.name, 'smoothing_results_sha256': independent['results_sha256'],
        'smoothing_independent_audit_sha256': sha(HERE/'smoothing_independent_audit.json'),
        'root_union_independent_audit_sha256': sha(HERE/'root_union_serving/independent_audit.json'),
        'original_deployment_ledger_hashes': expected_ledgers,
        'unchanged_style_bibliography_figures': unchanged,
        'source_and_pdf_snapshot': manifest,
    }
    (HERE/'final_manifest.json').write_text(json.dumps(checks, indent=2)+'\n')
    print(json.dumps({key: value for key, value in checks.items() if key != 'source_and_pdf_snapshot'}, indent=2))


if __name__ == '__main__':
    main()
