#!/usr/bin/env python3
"""Check the distributed anonymous release against its SHA-256 manifest."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parents[1]
def main():
 manifest=json.loads((ROOT/'release_manifest.json').read_text());bad=[]
 for name,digest in manifest['files'].items():
  p=ROOT/name
  if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=digest:bad.append(name)
 if bad:raise SystemExit('Missing or modified release files: '+', '.join(bad))
 print('PASS:',len(manifest['files']),'distributed files match the release manifest.')
if __name__=='__main__':main()
