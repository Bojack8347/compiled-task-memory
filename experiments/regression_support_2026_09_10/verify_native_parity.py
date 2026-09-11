"""CPU recomputation of parity from saved arrays, independent of the adapter."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.special import logsumexp
BASE = Path(__file__).resolve().parents[2] / 'results/review_revision/regression_support/smoke'
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
meta = json.loads((BASE/'native_parity.json').read_text())
protocol = json.loads((BASE/'protocol.json').read_text())
assert meta['array_sha256'] == sha(BASE/'native_parity.npz')
assert meta['protocol_sha256'] == sha(BASE/'protocol.json') and meta['production_precision'] == 'fp32'
with np.load(BASE/'native_parity.npz',allow_pickle=False) as archive: z=dict(archive)
centers=-10 + (np.arange(2048,dtype=np.float64)+.5)*20/2048
records=[]
for row in meta['contexts']:
 k=row['context_rows']; native=z[f'k{k}_native_logits'].astype(np.float64); adapted=z[f'k{k}_adapter_logits'].astype(np.float64)
 nlp=z[f'k{k}_native_lp'].astype(np.float64); alp=z[f'k{k}_adapter_lp'].astype(np.float64); blp=z[f'k{k}_bf16_lp'].astype(np.float64)
 for lp, logits in [(nlp,native),(alp,adapted)]:
  assert np.max(np.abs(lp-(logits-logsumexp(logits,axis=1,keepdims=True))))<2e-5
 for lp in [nlp,alp,blp]: assert np.max(np.abs(logsumexp(lp,axis=1)))<2e-5
 stats={'context_rows':k,'fp32_logits':float(np.max(np.abs(native-adapted))),
        'fp32_log_probabilities':float(np.max(np.abs(nlp-alp))),
        'fp32_standardized_prediction':float(np.max(np.abs(np.exp(nlp)@centers-np.exp(alp)@centers))),
        'fp32_total_variation':float(np.max(np.sum(np.abs(np.exp(nlp)-np.exp(alp)),axis=1)/2)),
        'bf16_standardized_prediction':float(np.max(np.abs(np.exp(nlp)@centers-np.exp(blp)@centers))),
        'bf16_total_variation':float(np.max(np.sum(np.abs(np.exp(nlp)-np.exp(blp)),axis=1)/2))}
 for name,value in stats.items():
  assert abs(value-row[name])<2e-6,(name,value,row[name])
  if name.startswith('fp32_'): assert value<=protocol['native_tolerances'][name]
 eligible=all(stats[name]<=protocol['native_tolerances'][name] for name in ['bf16_standardized_prediction','bf16_total_variation'])
 assert eligible==row['bf16_eligible']
 stats['bf16_eligible']=eligible; records.append(stats)
wrapper_error=float(np.max(np.abs(z['wrapper_native_prediction'].astype(np.float64)-z['wrapper_adapter_prediction'].astype(np.float64)))/float(np.asarray(z['wrapper_target_scale']).item()))
assert abs(wrapper_error-meta['wrapper_prediction_divided_by_context_scale'])<1e-12
assert wrapper_error<=protocol['native_tolerances']['wrapper_prediction_divided_by_context_scale']
assert meta['bf16_eligible']==all(r['bf16_eligible'] for r in records)
result={'passed':True,'production_precision':'fp32','contexts':records,'wrapper_scaled_error':wrapper_error,
        'bf16_eligible':meta['bf16_eligible'],'parity_array_sha256':sha(BASE/'native_parity.npz'),
        'auditor_sha256':sha(__file__),'protocol_sha256':sha(BASE/'protocol.json')}
(BASE/'native_parity_cpu_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
