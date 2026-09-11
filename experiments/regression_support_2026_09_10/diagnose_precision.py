"""Numerical diagnosis only; synthetic native-parity cases, no task outcomes."""
from pathlib import Path
import json
import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from regression_runtime import RegressionRuntime, BASE, save, dump
from tabdpt.utils import normalize_data, pad_x

def hybrid_logits(runtime, ctx, labels, query):
    m = runtime.model; pos = len(ctx) + runtime.n_think
    src = torch.cat([m.thinking_embed.unsqueeze(1), ctx.unsqueeze(1), query.unsqueeze(1)])
    with torch.autocast('cuda', dtype=torch.bfloat16), sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        for i, layer in enumerate(m.transformer_encoder):
            emb = m.y_encoders[i](labels.view(-1, 1, 1))
            emb = torch.cat([emb.new_zeros(runtime.n_think, 1, emb.shape[-1]), emb])
            src = src + layer(src, emb, pos)
    return m.head(src[pos:].float()).squeeze(1)[:, m.n_out:].float()

torch.set_num_threads(10); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
runtime = RegressionRuntime(); results = []; evidence = {}
for k in [128, 512]:
    rng = np.random.default_rng(20270910 + k); raw = rng.normal(size=(k + 32, 20)).astype(np.float32)
    raw[:, 18] = 1.; raw[::17, 19] = np.nan
    target = (100000. + 50. * (2 * raw[:k, 0] - raw[:k, 1] + .1 * rng.normal(size=k))).astype(np.float32)
    x = pad_x(torch.from_numpy(raw).cuda(), 128); y, _, _ = normalize_data(torch.from_numpy(target).cuda(), return_mean_std=True)
    with torch.no_grad():
        native = runtime.model(x[None], y[None], torch.tensor([20], device='cuda')).squeeze(1)[:, 16:].float()
        tokens = runtime.encode(runtime.latent.model_preprocess(x, k))
        alternatives = {'fp32': runtime.forward(tokens[:k], y, tokens[k:], precision='fp32', logits=True),
                        'bf16_all': runtime.forward(tokens[:k], y, tokens[k:], logits=True, precision='bf16_flash'),
                        'bf16_transformer_fp32_head': hybrid_logits(runtime, tokens[:k], y, tokens[k:])}
        reference = native.log_softmax(-1)
        for mode, logits in alternatives.items():
            lp = logits.log_softmax(-1)
            row = {'context': k, 'mode': mode, 'max_logits_error': float((native - logits).abs().max()),
                   'max_logprob_error': float((reference - lp).abs().max()),
                   'max_standardized_prediction_error': float((runtime.expectation(reference) - runtime.expectation(lp)).abs().max()),
                   'max_total_variation': float(.5 * (reference.exp() - lp.exp()).abs().sum(1).max())}
            results.append(row); evidence[f'k{k}_{mode}_lp'] = lp.cpu().numpy(); print(json.dumps(row), flush=True)
        evidence[f'k{k}_native_lp'] = reference.cpu().numpy()
save(BASE/'precision_diagnostic.npz', **evidence); dump(BASE/'precision_diagnostic.json', {'synthetic_only':True,'results':results})
