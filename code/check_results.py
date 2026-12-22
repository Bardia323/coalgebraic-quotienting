"""Validate reported aggregates and typeset the two benchmark tables from stored runs."""
import argparse
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def load(name):
    return json.loads((ROOT / 'out' / (name + '.json')).read_text())


def check(test, message):
    if not test:
        raise ValueError(message)


def validate_h3():
    data = load('minimax_h3_v3_results')
    layers = data['layers']
    check([r['layer'] for r in layers] == list(range(50)), 'H3 indices')
    target = data['max_rel_L2_budget']
    check(target == .075, 'H3 target')
    for r in layers:
        lo, hi, chosen = 0, 4, None
        while lo <= hi:
            mid = (lo + hi) // 2
            k = 10240 + 1024 * mid
            if r['probes'][str(k)] <= target or k == 14336:
                hi, chosen = mid - 1, k
            else:
                lo = mid + 1
        check(chosen == r['K'] and r['probes'][str(chosen)] == r['rel_L2'], str(r))
    check(round(mean(r['K'] for r in layers), 1) == data['average_K'], 'H3 mean')
    check([r['layer'] for r in layers if r['rel_L2'] > target] == list(range(32, 49)), 'H3 fallback')
    check(max(r['rel_L2'] for r in layers) == .2627, 'H3 maximum')
    t = data['benchmark_12step_9x16_124f']
    check(round(t['teacher_sageattn_s_per_it']/t['v3_adaptive_sageattn_s_per_it'], 2) == 1.43, 'H3 timing')


def rows():
    q = load('qwen3_4b_sota_benchmark')
    labels = {'teacher': 'Teacher', 'wanda_struct': 'Structured Wanda', 'flap': 'FLAP variant',
              'whitened_svd': 'Whitened SVD', 'local_ot': 'Local refit', 'self_healing': 'Student refit'}
    check(q['evaluation'] == dict(wikitext2_test_seqlen=2048, wikitext2_test_chunks=145,
                                  n_per_task=250) and q['calibration']['tokens'] == 65536, '4B protocol')
    for name, run in q['runs'].items():
        z = run['zero_shot']
        scores = [z[k] for k in ('piqa','hellaswag','winogrande','arc_easy','arc_challenge','boolq')]
        check(round(mean(scores), 2) == z['avg_6task'], name)
        if name in ('wanda_struct_25', 'wanda_struct_50'):
            yield r'\midrule'
        yield ' & '.join([labels[run.get('method','teacher')], str(run.get('K',9728)),
                          f"{run['wikitext2_ppl']:.3f}", *[f'{s:.1f}' for s in scores],
                          f"{z['avg_6task']:.2f}"]) + r' \\'
    yield r'\bottomrule\end{tabular}}\end{table}'
    yield r"""\begin{table}[htbp]\centering\small
\caption{Separate fidelity probes. Each pair gives cosine similarity and relative error. Speed is the local refit forward-step ratio for synthetic DiT timing inputs.}
\label{tab:probes}
\resizebox{\textwidth}{!}{\begin{tabular}{lcccc}
\toprule Model & Magnitude & Local refit & Student refit & Step speedup \\
\midrule"""
    for label, filename in [('Qwen3-VL-32B','qwen3_vl_32b_results'),
                            ('Flux 2 Klein','flux2_klein_4b_results'), ('SeedVR2','seedvr2_3b_results')]:
        data = load(filename)
        cells = [label]
        speed = '---'
        for method in ('magnitude','local_ot','self_healing'):
            r = data['runs'][method]
            if 'heldout_final_cos' in r:
                cos, err = r['heldout_final_cos'], r['heldout_final_rel_l2']
                check(len(r['layer_rel_l2']) == 50 and round(mean(r['layer_rel_l2']),5)
                      == r['mean_layer_rel_l2'], method)
            else:
                if 'eval' in r:
                    cos, err = r['eval']['mean_vel_cos'], r['eval']['mean_vel_rel_l2']
                    key = 'ms_per_step_1024'
                else:
                    cos, err = r['heldout_cos'], r['heldout_rel_l2']
                    key = 'ms_per_step'
                ratio = data['teacher']['throughput'][key] / r['throughput'][key]
                check(abs(ratio-r['speedup_vs_teacher']) < .0006, label + method)
                if method == 'local_ot':
                    speed = f'{ratio:.2f}' + r'$\times$'
            cells.append(f'{cos:.5f} / {err:.5f}')
        yield ' & '.join([*cells, speed]) + r' \\'
    yield r'\bottomrule\end{tabular}}\end{table}'


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--write', action='store_true', help='Refresh the LaTeX tables')
    args = parser.parse_args()
    validate_h3()
    g = load('qwen35_27b_gguf_results')
    check(len(g['per_layer']) == g['summary']['layers_evaluated'] == 14, 'GGUF sample')
    for method in ('mag','ot_galerkin'):
        check(round(mean(x[method+'_rel_l2'] for x in g['per_layer'].values()),5)
              == g['summary'][method+'_mean_rel_l2'], method)
    tables = r"""\begin{table}[htbp]\centering\small
\caption{Qwen3-4B. Lower perplexity (PPL) and higher accuracy (\%) are better. For SVD, $K$ sets a rank budget only.}
\label{tab:qwen}
\resizebox{\textwidth}{!}{\begin{tabular}{lrrrrrrrrr}
\toprule Method & $K$ & PPL & PIQA & HellaSwag & WinoGrande & ARC-E & ARC-C & BoolQ & Mean \\
\midrule
""" + '\n'.join(rows()) + '\n'
    path = ROOT / 'paper' / 'results.tex'
    if args.write:
        path.write_text(tables)
    check(path.read_text() == tables, 'Tables out of date')
    print('Trace checks passed and tables match.')
