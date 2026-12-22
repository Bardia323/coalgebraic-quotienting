"""Small CPU regression test for the primal and dual SwiGLU routines."""
import ast
import math
from pathlib import Path

import torch
from torch.nn import functional as F


def load_fit(model, name):
    # Load just these two definitions, avoiding model weights and ComfyUI imports.
    path = Path(__file__).with_name(f"coalgebraic_quotient_{model}.py")
    tree = ast.parse(path.read_text())
    tree.body = [node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.name in (name, "weighted_spherical_kmeans_gpu")]
    env = dict(torch=torch, math=math, F=F)
    exec(compile(tree, str(path), "exec"), env)
    return env[name]


def features(x, gate, up):
    return F.silu(x @ gate.T) * (x @ up.T)


def test_fit(model, fit):
    torch.manual_seed(712)
    n, d, k = 17, 6, 10
    gate, up = torch.randn(2, n, d)
    out = torch.randn(d, n)
    for b in (7, 23):
        x = torch.randn(b, d)
        z = x + 0.3 * torch.randn_like(x)
        y = features(x, gate, up) @ out.T
        for method, design in [('local_ot', x), ('self_healing', z)]:
            g, u, w, error = fit(gate, up, out, x, z, y, k, method)
            a = features(design, g, u).double().T
            lam = 1e-3 * (a.square().sum() / k).clamp_min(1e-12)
            # Independent augmented least squares via QR, no Gram product.
            lhs = torch.cat([a.T, lam.sqrt() * torch.eye(k, dtype=a.dtype)])
            rhs = torch.cat([y.double(), y.new_zeros(k, d)])
            ref = torch.linalg.lstsq(lhs, rhs, driver='gels').solution.T
            discrepancy = (ref - w).norm() / ref.norm()
            if not discrepancy < 5e-4:
                raise AssertionError((model, b, method, discrepancy))
            actual = (features(z, g, u) @ w.T - y).norm() / y.norm()
            torch.testing.assert_close(actual, actual.new_tensor(error))
            print(model, method, b, 'relative weight discrepancy', f'{discrepancy:.3g}')


if __name__ == '__main__':
    torch.set_num_threads(1)
    for model in ['flux2', 'seedvr2', 'qwen3vl_32b']:
        fn = 'quotient_swiglu_32b' if model == 'qwen3vl_32b' else 'quotient_swiglu'
        test_fit(model, load_fit(model, fn))
