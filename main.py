"""
Experiment runner for PINN Saddle Points research.

All results are saved to results/<experiment_name>/.

Usage:
    python main.py                      # Run all experiments
    python main.py --exp NAME           # Run one experiment by name
    python main.py --list               # List all experiments
    python main.py --skip-mep           # Skip expensive NEB/MEP experiments

Notes:
  - Each experiment runs in an isolated runpy namespace so global state does
    not leak between runs (random seeds, default dtypes, etc.).
  - matplotlib is forced to the non-interactive Agg backend; plt.show() and
    plt.savefig() are redirected to save_dir so no GUI windows open.
  - MEP experiments (mep_barriers, mode_connectivity) may each take several
    minutes due to the NEB optimisation loop.
"""

import os
import sys
import argparse
import runpy
import traceback

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
matplotlib.interactive(False)

import torch


REPO_DIR     = os.path.dirname(os.path.abspath(__file__))
RESULTS_ROOT = os.path.join(REPO_DIR, 'results')

# name -> (script_path_relative_to_REPO, description, expensive?)
EXPERIMENTS = {
    'poisson_critical_points':  ('experiments/poisson_critical_points.py',
                                 '1D Poisson: 15 critical points, Newton convergence, functional PCA',
                                 False),
    'poisson_2d':               ('experiments/poisson_2d.py',
                                 '2D unit-disk Poisson: two saddle points vs exact solution',
                                 False),
    'poisson_2d_rotation':      ('experiments/poisson_2d_rotation.py',
                                 '2D Poisson SO(2): |∇L| density over rotation orbit plane',
                                 False),
    'poisson_2d_epsilon_breaking': ('experiments/poisson_2d_epsilon_breaking.py',
                                    '2D Poisson SO(2): Hessian eigenvector landscapes n=1,2,3,4 in one figure',
                                    False),
    'poisson_2d_hessian_walk':  ('experiments/poisson_2d_hessian_walk.py',
                                 '2D Poisson SO(2): eigenvector rotation angle along Hessian walk',
                                 False),
    'poisson_2d_square_rotation': ('experiments/poisson_2d_square_rotation.py',
                                   '2D Poisson square [-1,1]²: |∇L| in (W1, W1·J) plane with ε source',
                                   False),
    'poisson_2d_bifurcation':   ('experiments/poisson_2d_bifurcation.py',
                                 '2D Poisson: SO(2) orbit breaks to saddle-node as ε·x source grows',
                                 False),
    'burgers_symmetry':         ('experiments/burgers_symmetry.py',
                                 'Burgers PINN: symmetry of critical points + symmetry breaking',
                                 False),
    'helmholtz_symmetry':       ('experiments/helmholtz_symmetry.py',
                                 'Helmholtz 2D: saddle-point pair from symmetry map Phi(x,y)=(-x,-y)',
                                 False),
    'bifurcation':              ('experiments/bifurcation.py',
                                 'Bifurcation continuation: branch splitting from symmetric source',
                                 False),
    'flat_direction':           ('experiments/flat_direction.py',
                                 'Flat directions: zero-type neuron + symmetric subspace invariance',
                                 False),
    'mep_barriers':             ('experiments/mep_barriers.py',
                                 'MEP barriers: flat-direction (zero) vs saddle-to-saddle',
                                 True),
    'mode_connectivity':        ('experiments/mode_connectivity.py',
                                 'Mode connectivity vs architecture width',
                                 True),
    'loss_landscape_3d':        ('experiments/loss_landscape_3d.py',
                                 '3D loss-landscape visualisation on separable double-well',
                                 False),
}


class _PltPatcher:
    """Redirect plt.show() / plt.savefig() to a named output directory."""

    def __init__(self, save_dir: str) -> None:
        self.save_dir = save_dir
        self._count = 0
        self._orig_show = None
        self._orig_savefig = None

    def __enter__(self):
        os.makedirs(self.save_dir, exist_ok=True)
        self._count = 0
        self._orig_show    = plt.show
        self._orig_savefig = plt.savefig
        patcher = self

        def patched_show(*args, **kwargs):
            patcher._count += 1
            fname = os.path.join(patcher.save_dir, f'fig_{patcher._count:02d}.png')
            patcher._orig_savefig(fname, dpi=150, bbox_inches='tight')
            plt.close('all')

        def patched_savefig(fname, *args, **kwargs):
            basename = os.path.basename(str(fname))
            dest = os.path.join(patcher.save_dir, basename)
            patcher._orig_savefig(dest, *args, **kwargs)
            plt.close('all')

        plt.show    = patched_show
        plt.savefig = patched_savefig
        return self

    def __exit__(self, *exc):
        plt.show    = self._orig_show
        plt.savefig = self._orig_savefig
        plt.close('all')


def run_experiment(name: str, skip_mep: bool = False) -> bool:
    if name not in EXPERIMENTS:
        print(f'  Unknown experiment: {name!r}')
        print('  Run with --list to see available experiments.')
        return False

    script_rel, desc, is_expensive = EXPERIMENTS[name]

    if is_expensive and skip_mep:
        print(f'  Skipping expensive experiment (--skip-mep): {name}')
        return True

    script_path = os.path.join(REPO_DIR, script_rel)
    if not os.path.exists(script_path):
        print(f'  Script not found: {script_path}')
        return False

    save_dir = os.path.join(RESULTS_ROOT, name)
    os.makedirs(save_dir, exist_ok=True)

    print(f'  {desc}')
    print(f'  Saving figures → {save_dir}')

    old_sys_path = sys.path[:]
    if REPO_DIR not in sys.path:
        sys.path.insert(0, REPO_DIR)

    orig_dtype = torch.get_default_dtype()

    with _PltPatcher(save_dir):
        try:
            runpy.run_path(
                script_path,
                run_name='__main__',
                init_globals={'__file__': script_path},
            )
            print(f'  Done.')
            return True
        except SystemExit:
            print(f'  Done.')
            return True
        except KeyboardInterrupt:
            print(f'  Interrupted.')
            raise
        except Exception:
            print(f'  Failed:')
            traceback.print_exc()
            return False
        finally:
            sys.path = old_sys_path
            torch.set_default_dtype(orig_dtype)


def list_experiments() -> None:
    print('Available experiments:\n')
    max_len = max(len(n) for n in EXPERIMENTS)
    for name, (_, desc, expensive) in EXPERIMENTS.items():
        tag = '  [slow]' if expensive else ''
        print(f'  {name:<{max_len}}  {desc}{tag}')
    print('\n[slow] experiments use the NEB algorithm and may take several minutes each.')


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Run PINN saddle-point experiments and save results to results/.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('--exp',      metavar='NAME', help='Run one specific experiment')
    parser.add_argument('--list',     action='store_true', help='List experiments and exit')
    parser.add_argument('--skip-mep', action='store_true',
                        help='Skip expensive MEP/NEB experiments')
    args = parser.parse_args()

    if args.list:
        list_experiments()
        return

    os.makedirs(RESULTS_ROOT, exist_ok=True)

    if args.exp:
        ok = run_experiment(args.exp, skip_mep=args.skip_mep)
        sys.exit(0 if ok else 1)

    names   = list(EXPERIMENTS.keys())
    passed  = []
    failed  = []
    skipped = []

    for i, name in enumerate(names, 1):
        _, _, is_expensive = EXPERIMENTS[name]
        if is_expensive and args.skip_mep:
            skipped.append(name)
            print(f'[{i:02d}/{len(names)}] SKIP  {name}')
            continue

        print(f'\n[{i:02d}/{len(names)}] {name}')
        ok = run_experiment(name, skip_mep=args.skip_mep)
        (passed if ok else failed).append(name)

    print('\n' + '=' * 60)
    print(f'Results saved to: {RESULTS_ROOT}')
    print(f'Passed : {len(passed)}')
    print(f'Failed : {len(failed)}')
    if failed:
        for n in failed:
            print(f'  ✗ {n}')
    if skipped:
        print(f'Skipped: {len(skipped)}')
        for n in skipped:
            print(f'  ~ {n}')


if __name__ == '__main__':
    main()
