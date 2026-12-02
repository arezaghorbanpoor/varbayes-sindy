"""Compare LV and Lorenz fits under three derivative-data controls.

Use true rates on clean states, finite differences on clean states, and
finite differences on noisy states with measurement SD 0.05. Each
control uses unsmoothed states. Results are written to stdout as JSON.
"""

import argparse
import json

from varbayes_sindy.examples.ex_LV import run as run_lv
from varbayes_sindy.examples.ex_Lorenz import run as run_lorenz


LV_GUIDE = "auto"


def main():
    """Evaluate the selected systems and seeds, then print the metrics as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, help="optimization steps (defaults to each example's DEFAULT_STEPS)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 22, 33],
                        help="paired seeds shared by simulation and inference (default: %(default)s)")
    parser.add_argument("--system", choices=("lv", "lorenz"), help="run one system (default: both)")
    parser.add_argument("--coefficient-start", type=float, default=0.,
                        help="initial mean for LV coefficients in physical units (default: 0)")
    parser.add_argument("--collapsed-vi", action="store_true",
                        help="fit the scale posterior with coefficients integrated out")
    parser.add_argument("--draws", type=int, default=1000,
                        help="posterior coefficient draws per fit (default: %(default)s)")
    args = parser.parse_args()
    runners = {"lv": run_lv, "lorenz": run_lorenz}
    systems = [args.system] if args.system else runners
    results = []
    for name in systems:
        for noise, exact in ((0., True), (0., False), (.05, False)):
            for seed in args.seeds:
                options = {
                    "show_diagnostics": True, "smoothing_window": 0, "collapsed_vi": args.collapsed_vi,
                    "optimizer_options": {"vi_kwargs": {"num_samples": args.draws}},
                    "progress_every": 0,
                    "show_coefficient_distributions": False,
                    "show_posterior_trajectories": False,
                }
                if name == "lv":
                    options.update(
                        guide=LV_GUIDE,
                        posterior_reference=seed == 987 and (exact or noise == .05),
                        coefficient_start=args.coefficient_start,
                    )
                _, metrics, *_ = runners[name](seed, args.steps, noise, exact, **options)
                if name == "lv":
                    metrics["guide_option"] = LV_GUIDE
                results.append(metrics)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
