"""Repeat prior, guide, and smoothing comparisons on controlled synthetic data."""
import argparse
from importlib import import_module
from itertools import product
import json
from pathlib import Path

SYSTEMS = ("LV", "Lorenz", "VDPo", "DDo", "DNP", "FN")
FAMILIES = ("StudentT", "Horseshoe", "Laplace", "SpikeSlab")
PRIOR_OPTIONS = {"StudentT": {"student_t_df": 2., "student_t_scale": .1},
                 "Horseshoe": {"sparsity_coef_tau0": .01, "slab_shape_nu": 4., "slab_shape_s": 2.},
                 "Laplace": {"laplace_scale": .1},
                 "SpikeSlab": {"p_slab": .1, "slab_df": 2., "slab_scale": .1, "spike_scale": 1e-5}}
GUIDES = ("custom", "AutoNormal", "AutoMultivariateNormal", "AutoLowRankMultivariateNormal", "AutoDelta")
CUTOFFS = {"FN": .025, "DDo": .05}


def default_table():
    """Render a Markdown table from the examples' command-line defaults."""
    lines = ["| Example | Steps | State noise SD | Smoothing window | CLI prior | Score end | Plot end |",
             "|---|---:|---:|---:|---|---:|---:|"]
    for name in SYSTEMS:
        mod = import_module("varbayes_sindy.examples.ex_"+name)
        lines.append(f"| {name} | {mod.DEFAULT_STEPS} | {mod.DEFAULT_NOISE:g} | "
                     f"{getattr(mod,'SMOOTHING_WINDOW',0)} | {mod.DEFAULT_FAMILY} | "
                     f"{mod.SIMULATION_END:g} | {mod.FORECAST_END or mod.SIMULATION_END:g} |")
    return "\n".join(lines)


def main():
    """Print the defaults table or run the requested prior and guide grid."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--defaults", action="store_true",
                        help="print the examples' command-line defaults as Markdown and exit")
    parser.add_argument("--system", choices=SYSTEMS, default="LV",
                        help="synthetic system to fit (default: %(default)s)")
    parser.add_argument("--families", nargs="+", choices=FAMILIES, default=FAMILIES,
                        help="coefficient prior families to compare")
    parser.add_argument("--guides", nargs="+", choices=GUIDES, default=GUIDES,
                        help="automatic Pyro guides or the custom guide paired with each prior")
    parser.add_argument("--noise", nargs="+", type=float, default=[0., .01, .02, .05],
                        help="state measurement noise SDs to compare (default: %(default)s)")
    parser.add_argument("--windows", nargs="+", type=int, default=[0],
                        help="smoothing window lengths in samples (0 disables smoothing)")
    parser.add_argument("--seeds", nargs="+", type=int, default=[987,11],
                        help="paired seeds used for noise and inference (default: %(default)s)")
    parser.add_argument("--steps", type=int, default=2000,
                        help="optimization steps per fit (default: %(default)s)")
    parser.add_argument("--draws", type=int, default=1000,
                        help="posterior draws per fit (default: %(default)s)")
    parser.add_argument("--output-dir", type=Path, default=Path("results/runs/sweep"),
                        help="write one JSON file per configuration (default: %(default)s)")
    args = parser.parse_args()
    if args.defaults:
        print(default_table())
        return
    example = import_module("varbayes_sindy.examples.ex_"+args.system)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for family, guide, noise, window, seed in product(args.families,args.guides,args.noise,args.windows,args.seeds):
        automatic = guide != "custom"
        opts = {"prior_type": family+"Prior", "prior_kwargs": PRIOR_OPTIONS.get(family, {}),
                "custom_guide": family+"Guide", "custom_guide_kwargs": {"init_scale": .02},
                "warm_up": automatic, "continue_after_warm": not automatic, "warm_steps": args.steps,
                "num_steps": args.steps, "learning_rate": .02, "learning_rate_warm": .02,
                "guide_type": guide if automatic else "AutoNormal",
                "guide_kwargs": {} if guide=="AutoDelta" else {"init_scale": .02},
                "threshold": CUTOFFS.get(args.system,.1), "normalize_data": True, "whiten_features": True,
                "scale_qr_by_targets": args.system!="LV", "unbias": False, "noise_hyper_lambda": 1.,
                "vi_kwargs": {"num_samples": args.draws, "num_particles": 2, "lr_decay": .9985}}
        _, metrics, *_ = example.run(seed=seed, steps=args.steps, noise=noise, exact_derivatives=False,
                                     collapsed_vi=False, smoothing_window=window, optimizer_options=opts,
                                     progress_every=0, show_diagnostics=True, show_posterior_trajectories=False,
                                     show_coefficient_distributions=False, forecast_end=example.SIMULATION_END)
        file = args.output_dir / f"{args.system}_{family}_{guide}_noise-{noise}_window-{window}_seed-{seed}.json"
        file.write_text(json.dumps(metrics, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
