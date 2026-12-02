"""Run the Lotka–Volterra IDE example from the repository root.

This example sets its own noise, smoothing, and inference settings. The
plot propagates joint coefficient draws and the console prints the
thresholded posterior-mean equations. For command-line options, run
python -m varbayes_sindy.examples.ex_LV --help.
"""

from varbayes_sindy.examples.ex_LV import run

model, metrics, *_ = run(
    steps=2000,
    noise=0.1,
    smoothing_window=11,
    exact_derivatives=False,
    collapsed_vi=True,
    guide="horseshoe",
    show_posterior_trajectories=True,
    show_diagnostics=False,
    optimizer_options={
        "threshold": 0.05,
        "vi_kwargs": {"num_samples": 500},
    }
)

model.print()