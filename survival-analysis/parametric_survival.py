"""Fit and compare survival models for right-censored observations."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import KaplanMeierFitter, NelsonAalenFitter
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parent


def fit_parametric_models(time, event):
    """Maximum-likelihood estimates under independent right censoring."""
    rate = event.sum() / time.sum()

    def negative_log_likelihood(params):
        scale, shape = params
        log_likelihood = np.sum(
            event * (np.log(shape) - shape * np.log(scale)
                     + (shape - 1) * np.log(time))
            - (time / scale) ** shape
        )
        return -log_likelihood

    result = minimize(
        negative_log_likelihood,
        x0=[1 / rate, 1],
        bounds=[(1e-8, None), (1e-8, None)],
        method="L-BFGS-B",
    )
    if not result.success or not np.all(np.isfinite(result.x)):
        raise RuntimeError(f"Weibull optimisation failed: {result.message}")
    scale, shape = result.x
    return rate, scale, shape


def plot_survival(time, event, rate, scale, shape, output):
    t = np.linspace(0, time.max(), 800)
    km = KaplanMeierFitter(alpha=0.05).fit(
        time, event_observed=event, label="Kaplan-Meier"
    )

    fig, ax = plt.subplots(figsize=(9, 5.5))
    km.plot_survival_function(
        ax=ax, ci_show=True, show_censors=True, color="#187A72",
        linewidth=2.3, ci_alpha=0.18,
        censor_styles={"marker": "|", "ms": 6, "mew": 1.1},
    )
    ax.plot(t, np.exp(-rate * t), color="#7B4DA8",
            linewidth=2.2, linestyle=":", label="Exponential")
    ax.plot(t, np.exp(-(t / scale) ** shape), color="#E28B38",
            linewidth=2.2, linestyle=(0, (7, 3)), label="Weibull")
    ax.set(
        xlabel="Follow-up time", ylabel="Estimated survival probability",
        title="Survival estimates: parametric models vs Kaplan-Meier",
        xlim=(0, time.max()), ylim=(0, 1.02),
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(output / "survival_estimates.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_cumulative_hazard(time, event, rate, scale, shape, output):
    t = np.linspace(0, time.max(), 500)
    na = NelsonAalenFitter(nelson_aalen_smoothing=False)
    na.fit(time, event_observed=event)
    na_time = na.cumulative_hazard_.index.to_numpy()
    na_hazard = na.cumulative_hazard_.iloc[:, 0].to_numpy()
    mask = (na_time > 0) & (na_hazard > 0)
    t_log = np.geomspace(na_time[mask].min(), na_time.max(), 500)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    axes[0].step(na_time, na_hazard, where="post", color="#187A72",
                 linewidth=2, label="Nelson-Aalen")
    axes[0].plot(t, rate * t, ":", color="#7B4DA8", label="Exponential")
    axes[0].plot(t, (t / scale) ** shape, "--", color="#E28B38",
                 label="Weibull")
    axes[0].set(xlabel="Time", ylabel="Cumulative hazard",
                title="Cumulative hazard")

    axes[1].step(np.log(na_time[mask]), np.log(na_hazard[mask]),
                 where="post", color="#187A72", linewidth=2, label="Nelson-Aalen")
    axes[1].plot(np.log(t_log), np.log(rate * t_log), ":",
                 color="#7B4DA8", label="Exponential")
    axes[1].plot(np.log(t_log), np.log((t_log / scale) ** shape), "--",
                 color="#E28B38", label="Weibull")
    axes[1].set(xlabel="Log time", ylabel="Log cumulative hazard",
                title="Log-log cumulative hazard")

    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(output / "cumulative_hazard.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "cwdat.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()

    df = pd.read_csv(args.data, usecols=["T", "Delta"])
    time = df["T"].to_numpy(dtype=float)
    event = df["Delta"].to_numpy(dtype=float)
    if (time.size == 0 or not np.isfinite(time).all() or np.any(time <= 0)
            or not np.isin(event, [0, 1]).all() or event.sum() == 0):
        raise ValueError("Expected positive follow-up times, binary event flags "
                         "and at least one observed event.")

    rate, scale, shape = fit_parametric_models(time, event)
    args.output.mkdir(parents=True, exist_ok=True)
    estimates = pd.DataFrame([{
        "observations": len(df),
        "events": int(event.sum()),
        "censored": len(df) - int(event.sum()),
        "total_time": time.sum(),
        "exponential_rate": rate,
        "weibull_scale": scale,
        "weibull_shape": shape,
    }])
    estimates.to_csv(args.output / "parametric_estimates.csv", index=False)
    print(estimates.round(4).to_string(index=False))
    plot_survival(time, event, rate, scale, shape, args.output)
    plot_cumulative_hazard(time, event, rate, scale, shape, args.output)


if __name__ == "__main__":
    main()
