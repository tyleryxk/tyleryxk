"""Compare Weibull AFT and Cox PH models using ACTG 175 survival data."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter, WeibullAFTFitter
from lifelines.statistics import proportional_hazard_test
from scipy.stats import chi2

ROOT = Path(__file__).resolve().parent
COVARIATES = ["age10", "cd4_100", "arms_1", "arms_2", "arms_3"]
SUMMARY_COLUMNS = [
    "coef", "exp(coef)", "se(coef)", "p", "coef lower 95%", "coef upper 95%"
]


def load_data(path):
    selected = ["days", "cens", "age", "cd40", "arms"]
    df = pd.read_csv(path, usecols=selected)
    if not np.isfinite(df.to_numpy(dtype=float)).all():
        raise ValueError("Selected variables must be finite and non-missing.")
    if (df["days"] <= 0).any() or not df["cens"].isin([0, 1]).all():
        raise ValueError("Expected positive durations and binary event flags.")
    if set(df["arms"]) != {0, 1, 2, 3} or (df["cd40"] < 0).any():
        raise ValueError("Expected four treatment groups and nonnegative baseline CD4.")
    return df


def describe_groups(df, output):
    groups = df.groupby("arms").agg(
        Patients=("days", "count"),
        Events=("cens", "sum"),
        Mean_age=("age", "mean"),
        Mean_CD4=("cd40", "mean"),
        Median_followup=("days", "median"),
    )
    groups["Censored"] = groups["Patients"] - groups["Events"]
    groups["Event_percentage"] = 100 * groups["Events"] / groups["Patients"]
    groups.to_csv(output / "group_summary.csv")
    print(groups.round(2).to_string())

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    axes[0].hist(df["age"], bins=20, color="steelblue", edgecolor="black")
    axes[0].set(xlabel="Age (years)", ylabel="Frequency", title="Age distribution")
    axes[1].hist(df["cd40"], bins=25, color="steelblue", edgecolor="black")
    axes[1].set(xlabel="Baseline CD4 count", ylabel="Frequency",
                title="CD4 distribution")
    groups[["Events", "Censored"]].plot(
        kind="bar", stacked=True, ax=axes[2], color=["indianred", "steelblue"]
    )
    axes[2].set(xlabel="Treatment group", ylabel="Number of patients",
                title="Events by treatment")
    axes[2].tick_params(axis="x", rotation=0)
    fig.tight_layout()
    fig.savefig(output / "group_characteristics.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def prepare_covariates(df):
    # Use treatment group 0 as the reference; rescale continuous covariates.
    model_df = df.assign(age10=df["age"] / 10, cd4_100=df["cd40"] / 100)
    model_df = pd.get_dummies(
        model_df.drop(columns=["age", "cd40"]),
        columns=["arms"], drop_first=True, dtype=int,
    )
    return model_df[["days", "cens", *COVARIATES]]


def fit_models(model_df, output):
    aft = WeibullAFTFitter().fit(model_df, duration_col="days", event_col="cens")
    cox = CoxPHFitter().fit(model_df, duration_col="days", event_col="cens")
    reduced = model_df.drop(columns=["arms_1", "arms_2", "arms_3"])
    # Repeat the original sensitivity analysis excluding three zero-CD4 records.
    sensitivity = model_df[model_df["cd4_100"] > 0].copy()

    likelihood_tests = []
    for name, model, fitter in [
        ("weibull_aft", aft, WeibullAFTFitter), ("cox_ph", cox, CoxPHFitter)
    ]:
        summary = model.summary[SUMMARY_COLUMNS]
        summary.to_csv(output / f"{name}_coefficients.csv")
        print(f"\n{name}\n{summary.round(4).to_string()}")

        null = fitter().fit(reduced, duration_col="days", event_col="cens")
        lr = 2 * (model.log_likelihood_ - null.log_likelihood_)
        likelihood_tests.append({"model": name, "LR": lr, "df": 3,
                                 "p": chi2.sf(lr, df=3)})

        fitted = fitter().fit(sensitivity, duration_col="days", event_col="cens")
        comparison = pd.DataFrame({
            "original_coef": model.params_, "without_zero_cd4_coef": fitted.params_,
            "original_p": model.summary["p"], "without_zero_cd4_p": fitted.summary["p"],
        })
        comparison.to_csv(output / f"{name}_sensitivity.csv")

    lr_table = pd.DataFrame(likelihood_tests)
    lr_table.to_csv(output / "treatment_likelihood_ratio_tests.csv", index=False)
    print(f"\nTreatment likelihood ratio tests\n{lr_table.to_string(index=False)}")

    ph = proportional_hazard_test(cox, model_df, time_transform="rank")
    ph.summary.to_csv(output / "proportional_hazards_test.csv")
    print(f"\nProportional hazards test\n{ph.summary.round(4).to_string()}")
    print(f"\nSensitivity analysis: {len(model_df)} -> {len(sensitivity)} records.")
    return cox


def plot_comparison(df, cox, output):
    # Compare four hypothetical profiles at the sample medians (34 and 340
    # for the coursework data), holding age and baseline CD4 fixed.
    profiles = pd.DataFrame({
        "age10": [df["age"].median() / 10] * 4,
        "cd4_100": [df["cd40"].median() / 100] * 4,
        "arms_1": [0, 1, 0, 0],
        "arms_2": [0, 0, 1, 0],
        "arms_3": [0, 0, 0, 1],
    }, index=[f"Group {i}" for i in range(4)])

    predicted = cox.predict_survival_function(profiles)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    colors = ["#303030", "#3769B1", "#D65A63", "#3D9970"]

    for i, color in enumerate(colors):
        label = f"Group {i}"
        axes[0].plot(predicted.index, predicted[label], color=color, label=label)
        group = df[df["arms"] == i]
        km = KaplanMeierFitter().fit(
            group["days"], event_observed=group["cens"], label=label
        )
        km.plot_survival_function(ax=axes[1], ci_show=False, color=color)

    axes[0].set_title("Cox predicted survival (adjusted)")
    axes[1].set_title("Kaplan-Meier survival (unadjusted)")
    for ax in axes:
        ax.set(xlabel="Time (days)", ylabel="Event-free survival probability",
               ylim=(0, 1.02))
        ax.legend(loc="lower left")
        ax.grid(alpha=0.15)
    fig.tight_layout()
    fig.savefig(output / "treatment_survival.png", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "aids.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()

    df = load_data(args.data)
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"Observations: {len(df)}; events: {int(df['cens'].sum())}; "
          f"zero baseline CD4: {int((df['cd40'] == 0).sum())}")
    describe_groups(df, args.output)
    model_df = prepare_covariates(df)
    cox = fit_models(model_df, args.output)
    plot_comparison(df, cox, args.output)


if __name__ == "__main__":
    main()
