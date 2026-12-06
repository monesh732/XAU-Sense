"""Run the advanced XAUUSD study exclusively on purged development data."""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from decision.decision_engine import select_confidence_threshold
from preprocess.point_in_time import DEVELOPMENT_CUTOFF, mature_before
from scripts.optimize_hyperparameters import MODELS, SEED, estimator, fit, load_data, write_json

CONFIDENCE = (.50, .52, .55, .60, .65, .70, .75, .80)
DECISIONS = np.round(np.arange(.25, .751, .025), 3)
DECAYS = ("decay_63", "decay_126", "decay_252")
ISO_MIN = 200
BOOTSTRAPS = 5000


def labels(y, p, threshold=.5):
    return balanced_accuracy_score(y, p > threshold)


def scores(y, p, threshold=.5):
    return dict(full_sample_accuracy=float(np.mean(y == (p > threshold))),
                balanced_accuracy=labels(y, p, threshold),
                brier=brier_score_loss(y, p),
                log_loss=log_loss(y, p, labels=[0, 1]))


def fit_predict(X, y, timing, tr, val, model, params, variant, anchor_counts):
    assert mature_before(timing.iloc[tr], timing.close_utc.iloc[val[0]]).all()
    target = y.iloc[tr]
    if variant == "optimized" and model != "xgb":
        fitted = fit(model, params, X.iloc[tr], target, timing.iloc[tr], 1)[0]
        return fitted.predict_proba(X.iloc[val])[:, 1]
    if model == "lightgbm":
        from lightgbm import LGBMClassifier
        depth = int(variant[-1])
        base = LGBMClassifier(n_estimators=80, learning_rate=.03, max_depth=depth,
                              num_leaves=2**depth, min_child_samples=40, colsample_bytree=.8,
                              reg_lambda=5, verbosity=-1, n_jobs=1, random_state=SEED)
    else:
        base = estimator(model, None if variant == "shipped" else params, 1)
    classifier = base[-1] if isinstance(base, Pipeline) else base
    weight = None
    if variant in ("unweighted", "fixed_balanced", "fold_balanced", "scale_pos_weight"):
        if model == "xgb":
            classifier.set_params(scale_pos_weight=1.)
        else:
            classifier.set_params(class_weight=None)
        counts = anchor_counts if variant == "fixed_balanced" else np.bincount(target)
        if variant == "scale_pos_weight":
            classifier.set_params(scale_pos_weight=float(counts[0] / counts[1]))
        elif variant != "unweighted":
            weight = (counts.sum() / (2 * counts))[target.to_numpy()]
    if variant in DECAYS:
        half_life = int(variant.split("_")[1])
        weight = np.exp2((np.arange(len(tr)) - len(tr) + 1) / half_life)
        weight /= weight.mean()
    kwargs = {}
    if weight is not None:
        key = f"{base.steps[-1][0]}__sample_weight" if isinstance(base, Pipeline) else "sample_weight"
        kwargs[key] = weight
    return base.fit(X.iloc[tr], target, **kwargs).predict_proba(X.iloc[val])[:, 1]


def partition(timing, original):
    # Third-fold configurations were fixed before any OOF targets used below.
    oof_start = original[-1][1][0]
    outer_start = original[-1][1][-1] + 1
    early = np.array_split(np.arange(oof_start, outer_start), 3)
    outer = np.array_split(np.arange(outer_start, len(timing)), 3)
    return early, outer


def study_job(X, y, timing, early, outer, model, params):
    if model == "lightgbm":
        variants = ["depth2", "depth3"]
    else:
        variants = ["optimized", "raw", "unweighted", "fixed_balanced", "fold_balanced", *DECAYS]
        if model == "xgb":
            variants.extend(["shipped", "scale_pos_weight"])
    anchor = mature_before(timing, timing.close_utc.iloc[early[0][0]]).to_numpy()
    anchor_counts = np.bincount(y.iloc[anchor])
    predictions = {variant: np.full(len(y), np.nan) for variant in variants}
    for val in [*early, *outer]:
        tr = np.flatnonzero(mature_before(timing, timing.close_utc.iloc[val[0]]))
        for variant in variants:
            if model == "xgb" and variant == "raw":
                predictions[variant][val] = predictions["optimized"][val]
                continue
            predictions[variant][val] = fit_predict(
                X, y, timing, tr, val, model, params, variant, anchor_counts)
    return predictions


def calibrate(method, y, history, test):
    if method == "isotonic":
        return IsotonicRegression(out_of_bounds="clip").fit(history, y).predict(test)

    def to_logit(p):
        clipped = np.clip(p, 1e-6, 1 - 1e-6)
        return np.log(clipped / (1 - clipped)).reshape(-1, 1)

    model = LogisticRegression(C=1, random_state=SEED)
    return model.fit(to_logit(history), y).predict_proba(to_logit(test))[:, 1]


def threshold_rows(y, p, y_hist, p_hist):
    decision = max(DECISIONS, key=lambda t: (labels(y_hist, p_hist, t), -abs(t - .5), -t))
    for rule, boundary in (("default", .5), ("validation_balanced_accuracy", decision)):
        pred = p > boundary
        full = scores(y, p, boundary)
        assigned = np.where(p_hist > boundary, p_hist, 1 - p_hist)
        # For gates >= .50, mapping low assigned confidence to .50 preserves eligibility.
        confidence = select_confidence_threshold(
            np.maximum(.5, assigned), y_hist, candidates=CONFIDENCE[:5],
            min_val_trades=max(30, int(np.ceil(.2 * len(y_hist)))))
        for gate_rule, gate in [*(("fixed_grid", gate) for gate in CONFIDENCE),
                                ("validation_minimum_coverage", confidence)]:
            # Confidence is assigned to the class actually predicted, not whichever is larger.
            eligible = np.where(pred, p, 1 - p) > gate
            buy = int((eligible & pred).sum())
            sell = int((eligible & ~pred).sum())
            yield dict(classifier_rule=rule, classifier_threshold=boundary,
                       confidence_rule=gate_rule, confidence_threshold=gate, **full,
                       validation_eligible=int((assigned > gate).sum()),
                       validation_coverage=float((assigned > gate).mean()),
                       n=len(y), eligible=buy + sell, buy=buy, sell=sell, hold=len(y)-buy-sell,
                       coverage=float(eligible.mean()),
                       correct_eligible=int((y[eligible] == pred[eligible]).sum()),
                       high_confidence_accuracy=np.mean(y[eligible] == pred[eligible])
                       if eligible.any() else np.nan)


def bootstrap(y, outer, comparison):
    """Paired within-fold moving blocks; A and B share the same sampled dates."""
    rng = np.random.default_rng(SEED)
    gains = {key: [] for key in comparison}
    for val in outer:
        n = len(val)
        starts = rng.integers(0, n-9, size=(BOOTSTRAPS, int(np.ceil(n/10))))
        draws = (starts[:, :, None] + np.arange(10)).reshape(BOOTSTRAPS, -1)[:, :n]
        target = y[val][draws]
        for key, (challenger, control) in comparison.items():
            diff = ((challenger[val] == y[val]).astype(int) -
                    (control[val] == y[val]).astype(int))[draws]
            gain = sum((diff * (target == c)).sum(axis=1) /
                       (target == c).sum(axis=1) for c in (0, 1)) / 2
            gains[key].append(gain)
    return {key: np.quantile(np.mean(values, axis=0), .05 / len(comparison))
            for key, values in gains.items()}


def plots(out, thresholds, reliability):
    fig, axes = plt.subplots(2, 4, figsize=(15, 7), layout="constrained",
                             sharex=True, sharey=True)
    for (ex, model), ax in zip(((e, m) for e in "AB" for m in (*MODELS, "shipped_xgb")), axes.flat):
        ax.plot([0, 1], [0, 1], ":", color="gray")
        for method in ("raw", "sigmoid", "isotonic"):
            pairs = reliability.get((ex, model, method), [])
            if pairs:
                observed, predicted = calibration_curve(
                    np.concatenate([y for y, _ in pairs]), np.concatenate([p for _, p in pairs]),
                    n_bins=8, strategy="uniform")
                n = sum(len(y) for y, _ in pairs)
                ax.plot(predicted, observed, "o-", ms=4, label=f"{method} (n={n})")
        ax.set_title(f"{ex} / {model}")
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.supxlabel("Mean predicted probability of UP")
    fig.supylabel("Observed UP frequency")
    fig.suptitle("Development reliability | isotonic shown on eligible folds only")
    fig.savefig(out / "advanced_reliability_diagrams.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(15, 7), layout="constrained",
                             sharex=True, sharey=True)
    for (ex, model), ax in zip(((e, m) for e in "AB" for m in (*MODELS, "shipped_xgb")), axes.flat):
        group = thresholds[(thresholds.experiment == ex) & (thresholds.model == model)]
        for rule, rows in group[group.confidence_rule == "fixed_grid"].groupby("classifier_rule"):
            pooled = rows.groupby("confidence_threshold")[["n", "eligible", "correct_eligible"]].sum()
            ax.plot(pooled.eligible / pooled.n, pooled.correct_eligible / pooled.eligible,
                    "o-", ms=4, label="0.50 classifier" if rule == "default" else "Tuned classifier")
        selected = group[(group.classifier_rule == "default") &
                         (group.confidence_rule == "validation_minimum_coverage")]
        if selected.eligible.sum():
            ax.scatter(selected.eligible.sum()/selected.n.sum(),
                       selected.correct_eligible.sum()/selected.eligible.sum(),
                       marker="*", s=90, label="OOF-selected gate")
        ax.axhline(group[(group.classifier_rule == "default")].full_sample_accuracy.mean(),
                   ls=":", color="gray", label="Full-sample, 0.50")
        ax.set_title(f"{ex} / {model}")
        ax.grid(alpha=.2)
    axes[0, 0].legend(fontsize=7)
    fig.supxlabel("Coverage (eligible / all scored sessions)")
    fig.supylabel("Accuracy on eligible sessions only")
    fig.suptitle("Development accuracy versus coverage | confidence-only signals")
    fig.savefig(out / "accuracy_vs_coverage.png", dpi=170)
    plt.close(fig)


def run(out):
    inputs, y_series, timing, original, hashes = load_data()
    early, outer = partition(timing, original)
    y = y_series.to_numpy()
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for ex, (X, _, _) in inputs.items():
        for model, name in MODELS.items():
            config_path = Path(f"best_{name}_config.json")
            config = json.loads(config_path.read_text(encoding="utf-8"))
            assert config["metadata"]["input_sha256"] == hashes
            record = config["experiments"][ex]["nested_fold_configurations"][-1]
            assert record["val_start"] == str(timing.index[early[0][0]].date())
            params = record["params"]
            if model == "xgb" and params is not None:
                params = dict(params, n_estimators=record["boosting_rounds"])
            jobs.append((ex, model, X, params))

    def compute(job):
        ex, model, X, params = job
        predictions = study_job(X, y_series, timing, early, outer, model, params)
        print(f"{ex} {model} probabilities complete", flush=True)
        return (ex, model), predictions

    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=3) as pool:
        mandatory = dict(pool.map(compute, jobs))
    rows, cal_rows, thresholds, reliability, comparison = [], [], [], {}, {}
    optional_rows = []
    audits = []
    for fold, val in enumerate(outer, 1):
        train = np.flatnonzero(mature_before(timing, timing.close_utc.iloc[val[0]]))
        history = train[train >= early[0][0]]
        audit = dict(fold=fold, n_train=len(train), n_history=len(history), n_test=len(val),
                     start=str(timing.index[val[0]].date()), end=str(timing.index[val[-1]].date()),
                     train_up=float(y[train].mean()), history_up=float(y[history].mean()),
                     test_up=float(y[val].mean()),
                     first_score_utc=timing.close_utc.iloc[val[0]].isoformat(),
                     last_train_label_utc=timing.label_end_utc.iloc[train].max().isoformat())
        audits.append(audit)
        for (ex, model), candidates in mandatory.items():
            common = dict(experiment=ex, model=model, fold=fold, **{k: v for k,v in audit.items() if k != "fold"})
            variants = dict(candidates)
            for policy, choices in (
                ("selected_decay", ("raw", *DECAYS)),
                ("selected_imbalance", ("raw", "unweighted", "fixed_balanced", "fold_balanced",
                                        *(["scale_pos_weight"] if model == "xgb" else []))),
            ):
                chosen = max(choices, key=lambda k: (labels(y[history], candidates[k][history]),
                                                    -log_loss(y[history], candidates[k][history])))
                variants[policy] = candidates[chosen]
                common[policy + "_choice"] = chosen
            for variant, p in variants.items():
                rows.append(dict(**common, variant=variant, **scores(y[val], p[val])))
            control = candidates["raw"]
            shipped = mandatory[(ex, "xgb")]["shipped"]
            for policy in ("optimized", "selected_imbalance", "selected_decay"):
                predictions, baseline = comparison.setdefault(
                    (ex, model, policy), (np.zeros(len(y), bool), shipped > .5))
                predictions[val] = variants[policy][val] > .5

            probability_sets = {model: control}
            if model == "xgb":
                probability_sets["shipped_xgb"] = candidates["shipped"]
            for name, p in probability_sets.items():
                cal_common = dict(common, model=name, n_calibration=len(history))
                for method in ("raw", "sigmoid", "isotonic"):
                    eligible = method != "isotonic" or (
                        len(history) >= ISO_MIN and np.bincount(y[history]).min() >= 75
                        and np.unique(p[history]).size >= 15)
                    if not eligible:
                        cal_rows.append(dict(**cal_common, method=method, status="insufficient_oof"))
                        continue
                    predicted = p[val] if method == "raw" else calibrate(
                        method, y[history], p[history], p[val])
                    cal_rows.append(dict(**cal_common, method=method, status="evaluated",
                                         **scores(y[val], predicted)))
                    reliability.setdefault((ex, name, method), []).append((y[val], predicted))
                    pred, baseline = comparison.setdefault((ex, name, method),
                                                           (np.zeros(len(y), bool), shipped > .5))
                    # Do not treat unmatched isotonic folds as a promotion candidate.
                    pred[val] = predicted > .5
                for row in threshold_rows(y[val], p[val], y[history], p[history]):
                    thresholds.append(dict(common, model=name, **row))
                t = max(DECISIONS, key=lambda k: (labels(y[history], p[history], k), -abs(k-.5), -k))
                pred, baseline = comparison.setdefault((ex, name, "threshold"),
                                                        (np.zeros(len(y), bool), shipped > .5))
                pred[val] = p[val] > t

    print("Mandatory analysis complete; running supplementary LightGBM.", flush=True)
    with threadpool_limits(limits=1):
        for ex, (X, _, _) in inputs.items():
            _, candidates = compute((ex, "lightgbm", X, None))
            shipped = mandatory[(ex, "xgb")]["shipped"]
            pred, baseline = comparison.setdefault((ex, "lightgbm", "selected"),
                                                    (np.zeros(len(y), bool), shipped > .5))
            for audit, val in zip(audits, outer):
                history = np.flatnonzero(mature_before(timing, timing.close_utc.iloc[val[0]]))
                history = history[history >= early[0][0]]
                choice = min(candidates, key=lambda k: log_loss(y[history], candidates[k][history]))
                p = candidates[choice]
                pred[val] = p[val] > .5
                optional_rows.append(dict(experiment=ex, model="LightGBM", status="evaluated",
                                          selected=choice, **audit, **scores(y[val], p[val])))
                optional_rows.append(dict(experiment=ex, model="Shipped XGBoost", status="control",
                                          **audit, **scores(y[val], shipped[val])))
    optional_rows.append(dict(model="Regularized LSTM", status="not_run_insufficient_history"))

    comparison = {key: pair for key, pair in comparison.items() if key[-1] != "isotonic"}
    bounds = bootstrap(y, outer, comparison)
    inference = []
    for (ex, model, variant), (pred, baseline) in comparison.items():
        differences = [balanced_accuracy_score(y[v], pred[v]) -
                       balanced_accuracy_score(y[v], baseline[v]) for v in outer]
        inference.append(dict(experiment=ex, model=model, variant=variant,
                              mean_ba_delta=float(np.mean(differences)),
                              worst_fold_delta=float(min(differences)), simultaneous_lower=float(
                                  bounds[(ex, model, variant)])))
    calibration = pd.DataFrame(cal_rows)
    threshold = pd.DataFrame(thresholds)
    pd.DataFrame(rows).to_csv(out / "advanced_model_results.csv", index=False)
    calibration.to_csv(out / "calibration_results.csv", index=False)
    threshold.to_csv(out / "threshold_analysis.csv", index=False)
    pd.DataFrame(optional_rows).to_csv(out / "optional_model_comparison.csv", index=False)
    pd.DataFrame(inference).to_csv(out / "advanced_paired_comparison.csv", index=False)
    plots(out, threshold, reliability)
    write_json(out / "advanced_run.json", dict(
        cutoff=DEVELOPMENT_CUTOFF, seed=SEED, input_sha256=hashes, folds=audits,
        oof_start=str(timing.index[early[0][0]].date()),
        yearly=y_series.groupby(y_series.index.year).agg(["size", "sum", "mean"]).reset_index(
            ).rename(columns={"date": "year"}).to_dict("records"),
        versions={p: version(p) for p in ("scikit-learn", "xgboost", "lightgbm", "pandas", "numpy")},
        comparisons=len(comparison), bootstrap_draws=BOOTSTRAPS))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/advanced_model"))
    run(parser.parse_args().out)
