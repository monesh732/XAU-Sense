"""Tune the mandatory XAU Sense models on nested, purged development folds."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from time import perf_counter
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, precision_recall_curve
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from models import train_experiments as trainer
from models.feature_selection import validate_selected_schema
from preprocess.point_in_time import DEVELOPMENT_CUTOFF, csv_prefix, mature_before
from scripts.feature_ablation import matched_partitions
from scripts.feature_selection import inner_partitions

SEED = trainer.RANDOM_SEED
STOP_ROUNDS = 25
PRUNE_MARGIN = .04
MODELS = {"logreg": "lr", "rf": "rf", "xgb": "xgboost"}


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def load_data():
    schema = json.loads(Path("selected_features.json").read_text(encoding="utf-8"))
    validate_selected_schema(schema)
    inputs, hashes = {}, {}
    for ex in ("A", "B"):
        path = Path(f"outputs/feature_selection/candidate_features_{ex}.csv")
        bounded = csv_prefix(path, DEVELOPMENT_CUTOFF)
        hashes[str(path)] = hashlib.sha256(bounded.getbuffer()).hexdigest()
        frame = pd.read_csv(bounded, parse_dates=["date"], index_col="date")
        inputs[ex] = trainer.prepare_features(frame, ex, cutoff=DEVELOPMENT_CUTOFF)
        if list(inputs[ex][0].columns) != schema["experiments"][ex]["features"]:
            raise ValueError(f"Feature snapshot and selected schema disagree for {ex}")
    trainer.require_matched_dates(inputs["A"], inputs["B"])
    _, y, timing = inputs["B"]
    _, folds = matched_partitions(timing, frame.filter(regex="^fe_"))
    return inputs, y, timing, [(train, val) for train, val, _ in folds], hashes


def candidates(model, budget):
    if model == "logreg":
        spaces = dict(
            solver_penalty=["lbfgs_l2", "liblinear_l2", "saga_l2",
                            "liblinear_l1", "saga_l1", "saga_elasticnet"],
            C=[.001, .003, .01, .03, .1, .3, 1., 3., 10.],
            class_weight=[None, "balanced"], scaler=["standard", "robust"],
            max_iter=[1000, 2500, 5000], tol=[1e-3, 3e-4, 1e-4],
            elastic_ratio=[.15, .5, .85],
        )
    elif model == "rf":
        spaces = dict(
            n_estimators=[100, 180, 300, 400], max_depth=[3, 5, 8, 12, None],
            min_samples_split=[5, 12, 25, 45], min_samples_leaf=[5, 10, 20, 35],
            max_features=["sqrt", "log2", .35, .65],
            bootstrap_sample=[None, .55, .75, 1.],
            class_weight=[None, "balanced", "balanced_subsample"],
            ccp_alpha=[0., .0005, .002, .006, .012],
        )
    else:
        spaces = dict(
            n_estimators=[120, 240, 400, 600], learning_rate=[.015, .03, .06, .1, .16],
            max_depth=[1, 2, 3, 4, 5], min_child_weight=[2, 5, 12, 24],
            gamma=[0., .1, .5, 1.5, 3.], subsample=[.6, .8, 1.],
            colsample_bytree=[.55, .75, 1.], reg_alpha=[0., .03, .3, 1., 4.],
            reg_lambda=[.5, 1., 3., 10., 25.],
            scale_pos_weight=[.7, .85, 1., 1.15, 1.35], max_bin=[64, 128, 256],
        )

    seen = set()
    for index, params in enumerate(ParameterSampler(spaces, n_iter=budget * 3, random_state=SEED)):
        if model == "logreg":
            # Cover every solver/penalty pair at least once in the pilot.
            if index < len(spaces["solver_penalty"]):
                params["solver_penalty"] = spaces["solver_penalty"][index]
            params["solver"], params["penalty"] = params.pop("solver_penalty").split("_")
            ratio = params.pop("elastic_ratio")
            if params["penalty"] == "elasticnet":
                params["l1_ratio"] = ratio
        elif model == "rf":
            sample = params.pop("bootstrap_sample")
            params["bootstrap"] = sample is not None
            params["max_samples"] = None if sample == 1. else sample
        key = json.dumps(params, sort_keys=True)
        if key not in seen:
            seen.add(key)
            yield params
        if len(seen) == budget:
            return
    raise ValueError("Trial budget exceeds the available candidate sample")


def estimator(model, params, threads):
    if params is None:
        pipeline = trainer.MODEL_FACTORIES[model]()
        if model == "xgb":
            pipeline[-1].set_params(n_jobs=threads)
        return pipeline
    settings = dict(params, random_state=SEED)
    if model == "logreg":
        scaler = StandardScaler() if settings.pop("scaler") == "standard" else RobustScaler()
        if tuple(map(int, version("scikit-learn").split(".")[:2])) >= (1, 8):
            penalty = settings.pop("penalty")
            if penalty != "elasticnet":
                settings["l1_ratio"] = float(penalty == "l1")
        return make_pipeline(scaler, LogisticRegression(**settings))
    if model == "rf":
        return make_pipeline(RandomForestClassifier(**settings, n_jobs=1))
    return XGBClassifier(**settings, n_jobs=threads, tree_method="hist", eval_metric="logloss")


def fit(model, params, X, y, timing, threads):
    start = perf_counter()
    base = estimator(model, params, threads)
    details = {}
    if model == "xgb" and params is not None:
        first_stop = len(y) - max(40, int(.18 * len(y)))
        stop = timing.close_utc.iloc[first_stop]
        core = mature_before(timing, stop).to_numpy()
        if y.iloc[core].nunique() != 2 or y.iloc[first_stop:].nunique() != 2:
            raise ValueError("Early stopping requires both classes in the core and stopping tail")
        base.set_params(early_stopping_rounds=STOP_ROUNDS)
        base.fit(X.iloc[core], y.iloc[core], eval_set=[(X.iloc[first_stop:], y.iloc[first_stop:])],
                 verbose=False)
        rounds = base.best_iteration + 1
        details = dict(boosting_rounds=rounds, stopping_start=stop.isoformat(),
                       stopping_last_label_end=timing.label_end_utc.iloc[first_stop:].max().isoformat(),
                       stopping_core_last_label_end=timing.label_end_utc.iloc[core].max().isoformat())
        base = estimator(model, dict(params, n_estimators=rounds), threads)
    elif model != "xgb":
        cv = trainer.calibration_splits(timing, 3)
        if any(y.iloc[tr].nunique() != 2 or y.iloc[ca].nunique() != 2 for tr, ca in cv):
            raise ValueError("Calibration requires both classes in every chronological split")
        base = CalibratedClassifierCV(base, method="isotonic", cv=cv, ensemble=True, n_jobs=1)

    if model == "logreg":
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            fitted = base.fit(X, y)
    else:
        fitted = base.fit(X, y)
    if model == "logreg":
        steps = [member.estimator[-1] for member in fitted.calibrated_classifiers_]
        details["max_solver_iterations_used"] = max(int(step.n_iter_.max()) for step in steps)
        complexity = sum(np.count_nonzero(step.coef_) for step in steps)
    elif model == "rf":
        complexity = sum(tree.tree_.node_count for member in fitted.calibrated_classifiers_
                         for tree in member.estimator[-1].estimators_)
    else:
        tree_model = fitted[-1] if params is None else fitted
        complexity = sum(tree.count("\n") for tree in tree_model.get_booster().get_dump())
        details.setdefault("boosting_rounds", tree_model.get_booster().num_boosted_rounds())
    return fitted, perf_counter() - start, int(complexity), details


def metrics(y, probability):
    values = trainer._binary_clf_metrics(y.to_numpy(), (probability > .5).astype(int), probability)
    precision, recall, _ = precision_recall_curve(y, probability)
    values["pr_auc"] = float(auc(recall, precision))
    return values


def evaluate(model, params, X, y, timing, train, val, threads, *, train_metrics=False):
    train_times, val_times = timing.iloc[train], timing.iloc[val]
    if not mature_before(train_times, val_times.close_utc.iloc[0]).all():
        raise ValueError("Training outcome crosses the validation boundary")
    if y.iloc[val].nunique() != 2:
        raise ValueError("Balanced accuracy needs both validation classes")
    fitted, seconds, complexity, details = fit(model, params, X.iloc[train], y.iloc[train],
                                              train_times, threads)
    scores = dict(fit_seconds=seconds, complexity=complexity, **details)
    for phase, ids in (("train", train), ("val", val)):
        scores.update({f"{phase}_start": str(X.index[ids[0]].date()),
                       f"{phase}_end": str(X.index[ids[-1]].date()), f"n_{phase}": len(ids),
                       f"{phase}_first_close_utc": timing.close_utc.iloc[ids[0]].isoformat(),
                       f"{phase}_last_label_end_utc": timing.label_end_utc.iloc[ids].max().isoformat()})
        if phase == "val" or train_metrics:
            prob = fitted.predict_proba(X.iloc[ids])[:, 1]
            scores.update({f"{phase}_{key}": value for key, value in metrics(y.iloc[ids], prob).items()})
    return scores


def rank(row):
    return (-row["mean_val_balanced_accuracy"], row["mean_val_log_loss"], row["mean_complexity"], row["trial"])


def run_trial(study, trial, params, job, threads, pilot):
    ex, model, fold, X, y, timing, train, _ = job
    start = perf_counter()
    row = dict(experiment=ex, model=model, outer_fold=fold, trial=trial, params=params,
               stage="default" if trial == 0 else "pilot" if trial <= pilot else "expanded",
               state="complete", inner_scores=[])
    for i, (left, right) in enumerate(inner_partitions(timing.iloc[train])):
        try:
            result = evaluate(model, params, X, y, timing, train[left], train[right], threads)
        except ConvergenceWarning as exc:
            if trial == 0:
                raise
            row.update(state="nonconverged", reason=str(exc))
            break
        row["inner_scores"].append(result)
        completed = [r for r in study["trials"] if r["state"] == "complete" and r["trial"] > 0]
        if i == 0 and trial > pilot and len(completed) >= 8:
            median = np.median([r["inner_scores"][0]["val_balanced_accuracy"] for r in completed])
            if result["val_balanced_accuracy"] < median - PRUNE_MARGIN:
                row.update(state="pruned", reason=f"First fold below peer median {median:.6f} by > {PRUNE_MARGIN}")
                break
    if row["state"] == "complete":
        for field in ("val_balanced_accuracy", "val_log_loss", "complexity"):
            row[f"mean_{field}"] = float(np.mean([s[field] for s in row["inner_scores"]]))
    row["elapsed_seconds"] = perf_counter() - start
    study["trials"].append(row)


def outer_results(study, job, threads):
    ex, model, fold, X, y, timing, train, val = job
    results = {}
    for trial in sorted((r for r in study["trials"] if r["state"] == "complete"), key=rank):
        try:
            # Fit convergence is checked independently of the outer scores.
            results["optimized"] = evaluate(model, trial["params"], X, y, timing,
                                             train, val, threads, train_metrics=True)
        except ConvergenceWarning as exc:
            trial["outer_refit_failure"] = str(exc)
            continue
        winner = trial
        break
    else:
        raise RuntimeError("No converged configuration for the outer refit")
    results["default"] = (results["optimized"].copy() if winner["trial"] == 0 else
                          evaluate(model, None, X, y, timing, train, val, threads, train_metrics=True))
    rows = []
    for variant, result in results.items():
        selected = winner if variant == "optimized" else study["trials"][0]
        rows.append(dict(experiment=ex, model=model, fold=fold, variant=variant,
                         selected_trial=selected["trial"], n_features=X.shape[1],
                         inner_balanced_accuracy=selected["mean_val_balanced_accuracy"],
                         inner_log_loss=selected["mean_val_log_loss"],
                         accuracy_gap=result["train_accuracy"] - result["val_accuracy"],
                         balanced_accuracy_gap=result["train_balanced_accuracy"] - result["val_balanced_accuracy"],
                         **result))
    study["selected_trial"] = winner["trial"]
    study["outer_results"] = rows
    return rows


def history(trials, out):
    labels = {"logreg": "Logistic Regression", "rf": "Random Forest", "xgb": "XGBoost"}
    for model, label in labels.items():
        fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True, sharey=True,
                                 layout="constrained")
        for (ex, fold), ax in zip(((ex, fold) for ex in ("A", "B") for fold in range(1, 4)), axes.flat):
            study = trials[(trials.model == model) & (trials.experiment == ex) & (trials.outer_fold == fold)]
            scored = study[(study.state == "complete") & (study.trial > 0)]
            ax.scatter(scored.trial, 100 * scored.mean_val_balanced_accuracy, s=13,
                       alpha=.5, color="#007c83", label="Completed trial")
            ax.step(scored.trial, 100 * scored.mean_val_balanced_accuracy.cummax(), where="post",
                    color="#124b66", label="Best tuned so far")
            ax.axhline(100 * study.iloc[0].mean_val_balanced_accuracy, color="#aa5338",
                       ls="--", label="Default")
            ax.set_title(f"Experiment {ex} / outer fold {fold}")
            ax.grid(alpha=.2)
        axes[0, 0].legend(fontsize=8)
        fig.supxlabel("Trial")
        fig.supylabel("Mean inner balanced accuracy (%)")
        fig.suptitle(f"{label} optimization history")
        fig.savefig(out / f"optimization_history_{MODELS[model]}.png", dpi=150)
        plt.close(fig)


def run(args):
    inputs, y, timing, folds, hashes = load_data()
    if len(folds) != 3:
        raise ValueError("Expected the three feature-selection validation windows")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    study_dir = out / "optimization_studies"
    study_dir.mkdir(exist_ok=True)
    meta = dict(seed=SEED, cutoff_utc=DEVELOPMENT_CUTOFF, threads=args.threads,
                pilot_trials=args.pilot, max_trials=args.trials, family_seconds=args.family_seconds,
                stopping_patience=STOP_ROUNDS, prune_margin=PRUNE_MARGIN, input_sha256=hashes,
                versions={name: version(name) for name in ("numpy", "pandas", "scikit-learn", "xgboost",
                                                            "scipy", "matplotlib", "threadpoolctl")})
    replay = json.loads(args.replay_run.read_text(encoding="utf-8")) if args.replay_run else None
    if replay:
        for field in ("seed", "cutoff_utc", "threads", "pilot_trials", "max_trials",
                      "input_sha256", "versions"):
            if replay["metadata"][field] != meta[field]:
                raise ValueError(f"Replay must match the saved {field}")
        if any(replay["budgets"][model]["trials_per_study"] not in (args.pilot, args.trials)
               for model in MODELS):
            raise ValueError("Saved family budgets must match the pilot or expanded budget")
    jobs, studies, paths = {}, {}, {}
    for ex, (X, _, _) in inputs.items():
        for model in MODELS:
            for fold, (train, val) in enumerate(folds, 1):
                key = (ex, model, fold)
                paths[key] = study_dir / f"{ex}_{model}_{fold}.json"
                study = dict(metadata=meta, trials=[])
                if args.resume and paths[key].exists():
                    study = json.loads(paths[key].read_text(encoding="utf-8"))
                    if study["metadata"] != meta:
                        raise ValueError(f"Checkpoint metadata changed for {key}")
                studies[key] = study
                jobs[key] = (ex, model, fold, X, y, timing, train, val)

    family_budgets, fold_rows = {}, []
    with threadpool_limits(limits=args.threads), warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, module=r"sklearn\..*")
        for model in MODELS:
            pool = list(candidates(model, args.trials))
            keys = [k for k in jobs if k[1] == model]

            def pilot(key):
                study = studies[key]
                for trial in range(len(study["trials"]), args.pilot + 1):
                    params = pool[trial - 1] if trial else None
                    run_trial(study, trial, params, jobs[key], args.threads, args.pilot)
                    write_json(paths[key], study)
                print(f"{key} pilot complete", flush=True)

            workers = args.rf_workers if model == "rf" else 1
            with ThreadPoolExecutor(max_workers=workers) as executor:
                list(executor.map(pilot, keys))
            pilots = {key: studies[key]["trials"][1:args.pilot + 1] for key in keys}
            pilot_seconds = sum(r["elapsed_seconds"] for key in keys for r in pilots[key])
            estimated = pilot_seconds * args.trials / args.pilot
            promising = any(
                min((rank(r) for r in pilots[key] if r["state"] == "complete"),
                    default=(float("inf"),)) < rank(studies[key]["trials"][0])
                for key in keys
            )
            budget = args.trials if estimated <= args.family_seconds and promising else args.pilot
            if replay:
                budget = replay["budgets"][model]["trials_per_study"]
            family_budgets[model] = dict(trials_per_study=budget, pilot_seconds=pilot_seconds,
                                         projected_seconds=estimated, inner_pilot_improvement=promising)
            print(f"{model}: {budget} trials/study, projected {estimated:.1f}s per family", flush=True)
            for key in keys:
                study = studies[key]
                if len(study["trials"]) > budget + 1:
                    raise ValueError(f"Checkpoint exceeds the planned trial budget for {key}")
                for trial in range(len(study["trials"]), budget + 1):
                    run_trial(study, trial, pool[trial - 1], jobs[key], args.threads, args.pilot)
                    write_json(paths[key], study)
                if "outer_results" not in study:
                    outer_results(study, jobs[key], args.threads)
                    write_json(paths[key], study)
                fold_rows.extend(study["outer_results"])
                print(f"{key} finished, selected trial {study['selected_trial']}", flush=True)

    write_outputs(out, studies, fold_rows, meta, family_budgets)


def write_outputs(out, studies, fold_rows, meta, budgets):
    trials = pd.DataFrame([
        {**row, "params": json.dumps(row["params"], sort_keys=True),
         "inner_scores": json.dumps(row["inner_scores"])}
        for study in studies.values() for row in study["trials"]
    ])
    trials.to_csv(out / "hyperparameter_trials.csv", index=False)
    folds = pd.DataFrame(fold_rows).sort_values(["experiment", "model", "fold", "variant"])
    folds.to_csv(out / "fold_wise_comparison.csv", index=False)
    groups = ["experiment", "model", "variant"]
    score_columns = [c for c in folds if (
        c.startswith(("train_", "val_")) or c.endswith("_gap") or c in ("fit_seconds", "complexity")
    ) and pd.api.types.is_numeric_dtype(folds[c])]
    summary = folds.groupby(groups)[score_columns].mean().add_prefix("mean_")
    stability = folds.groupby(groups).val_balanced_accuracy.agg(["std", "min", "max"]).add_prefix("val_balanced_accuracy_")
    summary = summary.join(stability).reset_index()
    summary.to_csv(out / "optimized_model_metrics.csv", index=False)

    schema = json.loads(Path("selected_features.json").read_text(encoding="utf-8"))
    for model, filename in MODELS.items():
        default = estimator(model, None, meta["threads"])[-1]
        default_params = {key: value for key, value in default.get_params().items()
                          if not isinstance(value, float) or np.isfinite(value)}
        config = dict(model=model, metadata=meta, budget=budgets[model], experiments={},
                      default_configuration=dict(params=default_params,
                                                 scaler="standard" if model == "logreg" else None,
                                                 calibration="chronological_isotonic" if model != "xgb" else None))
        for ex in ("A", "B"):
            records = []
            for (experiment, family, fold), study in studies.items():
                if (experiment, family) != (ex, model):
                    continue
                selected = study["selected_trial"]
                trial = next(r for r in study["trials"] if r["trial"] == selected)
                record = next(r for r in study["outer_results"] if r["variant"] == "optimized")
                records.append(dict(fold=fold, trial=selected, params=trial["params"],
                                    boosting_rounds=record.get("boosting_rounds"),
                                    train_start=record["train_start"], train_end=record["train_end"],
                                    val_start=record["val_start"], val_end=record["val_end"],
                                    mean_inner_balanced_accuracy=trial["mean_val_balanced_accuracy"],
                                    mean_inner_log_loss=trial["mean_val_log_loss"],
                                    outer_balanced_accuracy=record["val_balanced_accuracy"]))
            config["experiments"][ex] = dict(
                features=schema["experiments"][ex]["features"],
                outer_policy_metrics={
                    row.variant: dict(mean_balanced_accuracy=row.mean_val_balanced_accuracy,
                                      mean_log_loss=row.mean_val_log_loss)
                    for row in summary.itertuples() if row.experiment == ex and row.model == model
                },
                latest_fold_configuration=records[-1], nested_fold_configurations=records)
        write_json(out / f"best_{filename}_config.json", config)
    write_json(out / "optimization_run.json", dict(metadata=meta, budgets=budgets))
    history(trials, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs/hyperparameter_optimization"))
    parser.add_argument("--pilot", type=int, default=10)
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--family-seconds", type=float, default=480.)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--replay-run", type=Path, help="Reuse a saved run's family budgets")
    parser.add_argument("--resume", action="store_true", help="Continue compatible checkpoints in --out")
    parser.add_argument("--rf-workers", type=int, default=1, choices=range(1, 5),
                        help="Concurrent RF pilot studies, each using one RF job")
    args = parser.parse_args()
    if not 6 <= args.pilot <= args.trials or args.threads < 1 or args.family_seconds <= 0:
        parser.error("Require 6 <= pilot <= trials, positive threads and positive family-seconds")
    run(args)


if __name__ == "__main__":
    main()
