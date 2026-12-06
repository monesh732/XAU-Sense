"""Development-only robustness replay for XAU Sense; never loads a holdout or frozen model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits

from models.train_experiments import TECH_FEATURES, EXT_FEATURES, calibration_splits
from preprocess.point_in_time import DEVELOPMENT_CUTOFF, EXTERNAL_SERIES, csv_prefix, mature_before
from preprocess.preprocess import (add_external, build_features, h1_to_d1, load_external_directory,
                                   load_h1)
from scripts.advanced_model import partition, plt
from scripts.feature_selection import inner_partitions
from scripts.optimize_hyperparameters import estimator, load_data, write_json

SEED = 42
DRAWS = 3000
CUT = pd.Timestamp(DEVELOPMENT_CUTOFF, tz="UTC")


def metric(y, pred):
    y, pred = np.asarray(y), np.asarray(pred, dtype=bool)
    tn = int((~pred & (y == 0)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    tp = int((pred & (y == 1)).sum())
    def ratio(a, b):
        return a / b if b else np.nan
    return dict(n=len(y), tn=tn, fp=fp, fn=fn, tp=tp, accuracy=ratio(tp+tn, len(y)),
                balanced_accuracy=(ratio(tp, tp+fn)+ratio(tn, tn+fp))/2,
                bullish_prediction_accuracy=ratio(tp, tp+fp),
                bearish_prediction_accuracy=ratio(tn, tn+fn),
                up_recall=ratio(tp, tp+fn), down_recall=ratio(tn, tn+fp),
                actual_up=ratio(tp+fn, len(y)), predicted_up=ratio(tp+fp, len(y)))


def statistics(frame, group=None, comparator=None, length=10):
    """Resample consecutive outer dates, then apply the subgroup mask inside each draw."""
    y = frame.actual.to_numpy()
    pred = frame.predicted.to_numpy()
    mask = np.ones(len(frame), bool) if group is None else np.asarray(group)
    if mask.sum() < 40 or np.bincount(y[mask], minlength=2).min() < 10:
        return dict(accuracy_lo=np.nan, accuracy_hi=np.nan, ba_lo=np.nan, ba_hi=np.nan)
    correct = pred == y
    prior = np.asarray(comparator) == y if comparator is not None else None
    if prior is not None:
        correct = correct.astype(int) - prior.astype(int)
    acc, ba, counts = 0., 0., 0.
    rng = np.random.default_rng(SEED)
    for ids in frame.groupby("fold", sort=False).indices.values():
        n = len(ids)
        starts = rng.integers(n-length+1, size=(DRAWS, int(np.ceil(n/length))))
        draw = ids[(starts[:, :, None]+np.arange(length)).reshape(DRAWS, -1)[:, :n]]
        eligible = mask[draw]
        classes = eligible[:, :, None] & (y[draw, None] == np.arange(2))
        acc = acc + (eligible * correct[draw]).sum(axis=1)
        ba = ba + (classes * correct[draw, None]).sum(axis=1)
        counts = counts + classes.sum(axis=1)
    available = counts.min(axis=1) > 0
    accuracy = acc[available] / counts[available].sum(axis=1)
    balanced = (ba[available] / counts[available]).mean(axis=1)
    alo, ahi = np.quantile(accuracy, [.025,.975])
    blo, bhi = np.quantile(balanced, [.025,.975])
    return dict(accuracy_lo=alo, accuracy_hi=ahi, ba_lo=blo, ba_hi=bhi)


def regenerate(inputs, y, timing):
    h1 = load_h1("data/XAUUSD_H1.csv", before=DEVELOPMENT_CUTOFF)
    daily = h1_to_d1(h1, as_of=CUT)
    external = load_external_directory("ext", before=DEVELOPMENT_CUTOFF)
    aligned = add_external(daily, external)
    replay = {"A": build_features(daily), "B": build_features(aligned, with_external=True)}
    future = daily.close.shift(-3).reindex(y.index)
    assert np.array_equal((future > daily.close.reindex(y.index)).astype(int), y)
    assert daily.close_utc.shift(-3).reindex(y.index).eq(timing.label_end_utc).all()
    assert daily.close_utc.reindex(y.index).eq(timing.close_utc).all()
    availability, ages = {}, {}
    for name in EXTERNAL_SERIES:
        stamp = aligned[f"{name}_available_at"].reindex(y.index)
        assert stamp.notna().all() and stamp.le(timing.close_utc).all()
        age = (timing.close_utc - stamp).dt.total_seconds()/86400
        ages[name] = age
        availability[name] = dict(n=len(stamp), after_close=0, mean_release_age_days=float(age.mean()),
                                  max_release_age_days=float(age.max()),
                                  availability_basis=aligned[f"{name}_availability_basis"]
                                  .reindex(y.index).value_counts().to_dict())
    parity = {}
    for ex, (X, _, _) in inputs.items():
        rebuilt = replay[ex].loc[X.index, X.columns]
        np.testing.assert_allclose(rebuilt, X, rtol=1e-10, atol=1e-11)
        # Reconstruct the predictor's latest row on truncated streams at real pre-cutoff closes.
        for i in (700, 1200, 1700):
            date = X.index[i]
            history = daily.loc[:date]
            live = history if ex == "A" else add_external(history, external)
            latest = build_features(live, with_external=ex == "B").loc[date, X.columns]
            np.testing.assert_allclose(latest, X.loc[date], rtol=1e-10, atol=1e-11)
        parity[ex] = dict(n=len(X), features=X.shape[1], truncated_latest_rows=3,
                          max_absolute_difference=float((rebuilt-X).abs().max().max()))
    return daily, aligned, future/daily.close.reindex(y.index)-1, pd.DataFrame(ages), availability, parity


def crosscheck_history(timing, original):
    trials = pd.read_csv("hyperparameter_trials.csv")
    inner_rows, stopping = 0, 0
    for row in trials.itertuples():
        tr, val = original[row.outer_fold-1]
        for saved, (left,right) in zip(json.loads(row.inner_scores), inner_partitions(timing.iloc[tr])):
            inner_rows += 1
            assert saved["train_last_label_end_utc"] == timing.label_end_utc.iloc[tr[left]].max().isoformat()
            assert saved["val_first_close_utc"] == timing.close_utc.iloc[tr[right[0]]].isoformat()
            assert mature_before(timing.iloc[tr[left]], timing.close_utc.iloc[tr[right[0]]]).all()
            assert mature_before(timing.iloc[tr[right]], timing.close_utc.iloc[val[0]]).all()
            if "stopping_start" in saved:
                verify_stop(saved, saved["val_first_close_utc"])
                stopping += 1
    saved = pd.read_csv("fold_wise_comparison.csv")
    for row in saved.dropna(subset=["stopping_start"]).to_dict("records"):
        verify_stop(row, row["val_first_close_utc"])
        stopping += 1
    calibration_count = 0
    for tr, _ in original:
        for sample in [tr, *(tr[left] for left, _ in inner_partitions(timing.iloc[tr]))]:
            for left, right in calibration_splits(timing.iloc[sample], 3):
                assert mature_before(timing.iloc[sample[left]], timing.close_utc.iloc[sample[right[0]]]).all()
                calibration_count += 1
    return dict(inner_trial_evaluations=inner_rows, early_stopping_boundaries=stopping,
                representative_calibration_boundaries=calibration_count)


def verify_stop(saved, boundary):
    assert (pd.Timestamp(saved["stopping_core_last_label_end"]) < pd.Timestamp(saved["stopping_start"])
            <= pd.Timestamp(saved["stopping_last_label_end"]) < pd.Timestamp(boundary))


def model_fit(X, y, tr, val, **params):
    fitted = estimator("xgb", None, 2)
    fitted[-1].set_params(**params)
    fitted.fit(X.iloc[tr], y.iloc[tr])
    return fitted, fitted.predict_proba(X.iloc[val])[:, 1]


def stress_specs(columns, top):
    groups = {
        "drop_top_gain": [top],
        "drop_momentum_trend": [c for c in columns if c.startswith(("mom_", "close_sma", "sma", "macd", "rsi"))],
        "drop_volatility": [c for c in ("atr_14_pct", "vol_5", "vol_10", "vol_20", "range_pct")],
        "drop_candle_activity": ["body_pct", "upper_wick_pct", "lower_wick_pct", "tickvol_z20", "dow"],
    }
    specs = {f"seed_{seed}": ({}, {"random_state":seed}) for seed in (7,19,73,101)}
    specs.update({f"depth_{depth}": ({}, {"max_depth":depth}) for depth in (3,5)})
    specs.update({f"rounds_{rounds}": ({}, {"n_estimators":rounds}) for rounds in (300,500)})
    if "vix_level" in columns:
        groups["drop_external"] = EXT_FEATURES
        for name in EXTERNAL_SERIES:
            groups[f"drop_{name}"] = [c for c in EXT_FEATURES if c.startswith(name+"_") or
                                      (name == "silver" and c.startswith("gold_silver_"))]
    specs.update({name: (dict(columns=drop), {}) for name,drop in groups.items()})
    return specs


def validation_frame(ex, fold, X, y, tr, val, p, fwd, trend, ages):
    xx = X.iloc[val]
    q = X.vol_20.iloc[tr].quantile([1/3, 2/3]).to_numpy()
    t = trend.iloc[tr].quantile(2/3)
    magnitude = fwd.iloc[tr].abs().quantile(.90)
    pred = p > .5
    actual = y.iloc[val].to_numpy()
    confidence = np.maximum(p,1-p)
    return pd.DataFrame(dict(date=xx.index, experiment=ex, fold=fold, actual=actual,
                             predicted=pred.astype(int), p_up=p, confidence=confidence,
                             correct=pred==actual, error=np.select(
                                 [pred & (actual==0), ~pred & (actual==1), pred],
                                 ["FP","FN","TP"], default="TN"),
                             volatility=np.select([xx.vol_20<=q[0], xx.vol_20>=q[1]],
                                                  ["low","high"], default="medium"),
                             trend=np.where(trend.iloc[val]>=t,"trending","ranging"),
                             trend_efficiency=trend.iloc[val], return_t_to_t3=fwd.iloc[val],
                             movement=np.where(fwd.iloc[val].abs()>=magnitude,"large","ordinary"),
                             confidence_bin=pd.cut(confidence,[.5,.55,.60,.65,.75,1.],
                                                   include_lowest=True),
                             external_stale=np.where(ages.iloc[val].max(axis=1)>3,"over_3d","at_most_3d"),
                             majority_class=int(y.iloc[tr].mean()>.5))).reset_index(drop=True)


def summary_records(errors, key):
    result = []
    for (ex, name), group in errors.groupby(["experiment",key], observed=True):
        series = errors[errors.experiment==ex].reset_index(drop=True)
        match = series[key].eq(name)
        result.append(dict(experiment=ex, **{key:str(name)}, **metric(group.actual, group.predicted),
                           brier=float(np.mean((group.actual-group.p_up)**2)),
                           **statistics(series, match)))
    return result


def plots(out, errors, curves, sensitivity):
    fig, axes = plt.subplots(2,3,figsize=(11,7),layout="constrained")
    for (ex, block), ax in zip(((e,b) for e in "AB" for b in ("all","initial","follow-on")),axes.flat):
        rows = errors[errors.experiment.eq(ex)]
        if block != "all":
            rows = rows[rows.period.eq(block)]
        m = metric(rows.actual,rows.predicted)
        values = np.array([[m["tn"],m["fp"]],[m["fn"],m["tp"]]])
        ax.imshow(values,cmap="Blues",vmin=0,vmax=values.max()*1.15)
        for r,c in np.ndindex(2,2):
            ax.text(c,r,str(values[r,c]),ha="center",va="center",
                    color="white" if values[r,c]>values.max()*.6 else "black",fontsize=13)
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Down","Up"],yticklabels=["Down","Up"],
               xlabel="Predicted",ylabel="Actual",title=f"{ex} | {block} (n={len(rows)})")
    fig.suptitle("XGBoost confusion matrices | development only")
    fig.savefig(out/"robustness_confusion_matrices.png",dpi=155)
    plt.close(fig)

    fig, axes = plt.subplots(1,2,figsize=(10,4.7),sharey=True,layout="constrained")
    for ex,ax in zip("AB",axes):
        data=curves[curves.experiment.eq(ex)]
        for key, color in (("train_ba","#007c83"),("validation_ba","#b15430")):
            aggregate=data.groupby("fraction")[key].agg(["mean","min","max"])
            x=aggregate.index*100
            ax.plot(x,aggregate["mean"]*100,"o-",color=color,label=key.replace("_ba",""))
            ax.fill_between(x,aggregate["min"]*100,aggregate["max"]*100,alpha=.12,color=color)
        ax.axhline(50,color="gray",ls=":")
        ax.set(title=f"Experiment {ex}",xlabel="Share of eligible history (%)",ylabel="Balanced accuracy (%)")
        ax.legend()
    fig.suptitle("Learning curves | training vs. later development blocks (bands: fold range)")
    fig.savefig(out/"robustness_learning_curves.png",dpi=155)
    plt.close(fig)

    fig,axes=plt.subplots(1,2,figsize=(12,8),layout="constrained",sharex=True)
    for ex,ax in zip("AB",axes):
        data=sensitivity[sensitivity.experiment.eq(ex)].sort_values("ba_delta")
        pos=np.arange(len(data))
        ax.hlines(pos,data.ba_lo*100,data.ba_hi*100,color="#8ca8ab")
        ax.scatter(data.ba_delta*100,pos,color="#00686d",s=26)
        ax.axvline(0,color="gray",ls=":")
        ax.set(yticks=pos,yticklabels=data.variant,title=f"Experiment {ex}",
               xlabel="Balanced accuracy change vs. shipped XGBoost (pp)")
    fig.suptitle("Robustness perturbations | paired 95% block intervals (exploratory)")
    fig.savefig(out/"robustness_comparison.png",dpi=155)
    plt.close(fig)

    fig, axes = plt.subplots(2,2,figsize=(9,7),sharey=True,layout="constrained")
    for col,ex in enumerate("AB"):
        data=sensitivity[sensitivity.experiment.eq(ex)].set_index("variant")
        for row,(prefix,grid) in enumerate((("depth",[3,4,5]),("rounds",[300,400,500]))):
            ax=axes[row,col]
            keys=[f"{prefix}_{v}" if v not in (4,400) else "baseline_curve" for v in grid]
            ax.plot(grid,data.loc[keys,"balanced_accuracy"]*100,"o-",color="#007c83")
            ax.axhline(50,color="gray",ls=":")
            ax.set(xticks=grid,title=f"{ex} | {prefix}",ylabel="Pooled balanced accuracy (%)")
    fig.suptitle("Validation curves | depth and boosting rounds varied one at a time")
    fig.savefig(out/"robustness_validation_curves.png",dpi=155)
    plt.close(fig)


def run(out):
    inputs,y,timing,original,hashes=load_data()
    _,later=partition(timing,original)
    follow=[(np.flatnonzero(mature_before(timing,timing.close_utc.iloc[v[0]])),v) for v in later]
    splits=original+follow
    assert mature_before(timing,CUT).all()
    saved_manifest=json.loads(Path("model_improvement/advanced/advanced_run.json").read_text())
    assert saved_manifest["input_sha256"]==hashes
    checks=crosscheck_history(timing,original)
    daily,aligned,fwd,ages,availability,parity=regenerate(inputs,y,timing)
    # Shift the available feed, not outputs from future rows. Preserve gold sessions.
    delayed=aligned.copy()
    delayed[list(EXTERNAL_SERIES)]=delayed[list(EXTERNAL_SERIES)].shift(3)
    stale=build_features(delayed,with_external=True).reindex(y.index)
    outage=aligned.copy()
    outage.loc[outage.index.isin(y.index[np.concatenate([v[-10:] for _,v in splits])]),"us10y"]=np.nan
    outage_features=build_features(outage,with_external=True).reindex(y.index)
    increments=daily.close.diff().abs().rolling(20).sum()
    trend=((daily.close-daily.close.shift(20)).abs()/increments).reindex(y.index)
    error_parts,curve_rows,fold_rows,drift_rows,stress=[],[],[],[],{}
    thread_rows=[]
    boundaries=[]
    for ex,(X,_,_) in inputs.items():
        stress[ex]={}
        for fold,(tr,val) in enumerate(splits,1):
            phase="initial" if fold<=3 else "follow-on"
            boundary=timing.close_utc.iloc[val[0]]
            assert mature_before(timing.iloc[tr],boundary).all()
            base,p=model_fit(X,y,tr,val)
            importance=base[-1].get_booster().get_score(importance_type="gain")
            top=max(importance,key=importance.get)
            samples=validation_frame(ex,fold,X,y,tr,val,p,fwd,trend,ages)
            samples["period"]=phase
            samples["label_end_utc"]=timing.label_end_utc.iloc[val].to_numpy()
            error_parts.append(samples)
            assert list(base[-1].feature_names_in_)==list(X.columns)
            reconstructed=build_features(aligned if ex=="B" else daily,with_external=ex=="B")
            rebuilt=reconstructed.loc[X.index[val],X.columns]
            np.testing.assert_array_equal(base.predict_proba(rebuilt),base.predict_proba(X.iloc[val]))
            train_prob=base.predict_proba(X.iloc[tr])[:,1]
            fold_rows.append(dict(experiment=ex,model="xgb",variant="robustness_replay",fold=fold,
                                  period=phase,train_start=str(X.index[tr[0]].date()),
                                  train_end=str(X.index[tr[-1]].date()),
                                  val_start=str(X.index[val[0]].date()),val_end=str(X.index[val[-1]].date()),
                                  n_train=len(tr),train_accuracy=metric(y.iloc[tr],train_prob>.5)["accuracy"],
                                  train_balanced_accuracy=metric(y.iloc[tr],train_prob>.5)["balanced_accuracy"],
                                  top_gain_feature=top,top_gain_share=importance[top]/sum(importance.values()),
                                  complexity=sum(tree.count("\n") for tree in base[-1].get_booster().get_dump()),
                                  **metric(y.iloc[val],p>.5),log_loss=log_loss(y.iloc[val],p)))
            if ex=="A":
                boundaries.append(dict(fold=fold,first_score_utc=boundary.isoformat(),
                    last_train_label_utc=timing.label_end_utc.iloc[tr].max().isoformat(),
                    last_scored_label_utc=timing.label_end_utc.iloc[val].max().isoformat()))
            for fraction in (.25,.50,.75,1.):
                ids=tr[-int(len(tr)*fraction):]
                fit,prob=(base,p) if fraction==1 else model_fit(X,y,ids,val)
                train=metric(y.iloc[ids],fit.predict_proba(X.iloc[ids])[:,1]>.5)
                test=metric(y.iloc[val],prob>.5)
                curve_rows.append(dict(experiment=ex,fold=fold,fraction=fraction,n_train=len(ids),
                                       train_accuracy=train["accuracy"],validation_accuracy=test["accuracy"],
                                       train_ba=train["balanced_accuracy"],validation_ba=test["balanced_accuracy"]))
            stress[ex].setdefault("baseline_curve",[]).extend(p)
            with threadpool_limits(limits=1):
                _,single=model_fit(X,y,tr,val,n_jobs=1)
            stress[ex].setdefault("threads_1",[]).extend(single)
            thread_rows.append(dict(experiment=ex,fold=fold,n=len(val),
                one_thread_ba=metric(y.iloc[val],single>.5)["balanced_accuracy"],
                two_thread_ba=metric(y.iloc[val],p>.5)["balanced_accuracy"],
                direction_flips=int(((single>.5)!=(p>.5)).sum()),
                max_abs_probability_change=float(np.max(np.abs(single-p)))))
            for variant,(drop,params) in stress_specs(X.columns,top).items():
                _,prob=model_fit(X.drop(**drop) if drop else X,y,tr,val,**params)
                stress[ex].setdefault(variant,[]).extend(prob)
            if ex=="B":
                for scenario,frame in (("delayed_3_sessions",stale),("us10y_outage",outage_features)):
                    live=frame.loc[X.index[val],X.columns]
                    eligible=np.isfinite(live).all(axis=1)
                    prob=base.predict_proba(live)[:,1]
                    stress[ex].setdefault(scenario+"_raw_xgb",[]).extend(prob)
                    stress[ex].setdefault(scenario+"_schema_eligible",[]).extend(eligible)
            train_x=X.iloc[tr]
            for c in X.columns:
                a,b=train_x[c],X[c].iloc[val]
                edges=np.unique(np.r_[-np.inf,a.quantile(np.arange(.1,1.,.1)),np.inf])
                pa=(np.histogram(a,edges)[0]+.5)/(len(a)+.5*(len(edges)-1))
                pb=(np.histogram(b,edges)[0]+.5)/(len(b)+.5*(len(edges)-1))
                drift_rows.append(dict(experiment=ex,fold=fold,feature=c,
                                       psi=float(((pb-pa)*np.log(pb/pa)).sum()),
                                       train_up=float(y.iloc[tr].mean()),test_up=float(y.iloc[val].mean())))
            print(f"{ex} fold {fold} done",flush=True)

    errors=pd.concat(error_parts,ignore_index=True)
    errors["year"]=errors.date.dt.year
    regime=[]
    for key in ("volatility","trend","movement","confidence_bin","external_stale","period"):
        regime.extend(dict(dimension=key,segment=row.pop(key),**row) for row in summary_records(errors,key))
    curves=pd.DataFrame(curve_rows)
    sensitivity,confirmed,outages=[],[],[]
    for ex,variants in stress.items():
        subset=errors[errors.experiment.eq(ex)].reset_index(drop=True)
        ba=metric(subset.actual,subset.predicted)["balanced_accuracy"]
        for variant,p in variants.items():
            if variant.endswith("_schema_eligible"):
                raw=np.array(variants[variant.replace("_schema_eligible","_raw_xgb")])
                mask=np.asarray(p,bool)
                outages.append(dict(experiment=ex,variant=variant,n=len(mask),eligible=int(mask.sum()),
                    hold=int((~mask).sum()),coverage=mask.mean(),**{
                    k:v for k,v in metric(subset.actual[mask],raw[mask]>.5).items() if k!="n"}))
                continue
            pred=np.asarray(p)>.5
            m=metric(subset.actual,pred)
            sensitivity.append(dict(experiment=ex,variant=variant,**m,ba_delta=m["balanced_accuracy"]-ba,
                **statistics(subset.assign(predicted=pred),comparator=subset.predicted)))
        # Two bounded capacity changes, motivated by prior large train/outer gaps.
        maturity=pd.to_datetime(subset.label_end_utc,utc=True)
        initial=(subset.fold<=3) & maturity.lt(timing.close_utc.iloc[later[0][0]])
        follow_on=subset.fold>3
        candidates=("baseline_curve","depth_3","rounds_300")
        choice=max(candidates,key=lambda name:metric(subset.actual[initial],
               (np.array(variants[name])>.5)[initial])["balanced_accuracy"])
        for name in candidates:
            forward=subset.loc[follow_on].reset_index(drop=True)
            pred=(np.array(variants[name])>.5)[follow_on]
            m=metric(forward.actual,pred)
            for length in (10,20):
                confirmed.append(dict(experiment=ex,variant=name,selected_on_initial=name==choice,
                    initial_ba=metric(subset.actual[initial],(np.array(variants[name])>.5)[initial])[
                        "balanced_accuracy"],follow_on_ba=m["balanced_accuracy"],
                    n_initial=int(initial.sum()),n_follow_on=len(forward),follow_on_ba_delta=m["balanced_accuracy"]-
                        metric(forward.actual,forward.predicted)["balanced_accuracy"],block_length=length,
                    **statistics(forward.assign(predicted=pred),comparator=forward.predicted,length=length)))
    sensitivity=pd.DataFrame(sensitivity)
    out.mkdir(parents=True,exist_ok=True)
    errors.to_csv(out/"error_analysis.csv",index=False)
    pd.DataFrame(regime).to_csv(out/"regime_performance.csv",index=False)
    pd.DataFrame(summary_records(errors,"year")).to_csv(out/"yearly_performance.csv",index=False)
    historical=pd.read_csv("fold_wise_comparison.csv")
    trials=pd.read_csv("hyperparameter_trials.csv")
    inner_acc={(r.experiment,r.model,r.outer_fold,r.trial):np.mean(
                  [s["val_accuracy"] for s in json.loads(r.inner_scores)])
               for r in trials.itertuples() if r.state=="complete"}
    historical["inner_accuracy"]=[inner_acc[r.experiment,r.model,r.fold,r.selected_trial]
                                   for r in historical.itertuples()]
    historical=historical.rename(columns={"val_accuracy":"accuracy","val_balanced_accuracy":"balanced_accuracy"})
    historical["period"]="historical_nested"
    pd.concat([historical,pd.DataFrame(fold_rows)],ignore_index=True).to_csv(out/"fold_stability.csv",index=False)
    for name,frame in (("learning",curves),("perturbations",sensitivity),("drift",pd.DataFrame(drift_rows)),
                       ("controlled",pd.DataFrame(confirmed)),("outages",pd.DataFrame(outages)),
                       ("threads",pd.DataFrame(thread_rows))):
        frame.to_csv(out/f"robustness_{name}.csv",index=False)
    plots(out,errors,curves,sensitivity)
    manifest=json.loads(Path("artifacts/frozen/v1/manifest.json").read_text())
    write_json(out/"final_leakage_audit.json",dict(
        audit_scope="pre-2026 development data and code/provenance only", cutoff=DEVELOPMENT_CUTOFF,
        target_alignment=dict(status="passed",sessions=len(y),horizon=3,source="original bounded broker sessions"),
        fold_maturity=boundaries,historical_fit_checks=checks,input_prefix_sha256=hashes,
        external_availability=availability,feature_parity=parity,
        training_only_scaling_and_selection=dict(status="reviewed",
            scaling="Estimator pipeline fit inside purged training/calibration partitions",
            selection="Fixed SRS schema; earlier rankers fitted on inner train, prior report documents outer selection",
            earlier_research_not_new_independent_test=True),
        holdout=dict(independent_snapshot_opened=False,independent_snapshot_scored=False,
            legacy_2026_independence="contaminated by documented earlier evaluation and legacy training",
            shipped_legacy_cutoff=manifest["training_data_cutoff"], legacy_model=manifest["best_model"],
            recommendation="Quarantine prospective sessions strictly after the last documented prior data access; preregister a fixed count, dates, artifact hashes and UTC outcomes before access."),
        inference=dict(status="research feature and probability parity passed; legacy deployment not certified",
            exact_tie_review="Research scores UP only above 0.50; inference and decision engine use UP on equality.",
            external_age_gate="Legacy predictor checks gold bar freshness, not each external observation age.",
            deployable_artifact_frozen=False),
        controlled_selection=dict(n_initial=confirmed[0]["n_initial"],
            first_confirmation_close_utc=timing.close_utc.iloc[later[0][0]].isoformat(),
            selector_last_label_utc=timing.label_end_utc.loc[
                timing.label_end_utc.lt(timing.close_utc.iloc[later[0][0]])].max().isoformat()),
        versions={n:version(n) for n in ("xgboost","scikit-learn","numpy","pandas")},
        bootstrap=dict(draws=DRAWS,primary_block_length=10,sensitivity_block_length=20,seed=SEED)))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("outputs/model_robustness"))
    args=parser.parse_args()
    with threadpool_limits(limits=2):
        run(args.out)
