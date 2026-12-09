import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

MODELS = ("HGB", "RF", "GLM")
FEATURES = ["wc_elev_m"] + [f"wc_bio{i:02d}" for i in range(1, 20) if i != 10]


def select_predictors(fit):
    initial = [f for f in FEATURES if fit[f].nunique() > 1]
    if not initial:
        raise ValueError("No non-constant predictor on training records")
    x = fit[initial].to_numpy(float)
    z = (x - x.mean(axis=0)) / x.std(axis=0)
    gram = z.T @ z / len(z)
    active = list(range(len(initial)))
    while len(active) > 1:
        r = gram[np.ix_(active, active)]
        vif = []
        for i in range(len(active)):
            mask = np.arange(len(active)) != i
            predictors = r[np.ix_(mask, mask)]
            cross = r[mask, i]
            beta = np.linalg.lstsq(predictors, cross, rcond=1e-12)[0]
            residual = r[i, i] - 2 * (beta @ cross) + beta @ predictors @ beta
            vif.append(np.inf if residual <= 1e-12 else max(1.0, r[i, i] / residual))
        worst = max(vif)
        if worst <= 10:
            break
        active.pop(np.flatnonzero(np.isclose(vif, worst, rtol=1e-9, atol=0))[-1])
    return [initial[i] for i in active]


def train(name, fit, columns, settings, seed):
    x, y = fit[columns].to_numpy(float), fit.Response.to_numpy(int)
    if name == "HGB":
        params = settings["HGB"]
        estimator = HistGradientBoostingClassifier(
            **params, l2_regularization=.05, early_stopping=False, random_state=seed
        )
        return estimator.fit(x, y, sample_weight=compute_sample_weight("balanced", y))
    if name == "RF":
        estimator = RandomForestClassifier(
            **settings["RF"], class_weight="balanced_subsample", n_jobs=1, random_state=seed
        )
        return estimator.fit(x, y)
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", solver="lbfgs", random_state=seed),
    ).fit(x, y)


def binary_metrics(y, scores, threshold):
    decisions = scores >= threshold
    sensitivity = decisions[y == 1].mean()
    specificity = (~decisions[y == 0]).mean()
    return dict(roc_auc=roc_auc_score(y, scores), pr_auc=average_precision_score(y, scores),
                tss=sensitivity + specificity - 1, sensitivity=sensitivity, specificity=specificity)


def calibration(y, scores, training_y, training_scores):
    logistic = LogisticRegression().fit(training_scores[:, None], training_y)
    isotonic = IsotonicRegression(out_of_bounds="clip").fit(training_scores, training_y)
    paths = {
        "raw": scores,
        "logistic": logistic.predict_proba(scores[:, None])[:, 1],
        "isotonic": isotonic.predict(scores),
    }
    return [
        dict(calibration=name, brier=brier_score_loss(y, p), log_loss=log_loss(y, p, labels=[0, 1]))
        for name, p in paths.items()
    ]


def run_partition(table, assignment, tag, settings, seed):
    spatial = tag.startswith("spatial_")
    design = "spatial" if spatial else "loro"
    y = table.Response.to_numpy(int)
    splits = []
    if set(assignment) != {0, 1, 2, 3}:
        raise ValueError(f"{tag} requires one outer and three inner groups")
    for part in (1, 2, 3, 0):
        held, fit = assignment == part, (assignment != 0) & (assignment != part)
        if (part or spatial) and set(table.loc[fit, "SpatialBlockID"]) & set(table.loc[held, "SpatialBlockID"]):
            raise ValueError(f"Overlapping physical blocks in {tag} split {part}")
        if set(y[fit]) != {0, 1} or set(y[held]) != {0, 1}:
            raise ValueError(f"Both classes must occur in {tag} split {part}")
        splits.append((fit, held, select_predictors(table.loc[fit])))
    outer_fit, outer_held, features = splits[-1]
    rows, fitted, calibrated = [], {}, []
    for name in MODELS:
        oof_scores, oof_labels = [], []
        for fit, held, columns in splits[:-1]:
            learner = train(name, table.loc[fit], columns, settings, seed)
            oof_scores.append(learner.predict_proba(table.loc[held, columns].to_numpy(float))[:, 1])
            oof_labels.append(y[held])
        inner_scores, inner_y = np.concatenate(oof_scores), np.concatenate(oof_labels)
        fpr, tpr, cuts = roc_curve(inner_y, inner_scores)
        threshold = cuts[np.argmax(np.where(np.isfinite(cuts), tpr - fpr, -np.inf))]
        model = train(name, table.loc[outer_fit], features, settings, seed)
        scores = model.predict_proba(table.loc[outer_held, features].to_numpy(float))[:, 1]
        context = dict(design=design, partition=tag, model=name)
        rows.append(dict(**context, validation_n=int(outer_held.sum()), threshold=threshold,
                         **binary_metrics(y[outer_held], scores, threshold)))
        for row in calibration(y[outer_held], scores, inner_y, inner_scores):
            calibrated.append(dict(**context, **row))
        if spatial:
            fitted[name] = dict(model=model, threshold=float(threshold), features=features)
    return rows, fitted, calibrated


def main(design=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("samples", type=Path)
    parser.add_argument("roster", type=Path)
    parser.add_argument("settings", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    samples = pd.read_csv(args.samples, dtype={"SampleID": str}, float_precision="round_trip").set_index("SampleID")
    roster = pd.read_csv(args.roster, dtype={"SampleID": str}).set_index("SampleID")
    config = json.loads(args.settings.read_text())
    partitions = config["partitions"]
    if not samples.index.is_unique or not roster.index.is_unique or not samples.index.equals(roster.index):
        raise ValueError("Sample identifiers and order must match the validation roster")
    if not np.isfinite(samples[FEATURES].to_numpy(float)).all():
        raise ValueError("All candidate predictors must be finite on the analysis cohort")
    if design is not None:
        prefix = design + "_"
        partitions = {tag: params for tag, params in partitions.items() if tag.startswith(prefix)}
        roster = roster.loc[:, roster.columns.str.startswith(prefix)]
        if not partitions:
            raise ValueError(f"No {design} partitions in the settings")
    if set(partitions) != set(roster):
        raise ValueError("The settings and roster must use the same partition names")
    output = args.output if design is None else args.output / design
    output.mkdir(parents=True, exist_ok=True)
    summary, calibration_rows = [], []
    models = {name: [] for name in MODELS}
    with threadpool_limits(limits=1):
        for tag in sorted(partitions):
            rows, fitted, calibrated = run_partition(
                samples, roster[tag].to_numpy(), tag, partitions[tag], config["seed"]
            )
            summary.extend(rows)
            calibration_rows.extend(calibrated)
            for name, model in fitted.items():
                models[name].append(model)
    frame = pd.DataFrame(summary)
    frame.to_csv(output / "partition_validation.csv", index=False)
    frame.groupby(["design", "model"])[["roc_auc", "pr_auc", "tss"]].mean().to_csv(
        output / "validation_summary.csv"
    )
    pd.DataFrame(calibration_rows).to_csv(output / "calibration_summary.csv", index=False)
    if design != "loro":
        joblib.dump(models, output / "projection_models.joblib", compress=2)


if __name__ == "__main__":
    main()
