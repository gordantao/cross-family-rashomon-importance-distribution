"""Bootstrap uncertainty for the top-k comparison scripts' holdout scores.

Shared by experiments/{express,falcon_cano,gdsc,staellert}/run_*_comparison.py
(imported as experiments.holdout_uncertainty; each script puts the repo root on
sys.path). Evaluation code, not RID, so it lives here rather than in rid/.

Each script scores every method's top-k features once on one outer holdout:
every evaluator in the panel is fit on the train rows and scored on the test
rows. compute_holdout_uncertainty refits those deterministic (seeded)
evaluators from the stored feature lists, checks that every refit reproduces
its stored holdout_score exactly, caches each evaluator's test-row outputs and
rescores them on bootstrap resamples of the test rows -- no refitting per
resample. Rows are drawn with replacement within each class (stratified, like
the scripts' stratified outer splits, so every resample keeps the test set's
class counts), or whole groups (e.g. EXPRESS patients, all their rows; not
stratified) when groups are given. Every method and evaluator is rescored on the
SAME resamples, which gives:

- a percentile CI per method x evaluator, and for the panel average (the mean of
  the evaluators' scores within each resample);
- paired method differences (score_a - score_b) per evaluator and for the
  average: the point difference, its percentile CI, and a two-sided bootstrap
  p-value 2 * min(P*(diff <= 0), P*(diff >= 0)), capped at 1.

A resample on which any score is undefined (raises ValueError or is not finite,
e.g. ROC-AUC on a grouped resample with one class) is skipped for every method
and counted (n_skipped). Stratification matters for macro-F1 with a tiny class
(Staellert's M phase has 3 test cells): unstratified, ~5% of resamples drop it
and macro-F1 then averages over fewer classes, which made the CIs bimodal. With
3 cells the M-class F1 is still very coarse, so read those CIs with care.
"""

from __future__ import annotations

import argparse
import logging
import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.metrics import get_scorer
from sklearn.utils.metaestimators import available_if

logger = logging.getLogger(__name__)

DEFAULT_N_BOOTSTRAPS = 2000
DEFAULT_CI_LEVEL = 0.95
_RESPONSE_METHODS = ("predict", "predict_proba", "decision_function")


class HoldoutScoreMismatch(ValueError):
    """A refit evaluator didn't reproduce the stored holdout score."""


def _ci_level_arg(value: str) -> float:
    """argparse type: a level in (0, 1), checked up front so a typo like 95 fails at
    startup rather than after hours of feature selection."""

    level = float(value)
    if not 0.0 < level < 1.0:
        raise argparse.ArgumentTypeError(f"must be in (0, 1), got {value}")
    return level


def add_holdout_ci_arguments(parser: argparse.ArgumentParser) -> None:
    """--holdout-ci-bootstraps / --holdout-ci-level. Neither changes any method's
    result, so neither is a checkpoint setting."""

    parser.add_argument(
        "--holdout-ci-bootstraps",
        type=int,
        default=DEFAULT_N_BOOTSTRAPS,
        help=(
            "Bootstrap resamples of the test rows for the holdout scores' CIs and paired "
            "method differences; 0 disables them. Rescores the fitted evaluators' "
            f"test-row outputs, no refitting. Not a checkpoint setting (default: {DEFAULT_N_BOOTSTRAPS})"
        ),
    )
    parser.add_argument(
        "--holdout-ci-level",
        type=_ci_level_arg,
        default=DEFAULT_CI_LEVEL,
        help=f"Percentile-interval level for those CIs. Not a checkpoint setting (default: {DEFAULT_CI_LEVEL})",
    )


class _CachedPredictions(ClassifierMixin, BaseEstimator):
    """A fitted classifier's outputs on the test rows, served by row position: a
    scorer called with X = row positions gets exactly the outputs the real
    estimator gave those rows, so any resample is rescored without re-predicting.
    Only the response methods the real estimator has are exposed (an SVC without
    probability=True has no predict_proba), so the scorer picks the same one."""

    def __init__(self, outputs: dict | None = None, classes: np.ndarray | None = None):
        self.outputs = outputs
        self.classes = classes

    @property
    def classes_(self):
        return self.classes

    def _lookup(self, name: str, positions) -> np.ndarray:
        return self.outputs[name][np.asarray(positions).ravel()]

    @available_if(lambda self: "predict" in self.outputs)
    def predict(self, X):
        return self._lookup("predict", X)

    @available_if(lambda self: "predict_proba" in self.outputs)
    def predict_proba(self, X):
        return self._lookup("predict_proba", X)

    @available_if(lambda self: "decision_function" in self.outputs)
    def decision_function(self, X):
        return self._lookup("decision_function", X)


def cache_test_outputs(estimator, X_test) -> _CachedPredictions:
    outputs = {name: getattr(estimator, name)(X_test) for name in _RESPONSE_METHODS if hasattr(estimator, name)}
    return _CachedPredictions(outputs=outputs, classes=estimator.classes_)


def resample_test_indices(
    n_rows: int, n_bootstraps: int, random_state: int, groups=None, strata=None
) -> list[np.ndarray]:
    """Bootstrap resamples of row positions 0..n_rows-1: rows with replacement
    (within each stratum when strata, one label per row, are given), or, with
    groups (one label per row), whole groups with replacement, each drawn group
    contributing all its rows (so a resample's size varies)."""

    rng = np.random.default_rng(random_state)
    if groups is None and strata is not None:
        strata = np.asarray(strata)
        if len(strata) != n_rows:
            raise ValueError(f"strata has {len(strata)} labels for {n_rows} rows")
        rows_of_stratum = [np.flatnonzero(strata == s) for s in np.unique(strata)]
        return [np.concatenate([rows[rng.integers(0, len(rows), size=len(rows))] for rows in rows_of_stratum])
                for _ in range(n_bootstraps)]
    if groups is None:
        return [rng.integers(0, n_rows, size=n_rows) for _ in range(n_bootstraps)]
    groups = np.asarray(groups)
    if len(groups) != n_rows:
        raise ValueError(f"groups has {len(groups)} labels for {n_rows} rows")
    unique_groups, group_of_row = np.unique(groups, return_inverse=True)
    rows_of_group = [np.flatnonzero(group_of_row == g) for g in range(len(unique_groups))]
    return [
        np.concatenate([rows_of_group[g] for g in rng.integers(0, len(unique_groups), size=len(unique_groups))])
        for _ in range(n_bootstraps)
    ]


def _safe_score(scorer, cached: _CachedPredictions, positions: np.ndarray, y: np.ndarray) -> float:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            score = float(scorer(cached, positions.reshape(-1, 1), y[positions]))
    except ValueError:
        return np.nan
    return score if np.isfinite(score) else np.nan


def _percentile_ci(values: np.ndarray, ci_level: float) -> tuple[float, float]:
    if values.size == 0:
        return np.nan, np.nan
    alpha = 1.0 - ci_level
    low, high = np.quantile(values, [alpha / 2.0, 1.0 - alpha / 2.0])
    return float(low), float(high)


def compute_holdout_uncertainty(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    method_feature_lists: dict[str, list[str]],
    evaluators: list[tuple],
    scoring: str,
    stored_scores: dict[str, dict[str, float]],
    n_bootstraps: int,
    ci_level: float,
    random_state: int,
    groups_test=None,
) -> dict:
    """CIs for every method x evaluator holdout score (and the panel average) and
    paired differences between methods, from bootstrap resamples of the test rows.

    evaluators is the scripts' panel, [(name, model_cls, model_kwargs)];
    stored_scores[method][evaluator] the holdout_score already reported. Raises
    HoldoutScoreMismatch if a refit evaluator doesn't reproduce its stored score
    exactly. Returns {"ci_columns": summary-row columns, "paired_differences":
    DataFrame, "info": settings and counts}; when n_bootstraps <= 0, no columns, no
    DataFrame (None) and info["status"] == "disabled".
    """

    if n_bootstraps <= 0:
        return {"ci_columns": {}, "paired_differences": None, "info": {"status": "disabled"}}
    if not 0.0 < ci_level < 1.0:
        raise ValueError(f"--holdout-ci-level must be in (0, 1), got {ci_level}")

    scorer = get_scorer(scoring)
    y = y_test.to_numpy()
    all_rows = np.arange(len(y))
    methods = list(method_feature_lists)
    evaluator_names = [name for name, _, _ in evaluators]

    cached: dict[str, dict[str, _CachedPredictions]] = {}
    point: dict[str, dict[str, float]] = {}
    mismatches = []
    for method, features in method_feature_lists.items():
        cached[method], point[method] = {}, {}
        for evaluator_name, model_cls, model_kwargs in evaluators:
            estimator = model_cls(**model_kwargs).fit(X_train[features], y_train)
            cached[method][evaluator_name] = cache_test_outputs(estimator, X_test[features])
            score = float(scorer(cached[method][evaluator_name], all_rows.reshape(-1, 1), y))
            stored = stored_scores[method][evaluator_name]
            if score != stored:
                mismatches.append(f"{method} [{evaluator_name}] refit {score!r} vs stored {stored!r}")
            point[method][evaluator_name] = score
    if mismatches:
        raise HoldoutScoreMismatch(
            "refit evaluators don't reproduce the stored holdout scores exactly ("
            + "; ".join(mismatches)
            + "). Rerun in the environment (platform and package versions) that produced them"
        )

    # Stratify by class unless resampling groups (a group's rows can span classes).
    resamples = resample_test_indices(len(y), n_bootstraps, random_state, groups_test,
                                      strata=y if groups_test is None else None)
    # boot[method][:, e] = evaluator e's score on each resample.
    boot = {method: np.full((n_bootstraps, len(evaluators)), np.nan) for method in methods}
    for b, positions in enumerate(resamples):
        for method in methods:
            for e, evaluator_name in enumerate(evaluator_names):
                boot[method][b, e] = _safe_score(scorer, cached[method][evaluator_name], positions, y)
    valid = np.all([np.isfinite(boot[method]).all(axis=1) for method in methods], axis=0)
    n_valid = int(valid.sum())
    if n_valid < n_bootstraps:
        logger.warning(f"[holdout-ci] {n_bootstraps - n_valid}/{n_bootstraps} resamples had an undefined "
                       f"{scoring} score and were skipped")

    # Per method: one column per evaluator plus "avg", over the valid resamples.
    keys = evaluator_names + ["avg"]
    samples = {
        method: np.column_stack([boot[method][valid], boot[method][valid].mean(axis=1)]) for method in methods
    }
    points = {method: [point[method][e] for e in evaluator_names] for method in methods}
    points = {method: values + [float(np.mean(values))] for method, values in points.items()}

    ci_columns = {}
    for method in methods:
        for k, key in enumerate(keys):
            low, high = _percentile_ci(samples[method][:, k], ci_level)
            suffix = "_avg" if key == "avg" else f"__{key}"
            ci_columns[f"{method}_holdout_ci_low{suffix}"] = low
            ci_columns[f"{method}_holdout_ci_high{suffix}"] = high

    rows = []
    for method_a, method_b in combinations(methods, 2):
        for k, key in enumerate(keys):
            diffs = samples[method_a][:, k] - samples[method_b][:, k]
            low, high = _percentile_ci(diffs, ci_level)
            p_value = (min(1.0, 2.0 * min(np.mean(diffs <= 0), np.mean(diffs >= 0)))
                       if diffs.size else np.nan)
            rows.append({
                "evaluator": key,
                "method_a": method_a,
                "method_b": method_b,
                "score_a": points[method_a][k],
                "score_b": points[method_b][k],
                "diff": points[method_a][k] - points[method_b][k],
                "diff_ci_low": low,
                "diff_ci_high": high,
                "p_value_bootstrap": float(p_value),
            })
    paired = pd.DataFrame(rows)

    info = {
        "status": "ok",
        "scoring": scoring,
        "n_bootstraps": int(n_bootstraps),
        "n_valid": n_valid,
        "n_skipped": int(n_bootstraps - n_valid),
        "ci_level": float(ci_level),
        "random_state": int(random_state),
        "resampling_unit": "row_stratified_by_class" if groups_test is None else "group",
        "n_test_rows": int(len(y)),
        "n_test_groups": None if groups_test is None else int(pd.Series(groups_test).nunique()),
    }
    paired["n_valid"] = n_valid
    paired["ci_level"] = float(ci_level)
    ci_columns.update({
        "holdout_ci_level": float(ci_level),
        "holdout_ci_n_bootstraps": int(n_bootstraps),
        "holdout_ci_n_valid": n_valid,
        "holdout_ci_resampling_unit": info["resampling_unit"],
    })
    return {"ci_columns": ci_columns, "paired_differences": paired, "info": info}


def holdout_uncertainty_or_skip(label: str, **kwargs) -> dict:
    """compute_holdout_uncertainty for a script's combined outputs: a stored score
    the refit evaluators don't reproduce is logged loudly and leaves the CIs out
    (info["status"] == "point_score_mismatch") instead of stopping the run, since
    the CIs would then describe different fits than the reported scores."""

    try:
        result = compute_holdout_uncertainty(**kwargs)
    except HoldoutScoreMismatch as exc:
        logger.error(f"[holdout-ci] {label}: {exc}. Leaving the holdout CIs and paired differences out.")
        return {"ci_columns": {}, "paired_differences": None,
                "info": {"status": "point_score_mismatch", "error": str(exc)}}
    if result["info"]["status"] == "ok":
        log_holdout_uncertainty(result, list(kwargs["method_feature_lists"]))
    return result


def log_holdout_uncertainty(result: dict, methods: list[str]) -> None:
    info = result["info"]
    logger.info(f"[holdout-ci] {info['ci_level']:.0%} bootstrap CIs over {info['n_valid']}/{info['n_bootstraps']} "
                f"valid resamples (by {info['resampling_unit']}):")
    columns = result["ci_columns"]
    for method in methods:
        logger.info(f"       {method} avg: [{columns[f'{method}_holdout_ci_low_avg']:.4f}, "
                    f"{columns[f'{method}_holdout_ci_high_avg']:.4f}]")
    paired = result["paired_differences"]
    for _, row in paired[paired["evaluator"] == "avg"].iterrows():
        logger.info(f"       {row['method_a']} - {row['method_b']} (avg): {row['diff']:+.4f} "
                    f"[{row['diff_ci_low']:+.4f}, {row['diff_ci_high']:+.4f}] p={row['p_value_bootstrap']:.3f}")


PAIRED_DIFFERENCES_FILE = "holdout_paired_differences.csv"


def collect_paired_differences(paths) -> pd.DataFrame | None:
    """Concatenate the per-task paired-difference CSVs that exist (each already
    carries its task column), or None if there are none."""

    frames = [pd.read_csv(path) for path in paths if path.exists()]
    return pd.concat(frames, ignore_index=True) if frames else None
