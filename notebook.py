# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # The Harbor group's list
# MAGIC Follow CHALLENGE.md. These headings are a starting point; implement and check each stage yourself.
# MAGIC
# MAGIC Use the assigned serverless Python 3.12 environment. It supplies Spark, MLflow and scikit-learn.
# MAGIC Check the runtime, install SHAP, then restart Python before setup.

# COMMAND ----------

import sys

if sys.version_info[:2] != (3, 12):
    raise RuntimeError(f"Select the assigned serverless Python 3.12 environment, then rerun. Current: {sys.version}")

# COMMAND ----------

# MAGIC %pip install shap==0.49.1

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# Given browser setup
import hashlib
from pathlib import Path

INPUT_SCHEMA = "training.to6_challenge4_inputs"
CLOSED_TABLE = f"{INPUT_SCHEMA}.closed_returns"
NEW_TABLE = f"{INPUT_SCHEMA}.new_returns"
workspace_user = spark.sql("SELECT current_user() AS username").first()["username"]
EXPERIMENT = f"/Users/{workspace_user}/week-04-challenge"  # your MLflow experiment for this task
OUTPUT_SCHEMA = "training.to6_c4_" + hashlib.sha256(workspace_user.encode("utf-8")).hexdigest()[:12]  # if you save tables
# This notebook's own folder, found when the cell runs: no path is typed into this file, so none is pushed.
_notebook_path = dbutils.notebook.entry_point.getDbutils().notebook().getContext().notebookPath().get()
TASK_ROOT = Path("/Workspace" + _notebook_path).parent
OUTPUTS = TASK_ROOT / "outputs"  # your exports go here
print({"closed": CLOSED_TABLE, "new": NEW_TABLE, "output_schema": OUTPUT_SCHEMA,
       "outputs": "outputs/ beside this notebook"})

# COMMAND ----------

# MAGIC %md
# MAGIC ## 1. Know the group's result
# MAGIC See CHALLENGE.md, outcome 1, and rule 4.

# COMMAND ----------

# DBTITLE 1,Outcome 1: label, counts, baseline
# Outcome 1: know the group's result. What the label records, its counts, and the accuracy to beat.
import pandas as pd

# Fixed inputs: the supplied tables are read at pinned Delta versions (see History in Catalog Explorer).
CLOSED_VERSION, NEW_VERSION, SEED = 34, 13, 42
CAPACITY_RATE = 4 / 100  # rule 7: examiners open about 4 returns for every 100 scored

closed_df = (
    spark.read.option("versionAsOf", CLOSED_VERSION).table(CLOSED_TABLE)
    .orderBy("return_id").toPandas()
)
new_df = (
    spark.read.option("versionAsOf", NEW_VERSION).table(NEW_TABLE)
    .orderBy("return_id").toPandas()
)
print(f"Read closed_returns version {CLOSED_VERSION} ({len(closed_df)} rows) and "
      f"new_returns version {NEW_VERSION} ({len(new_df)} rows), ordered by return_id.")

# Rule 4: a result is only a closed examination's result; an empty exam_result is neither outcome.
# Rule 5: learn from tax years 2020 to 2022, judge on 2023, list from 2024.
def eligible_pool(df, years):
    pool = df[df.tax_year.isin(years) & df.exam_result.isin(["change", "no change"])]
    return pool.set_index("return_id").sort_index()

train_pool = eligible_pool(closed_df, [2020, 2021, 2022])
holdout_pool = eligible_pool(closed_df, [2023])
list_pool = new_df.set_index("return_id").sort_index()

print("\nexam_result counts by tax_year (an empty result means the examination had not closed):")
print(closed_df.groupby(["tax_year", "exam_result"], dropna=False).size().rename("returns").to_string())

label_counts = train_pool.exam_result.value_counts()
print(f"\nLabel in the learning years 2020-2022 ({len(train_pool)} closed-result returns): {label_counts.to_dict()}")

# Baseline: the majority class of the learning years, measured on the 2023 holdout.
baseline_label = label_counts.idxmax()
ACCURACY_TO_BEAT = float((holdout_pool.exam_result == baseline_label).mean())
print(f"\nBaseline: the majority class is '{baseline_label}' "
      f"({label_counts[baseline_label]} of {len(train_pool)} learning returns, "
      f"{label_counts[baseline_label] / len(train_pool):.3f} share).")
print(f"Always answering '{baseline_label}' scores {ACCURACY_TO_BEAT:.3f} on the {len(holdout_pool)} "
      f"closed-result 2023 returns. Every candidate must beat this accuracy.")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 2. Choose what the model may learn from
# MAGIC See CHALLENGE.md, outcome 2, and rules 1 to 3.

# COMMAND ----------

# DBTITLE 1,Outcome 2: feature choice
# Outcome 2: choose what the model may learn from. Rules 1 to 3; sources, reasons and timing.
import numpy as np

# Kept: every source field is on the return or in the group's filing records before the return is scored (rule 1).
FEATURE_SOURCES = {
    "wages_amt": "Form 1040 body, when filed",
    "wages_prior_year_amt": "the filer's previous-year Form 1040 body",
    "agi_amt": "Form 1040 body, when filed",
    "deduction_amt": "Form 1040 body, when filed",
    "total_tax_amt": "Form 1040 body, when filed",
    "withholding_amt": "Form 1040 body, when filed; empty where the extract holds no amount",
    "prior_year_amended": "the group's filing records, before this year's return is filed",
}
# Left out, one line each:
LEFT_OUT = {
    "return_id": "the return's identifier, not an attribute of the return's numbers",
    "tax_year": "defines the split (rule 5), and a scored year like 2024 is unseen in the learning years",
    "filer_zip": "identifies where the filer lives; the course's need-to-know rule (rule 2)",
    "synthetic_group": "for the question about groups only; never a feature (rule 3)",
    "posted_adjustment_amt": "written by the case system the day a case closes, so not known when a return is scored (rule 1)",
    "exam_result": "the label itself",
}


def build_features(pool, withholding_median):
    """The feature table the model may learn from, one row per return, in the pool's order.

    An empty withholding amount and a true zero stay different: the amount is filled with the
    learning-years' median and `withholding_missing` marks which rows were empty.
    """
    out = pd.DataFrame(index=pool.index)
    for col in FEATURE_SOURCES:
        if col == "withholding_amt":
            out["withholding_missing"] = pool[col].isna().astype(int)
            out["withholding_amt"] = pool[col].fillna(withholding_median)
        else:
            out[col] = pool[col]
    # Ratios an examiner reads on a return; agi_amt and wages_prior_year_amt are never 0 in these tables.
    out["wage_growth"] = pool["wages_amt"] / pool["wages_prior_year_amt"] - 1.0
    out["deduction_share"] = pool["deduction_amt"] / pool["agi_amt"]
    out["tax_share"] = pool["total_tax_amt"] / pool["agi_amt"]
    return out


FEATURE_COLUMNS = list(build_features(train_pool, 0.0).columns)
print("Features kept, with source and timing:")
for col, source in FEATURE_SOURCES.items():
    print(f"  {col}: {source}")
print("Engineered from kept fields: wage_growth, deduction_share, tax_share; "
      "withholding_missing keeps an empty amount apart from a true zero.")
print("\nFeatures left out, one line each:")
for col, reason in LEFT_OUT.items():
    print(f"  {col}: {reason}")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 3. Train and record two candidates
# MAGIC See CHALLENGE.md, outcome 3, and rules 5 and 6.
# MAGIC Record each candidate as its own run in `EXPERIMENT`. Call the helper below after logging both final runs' metrics.

# COMMAND ----------

# DBTITLE 1,Outcome 3: two MLflow candidate runs
# Outcome 3: train and record two candidates of different model types, each as its own MLflow run.
import mlflow
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

WITHHOLDING_MEDIAN = float(train_pool["withholding_amt"].median())  # learned from the learning years only
X_train = build_features(train_pool, WITHHOLDING_MEDIAN)
X_holdout = build_features(holdout_pool, WITHHOLDING_MEDIAN)
y_train = (train_pool.exam_result == "change").astype(int)
y_holdout = (holdout_pool.exam_result == "change").astype(int)

# Rule 7: count the hundreds on the returns the list is read from.
HOLDOUT_CAPACITY = int(len(holdout_pool) * CAPACITY_RATE)  # 40 of the 1000 closed-result 2023 returns
LIST_CAPACITY = int(len(list_pool) * CAPACITY_RATE)         # 20 of the 500 new returns

# Tie rule: score descending, then return_id ascending. The list never holds more returns than the capacity.
def rank_and_flag(scores, return_ids, capacity):
    order = (
        pd.DataFrame({"return_id": list(return_ids), "change_score": list(scores)})
        .sort_values(["change_score", "return_id"], ascending=[False, True], kind="mergesort")
        .reset_index(drop=True)
    )
    cutoff = float(order.loc[capacity - 1, "change_score"])  # the capacity threshold (rule 7)
    order["selected"] = 0
    order.loc[: capacity - 1, "selected"] = 1
    return order, cutoff


def positive_scores(model, X):
    """The positive-class (change) probability at full precision, from the arrays used to evaluate or serve."""
    estimator = model.steps[-1][1] if hasattr(model, "steps") else model
    change_index = list(estimator.classes_).index(1)
    return model.predict_proba(X)[:, change_index]


def capacity_metrics(order, actual_by_id):
    """Confusion counts, precision, recall and accuracy for a candidate's final flags on the holdout."""
    selected = order["selected"].astype(int)
    actual = order["return_id"].map(actual_by_id).astype(int)
    tp = int(((selected == 1) & (actual == 1)).sum())
    fp = int(((selected == 1) & (actual == 0)).sum())
    fn = int(((selected == 0) & (actual == 1)).sum())
    tn = int(((selected == 0) & (actual == 0)).sum())
    return {
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "accuracy": (tp + tn) / len(order),
    }


actual_holdout = y_holdout.to_dict()

CANDIDATE_SPECS = {
    "logreg": (
        "logistic regression on standardized features",
        Pipeline([("scaler", StandardScaler()),
                  ("clf", LogisticRegression(max_iter=1000, random_state=SEED))]),
    ),
    "tree": (
        "decision tree on the raw feature values",
        DecisionTreeClassifier(max_depth=5, min_samples_leaf=20, random_state=SEED),
    ),
}

mlflow.set_experiment(EXPERIMENT)  # the experiment the setup cell names; each candidate is recorded here
candidates = {}
for name, (description, model) in CANDIDATE_SPECS.items():
    model.fit(X_train, y_train)
    scores_holdout = positive_scores(model, X_holdout)
    order, cutoff = rank_and_flag(scores_holdout, holdout_pool.index.values, HOLDOUT_CAPACITY)
    metrics = capacity_metrics(order, actual_holdout)
    with mlflow.start_run(run_name=f"candidate-{name}") as run:
        mlflow.log_params({
            "candidate": name,
            "model": description,
            "settings": str(model),
            "split": f"learn 2020-2022 closed ({len(train_pool)}), judge 2023 closed ({len(holdout_pool)}), list 2024 ({len(list_pool)})",
            "measure": f"final 2023 flags: top {HOLDOUT_CAPACITY} of {len(holdout_pool)} by score; accuracy must beat {ACCURACY_TO_BEAT:.3f}",
            "features": ",".join(FEATURE_COLUMNS),
            "inputs": f"closed_returns version {CLOSED_VERSION}, new_returns version {NEW_VERSION}",
            "seed": str(SEED),
            "tie_rule": "score descending, then return_id ascending",
            "threshold": f"capacity cutoff: the score of the {HOLDOUT_CAPACITY}th of {len(holdout_pool)} scored 2023 returns",
        })
        mlflow.log_metrics({**metrics, "baseline_accuracy": ACCURACY_TO_BEAT})
    candidates[name] = {
        "model": model, "run_id": run.info.run_id, "description": description,
        "holdout_order": order, "holdout_cutoff": cutoff, "metrics": metrics,
    }
    print(f"candidate-{name}: run_id={run.info.run_id} tn={metrics['tn']} fp={metrics['fp']} "
          f"fn={metrics['fn']} tp={metrics['tp']} precision={metrics['precision']:.4f} "
          f"recall={metrics['recall']:.4f} accuracy={metrics['accuracy']:.4f} "
          f"(baseline {ACCURACY_TO_BEAT:.4f}; two 'resolving tags' warnings are normal)")

# COMMAND ----------

# Given: export just this execution's two MLflow runs. Call after both are finished.
import mlflow
import pandas as pd


def export_candidate_runs(first_run_id, second_run_id):
    experiment = mlflow.get_experiment_by_name(EXPERIMENT)
    if experiment is None or first_run_id == second_run_id:
        raise ValueError("Use two distinct finished runs from this experiment.")
    rows = []
    for run_id in (first_run_id, second_run_id):
        run = mlflow.get_run(run_id)
        if run.info.status != "FINISHED" or run.info.experiment_id != experiment.experiment_id:
            raise ValueError("A candidate run is unfinished or belongs to another experiment.")
        row = {"run_id": run_id, "run_name": run.data.tags.get("mlflow.runName")}
        row.update({f"params.{k}": v for k, v in run.data.params.items()})
        row.update({f"metrics.{k}": v for k, v in run.data.metrics.items()})
        rows.append(row)
    OUTPUTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(OUTPUTS / "runs.csv", index=False)

# COMMAND ----------

# DBTITLE 1,Export the two candidate runs
# Write outputs/runs.csv from this execution's two candidate runs, using the given export helper above.
export_candidate_runs(candidates["logreg"]["run_id"], candidates["tree"]["run_id"])
print(pd.read_csv(OUTPUTS / "runs.csv").to_string())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 4. Set the group's list
# MAGIC See CHALLENGE.md, outcome 4, and rule 7.

# COMMAND ----------

# DBTITLE 1,Outcome 4: choose, threshold, list, exports
# Outcome 4: set the group's list. Which error costs more, the candidate, the threshold, the list.

# Compare the candidates from what their runs recorded, beside the accuracy they must beat.
run_comparison = pd.DataFrame(
    {name: mlflow.get_run(candidates[name]["run_id"]).data.metrics for name in candidates}
).T[["tn", "fp", "fn", "tp", "precision", "recall", "accuracy"]]
run_comparison["baseline_accuracy"] = ACCURACY_TO_BEAT
print(f"Candidates on the {len(holdout_pool)} closed-result 2023 returns, "
      f"at the capacity threshold (top {HOLDOUT_CAPACITY}):")
print(run_comparison.to_string())

# Which error costs more for this group: a change nobody opens (a false negative). It leaves the tax
# as filed, the yearly report counts it as missed, and nothing later fixes it. A no-change examination
# costs about six examiner hours and letters the taxpayer answers for nothing, but the group opens the
# same number of returns either way, because rule 7 fixes the list at the group's capacity. With the
# list size fixed, the model can only choose which returns fill the slots, so the candidate that
# catches more true changes per opened slot serves the group best: recall first, then precision.
chosen = max(candidates, key=lambda n: (candidates[n]["metrics"]["recall"], candidates[n]["metrics"]["precision"]))
CHOSEN_RUN_ID = candidates[chosen]["run_id"]
print(f"\nChosen candidate: candidate-{chosen} (run {CHOSEN_RUN_ID}), because a missed change costs "
      f"this group more and it caught the most changes per opened slot.")

# The threshold is the group's capacity (rule 7), not a stricter cutoff. The comparison below shows,
# on the 2023 results, what a shorter list (top 20 of 1000, half the capacity) would change: it trades
# away true changes the examiners could still have opened for fewer no-change openings, and the group
# saves nothing by shortening its own list.
strict_capacity = int(len(holdout_pool) * 2 / 100)  # 20 of 1000: a shorter list than the capacity
strict_order, strict_cutoff = rank_and_flag(
    positive_scores(candidates[chosen]["model"], X_holdout),
    holdout_pool.index.values, strict_capacity,
)
strict_metrics = capacity_metrics(strict_order, actual_holdout)
cap_metrics = candidates[chosen]["metrics"]
print(f"A shorter list (top {strict_capacity} of {len(holdout_pool)}) would give "
      f"tp={strict_metrics['tp']} fp={strict_metrics['fp']} fn={strict_metrics['fn']} "
      f"precision={strict_metrics['precision']:.3f} recall={strict_metrics['recall']:.3f}, against the "
      f"capacity cutoff's tp={cap_metrics['tp']} fp={cap_metrics['fp']} fn={cap_metrics['fn']} "
      f"precision={cap_metrics['precision']:.3f} recall={cap_metrics['recall']:.3f}. Reported "
      f"separately; the list stays at capacity.")

# Write outputs/holdout_predictions.csv: one row per eligible 2023 return per candidate, straight from
# the arrays used for evaluation, at full score precision.
holdout_rows = []
for name, info in candidates.items():
    for row in info["holdout_order"].itertuples(index=False):
        holdout_rows.append({
            "run_id": info["run_id"], "return_id": row.return_id, "change_score": row.change_score,
            "selected": int(row.selected), "actual_change": int(actual_holdout[row.return_id]),
        })
holdout_predictions = pd.DataFrame(holdout_rows)
holdout_predictions.to_csv(OUTPUTS / "holdout_predictions.csv", index=False)
print(f"\nWrote outputs/holdout_predictions.csv: {len(holdout_predictions)} rows "
      f"({holdout_predictions.run_id.nunique()} candidates x {len(holdout_pool)} returns).")

# Score the 2024 returns with the chosen candidate and give the group its list (rule 7: 20 of 500).
chosen_model = candidates[chosen]["model"]
X_2024 = build_features(list_pool, WITHHOLDING_MEDIAN)
list_order, list_cutoff = rank_and_flag(
    positive_scores(chosen_model, X_2024), list_pool.index.values, LIST_CAPACITY
)
list_order[["return_id", "change_score", "selected"]].to_csv(OUTPUTS / "new_returns_list.csv", index=False)
print(f"Wrote outputs/new_returns_list.csv: {len(list_order)} returns, {int(list_order.selected.sum())} "
      f"on the list; top of the list {list_order.loc[0, 'return_id']} "
      f"(score {list_order.loc[0, 'change_score']:.6f}, cutoff {list_cutoff:.6f}).")

# The notebook-generated check table for the report.
def capacity_row(stage, candidate, order, capacity, cutoff, run_id):
    return {
        "stage": stage, "candidate": candidate, "run_id": run_id, "batch_size": len(order),
        "capacity": capacity, "capacity_score_cutoff": cutoff,
        "strictly_above_cutoff": int((order.change_score > cutoff).sum()),
        "equal_to_cutoff": int((order.change_score == cutoff).sum()),
        "flagged": int(order.selected.sum()),
    }

check_rows = [{
    "stage": "baseline", "candidate": f"majority class ({baseline_label})", "run_id": "",
    "batch_size": f"learn {len(train_pool)} (2020-2022) / measure {len(holdout_pool)} (2023)",
    "capacity": "", "capacity_score_cutoff": "", "strictly_above_cutoff": "", "equal_to_cutoff": "",
    "flagged": "", "accuracy": f"{ACCURACY_TO_BEAT:.3f}",
}]
for name, info in candidates.items():
    check_rows.append(capacity_row("2023 holdout", f"candidate-{name}", info["holdout_order"],
                                    HOLDOUT_CAPACITY, info["holdout_cutoff"], info["run_id"]))
check_rows.append(capacity_row("2024 list", f"candidate-{chosen}", list_order,
                                LIST_CAPACITY, list_cutoff, CHOSEN_RUN_ID))
check_table = pd.DataFrame(check_rows)
check_table.to_csv(OUTPUTS / "check_table.csv", index=False)
print("\nCheck table (also written to outputs/check_table.csv):")
print(check_table.to_string())

# COMMAND ----------

# MAGIC %md
# MAGIC ## 5. Make the list defensible
# MAGIC See CHALLENGE.md, outcome 5, and rules 3 and 8.
# MAGIC The given cell below shows each feature’s contribution for one return, for either model type: call
# MAGIC `pushes(model, X_train, X_return)` with your chosen model (or its pipeline), the training rows
# MAGIC it learned from, and a one-row table for the return. Read the unit it prints before you
# MAGIC write a number: a logistic regression's pushes are in log-odds, a tree's in score.
# MAGIC
# MAGIC For example, if your 2024 feature table is indexed by return ID, take the top return
# MAGIC from your final list and pass `X_2024.loc[[top_return_id], X_train.columns]` as the one-row
# MAGIC input. Use the same feature columns and order as during training.
# MAGIC
# MAGIC SHAP comes from the `%pip install shap` cell at the top. Each call prints a line that starts
# MAGIC "Background dataset has … Subsampling to 100": it is normal.

# COMMAND ----------

# Given: each feature's push on one return's output, from SHAP, for a logistic regression or a tree.
import pandas as pd

try:
    import shap
except ImportError:
    raise ImportError("Run the pinned %pip install cell at the top, then the restartPython cell. "
                      "Rerun setup and your model cells before this cell.")


def pushes(model, X_train: pd.DataFrame, X_return: pd.DataFrame, *, change_label=None) -> pd.DataFrame:
    """How far each feature moved X_return's output from that of a return with average values.

    model: a fitted LogisticRegression or DecisionTreeClassifier, or a Pipeline ending in one.
    X_train: the training features. X_return: one row with the same columns in the same order.
    A pipeline must preserve the feature names and order (for example, a StandardScaler).
    For a different label encoding, pass the fitted class that means change as change_label.
    """
    if len(X_return) != 1 or not X_return.columns.equals(X_train.columns):
        raise ValueError("Supply one return with the training features in the same order.")
    steps = getattr(model, "steps", None)
    estimator = steps[-1][1] if steps else model
    classes = list(estimator.classes_)
    if change_label is None:
        change_label = "change" if "change" in classes else 1
    if len(classes) != 2 or change_label not in classes:
        raise ValueError("Supply a binary classifier and set change_label to the class that means change.")
    change_index = classes.index(change_label)

    background, row = X_train, X_return
    if steps and len(steps) > 1:
        preprocessing = model[:-1]
        if (not hasattr(preprocessing, "get_feature_names_out")
                or list(preprocessing.get_feature_names_out()) != list(X_train.columns)):
            raise ValueError("For transformed features, call pushes with the final estimator and the "
                             "transformed training and return DataFrames, labelled with their output features.")
        background = preprocessing.transform(X_train)
        row = preprocessing.transform(X_return)

    if hasattr(estimator, "coef_"):
        # Binary logistic coefficients explain classes_[1]; the other class has opposite log-odds.
        values, unit = shap.LinearExplainer(estimator, background).shap_values(row), "log-odds"
        if change_index == 0:
            values = -values
    else:
        values, unit = shap.TreeExplainer(estimator, background).shap_values(row), "score"
        if isinstance(values, list):
            values = values[change_index]
        else:
            values = values[..., change_index]
    table = pd.DataFrame({"feature": list(X_train.columns), "value": X_return.iloc[0].tolist(),
                          "push": [round(float(v), 3) for v in values[0]]})
    print(f"Pushes in {unit}, largest first. A push is evidence of what moved the score, never a finding.")
    return table.reindex(table["push"].abs().sort_values(ascending=False).index).reset_index(drop=True)

# COMMAND ----------

# DBTITLE 1,Outcome 5: pushes and group comparison
# Outcome 5: make the list defensible. What moved the top return's score, and the group A/B comparison.
top_return_id = list_order.loc[0, "return_id"]
print(f"Top of the 2024 list: {top_return_id} (score {list_order.loc[0, 'change_score']:.6f}, "
      f"cutoff {list_cutoff:.6f}). What moved its score, largest push first:")
push_table = pushes(candidates[chosen]["model"], X_train, X_2024.loc[[top_return_id], X_train.columns])
push_table

# The same eligible 2023 holdout as outcome 4: how much of group A's and B's returns the list takes.
flags_by_id = candidates[chosen]["holdout_order"].set_index("return_id")["selected"]
group_frame = holdout_pool[["synthetic_group"]].copy()
group_frame["selected"] = flags_by_id.reindex(group_frame.index).astype(int)
group_table = group_frame.groupby("synthetic_group").agg(
    closed_scored=("synthetic_group", "size"), selected=("selected", "sum")
)
group_table["rate"] = group_table["selected"] / group_table["closed_scored"]
gap_pp = (group_table["rate"].max() - group_table["rate"].min()) * 100
print(f"\ncandidate-{chosen} final flags by synthetic_group on the {len(holdout_pool)} closed-result "
      f"2023 returns (the groups are made up by the course; the comparison alone cannot say what "
      f"causes the difference):")
print(group_table.to_string())
print(f"Gap: {gap_pp:.1f} percentage points (higher rate minus lower).")

# COMMAND ----------

# MAGIC %md
# MAGIC ## 6. Two tasks: trained model or prompting; the report and the exports
# MAGIC See CHALLENGE.md, outcome 6, and "What to submit and how it is checked".
# MAGIC For each task, write your choice, your reasons and who checks the output in SUBMISSION.md:
# MAGIC - the cover-sheet summary;
# MAGIC - letters about paying over time, each sent to one of three teams.
# MAGIC
# MAGIC Write SUBMISSION.md beside this notebook and the exports under `OUTPUTS`, at the root of your fork's Git folder.

# COMMAND ----------

# DBTITLE 1,Outcome 6: technique choices, report facts
# Outcome 6: trained model or prompting, for each task. The full reasons, costs and harms are in SUBMISSION.md.
print("Cover-sheet summary: prompting a language model. The group keeps no past summaries marked good or "
      "bad, so there is no labelled data to train on; the examiner who owns the case checks the draft.")
print("Letters about paying over time: a trained classifier. The mail room keeps 6,000 past letters, each "
      "marked with the team that answered it; the mail-room lead checks the routing against the send log.")
print("Full reasons, with the labelled data, the cost and the harm of a wrong output, are written in SUBMISSION.md.")

# Facts for the report's Files and limits section (the source commit SHA is recorded in SUBMISSION.md).
import sys
import sklearn, numpy
print("\nFiles and limits:")
print(f"  inputs: closed_returns version {CLOSED_VERSION}, new_returns version {NEW_VERSION}")
print(f"  python {sys.version.split()[0]}, scikit-learn {sklearn.__version__}, "
      f"numpy {numpy.__version__}, pandas {pd.__version__}, mlflow {mlflow.__version__}")
print(f"  chosen candidate: candidate-{chosen}, run_id {CHOSEN_RUN_ID}")
print(f"  holdout capacity cutoff {candidates[chosen]['holdout_cutoff']:.6f} "
      f"(top {HOLDOUT_CAPACITY} of {len(holdout_pool)}); 2024 list cutoff {list_cutoff:.6f} "
      f"(top {LIST_CAPACITY} of {len(list_pool)}); seed {SEED}; tie rule: score descending, "
      f"then return_id ascending; input order: return_id ascending.")