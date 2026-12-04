# Report to the Harbor examination group

Written for the group's manager. Every number comes from the committed notebook (`notebook.py`, cells
"Outcome 1" to "Outcome 6") and the exports under `outputs/`; the run that produced them is named
under Files and limits.

## The group's result

The label, `exam_result`, records the group's own recorded result of an examination that closed:
`change` or `no change`. An empty result means the examination had not closed and is neither outcome
(rule 4), so only closed-result returns are used anywhere (notebook, Outcome 1):

| tax year | change | no change | not closed |
| --- | --- | --- | --- |
| 2020 | 62 | 588 | 50 |
| 2021 | 77 | 573 | 50 |
| 2022 | 53 | 647 | 50 |
| 2023 | 95 | 905 | 60 |

In the learning years 2020-2022 there are 2,000 closed-result returns: 192 `change` (9.6%) and 1,808
`no change`. The majority class, `no change`, is the baseline: learned from those 2,000 returns
(90.4% share) and measured on the 1,000 closed-result 2023 returns, it scores 0.905 - the accuracy
every candidate must beat.

## What the model learns from

Every kept feature is on the return or in the group's filing records before a new return is scored
(rule 1; notebook, Outcome 2):

| feature | source field | timing |
| --- | --- | --- |
| wages_amt | Form 1040 body | when filed |
| wages_prior_year_amt | previous year's Form 1040 body | previous year's return |
| agi_amt, deduction_amt, total_tax_amt | Form 1040 body | when filed |
| withholding_amt | Form 1040 body | when filed; empty where the extract holds no amount |
| prior_year_amended | the group's filing records | before this year's return is filed |
| wage_growth, deduction_share, tax_share | engineered from the fields above | known when filed |
| withholding_missing | indicator for an empty withholding amount | known when filed |

Left out, one line each: `return_id` (the return's identifier, not an attribute of its numbers);
`tax_year` (defines the split, and a scored year like 2024 is unseen in the learning years);
`filer_zip` (identifies where the filer lives - the need-to-know rule); `synthetic_group` (for the
question about groups only, never a feature); `posted_adjustment_amt` (written by the case system
the day a case closes, so not known when a return is scored); `exam_result` (the label itself).

Empty amounts: an empty `withholding_amt` is filled with the learning-years' median and carries
`withholding_missing=1`, so a missing amount and a true zero stay different.

## Two candidates, from the record

Both candidates are recorded as their own MLflow runs in the group's experiment, each with the
settings, the split and the measure as parameters (notebook, Outcome 3; `outputs/runs.csv`, written
by the notebook's export helper):

| run name | run ID | type |
| --- | --- | --- |
| candidate-logreg | a665d7e02060441ba0cc70968d29be37 | logistic regression on standardized features |
| candidate-tree | 63d419fc3ea24cfebd32aaec930fb8ea | decision tree on the raw feature values (max_depth 5, min_samples_leaf 20) |

On the 1,000 closed-result 2023 returns, at the capacity threshold (top 40 of 1,000), beside the
accuracy they must beat (notebook, Outcome 4; `outputs/runs.csv`):

| candidate | tn | fp | fn | tp | precision | recall | accuracy | baseline |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| candidate-logreg | 893 | 12 | 67 | 28 | 0.700 | 0.295 | 0.921 | 0.905 |
| candidate-tree | 888 | 17 | 72 | 23 | 0.575 | 0.242 | 0.911 | 0.905 |

Both beat the baseline; the logistic regression leads on both recall and precision at the cut.

## Which error costs more for this group, and the list

My sentence: a change that nobody opens costs this group more. It leaves the tax as filed, the
yearly report counts it as missed, and nothing later fixes it; a no-change examination costs about
six examiner hours and letters the taxpayer answers for nothing, but the group opens the same number
of returns either way, because its own capacity (rule 7) fixes the list's length. What the model can
change is only which returns fill the slots, so the candidate that catches more true changes per
opened slot serves the group best - recall first, then precision.

That sentence picks candidate-logreg (run a665d7e02060441ba0cc70968d29be37: 28 changes caught of 40
opened, against the tree's 23) and the threshold at the group's capacity, not stricter. Capacity is
counted on the returns the list is read from: 40 of the 1,000 closed-result 2023 returns (threshold:
the score of the 40th return, 0.512328) and 20 of the 500 new 2024 returns (threshold 0.557446).
Returns do share the score at the cut - on 2023 the logistic regression has 39 strictly above and 1
equal, the tree 22 strictly above and 22 equal - and the group chooses between them by score
descending, then `return_id` ascending, so the list never holds more than the capacity. That tie
rule is also the order of `outputs/new_returns_list.csv`.

A shorter list was checked against the 2023 results and rejected: at the top 20 of 1,000 the chosen
candidate would give tp=16, fp=4, fn=79 (precision 0.800, recall 0.168) against the capacity cut's
tp=28, fp=12, fn=67 (precision 0.700, recall 0.295). The group would give up 12 true changes to save
8 no-change openings of capacity it opens anyway; the list stays at capacity, and this comparison
is reported from the same holdout, not applied.

The 2024 list holds 20 of the 500 new returns, in score order with the tie rule, in
`outputs/new_returns_list.csv` (top return HN-2024-0008, score 0.917329).

### Checks from the submitted notebook

From the run that produced the submitted files (notebook, Outcome 4; also `outputs/check_table.csv`):

| stage | candidate | run ID | batch size | capacity | capacity-score cutoff | strictly above | equal to cutoff | flagged | accuracy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | majority class (no change) | - | learn 2000 (2020-2022) / measure 1000 (2023) | - | - | - | - | - | 0.905 |
| 2023 holdout | candidate-logreg | a665d7e02060441ba0cc70968d29be37 | 1000 | 40 | 0.512328 | 39 | 1 | 40 | |
| 2023 holdout | candidate-tree | 63d419fc3ea24cfebd32aaec930fb8ea | 1000 | 40 | 0.694444 | 22 | 22 | 40 | |
| 2024 list | candidate-logreg | a665d7e02060441ba0cc70968d29be37 | 500 | 20 | 0.557446 | 19 | 1 | 20 | |

## Why a return is on the list

The top 2024 return is HN-2024-0008 (score 0.917329; the list's cutoff is 0.557446). What moved
its score, from the pushes the notebook's given cell prints (in log-odds; evidence of what moved
the score, never a finding): its wages fell about 65% from the prior year's return (wages $6,020
against $17,230; the strongest single move, +2.49), it reports no total tax against its income
(+1.66), the extract holds no withholding amount for it (+0.84), and its deduction is large against
its income (+0.51) - all moves that raised the score. The raw wage amount (-0.82) and the reported
total tax of zero (-0.77) pulled the other way, but far less; an examiner, not the model, decides
whether to open the case.

## Groups A and B

On the same eligible 2023 holdout, the chosen candidate's final flags take (notebook, Outcome 5):

| group | selected | closed-result returns scored | rate |
| --- | --- | --- | --- |
| A | 29 | 663 | 4.37% |
| B | 11 | 337 | 3.26% |

Gap: 1.1 percentage points (higher rate minus lower). What this tells an examiner: the list draws
slightly more of group A than group B, a difference that needs a reason. What remains unknown: the
comparison alone cannot say what causes it - the groups are made up by the course, and
`synthetic_group` never trained the model, so the gap is a result to explain, not something the
model was given.

## Two tasks: trained model or prompting

### The cover-sheet summary

Choice: prompting a language model, checked by the examiner who owns the case. Labelled data: the
group keeps no past summaries marked good or bad, so there is nothing to train on, and building a
labelled set would first cost examiner time marking thousands of summaries. Cost: prompting needs
no labelled data and little to build or run. Harm of a wrong summary: a poor draft costs the
examiner a read and a rewrite before it reaches the cover sheet - it is caught before use. The
prompt receives only what the case file holds, with no filer-identifying details, per the course's
need-to-know rule. Checker: the examiner who owns the case reads and corrects the draft.

### Letters about paying over time, sent to one of three teams

Choice: a trained classifier, checked by the mail-room lead. Labelled data: the mail room keeps
6,000 past letters, each marked with the team that answered it - enough to train on and to measure
on held-out letters. Cost: a one-off training on the group's own labels, then cheap batch scoring
of about 40 letters a week; prompting would need no training but would not learn the group's own
past routing and would still need a person reading every output. Harm of a wrong answer: a letter
sent to the wrong team waits until that team passes it on, delaying a taxpayer's answer about
paying over time. Checker: the mail-room lead samples the model's routing against the send log and
the record of which team actually answered.

## Files and limits

Files under `outputs/` that belong to this report: `runs.csv` (the two candidate runs read back from
MLflow by the notebook's export helper), `holdout_predictions.csv` (one row per eligible 2023
return per candidate: run ID, score, final flag, true outcome), `new_returns_list.csv` (all 500 new
returns with the chosen candidate's score and list flag) and `check_table.csv` (the check table
above). `outputs/connection-practice.json` is the Step-2 connection practice, not part of this
report.

* Notebook source commit (full SHA): 7893886ac7a9d4d41accc20d21e278767cd1cc9e
* Chosen MLflow run ID: a665d7e02060441ba0cc70968d29be37 (candidate-logreg); the other candidate:
  63d419fc3ea24cfebd32aaec930fb8ea (candidate-tree)
* Pinned inputs: closed_returns Delta version 34 (3,210 rows); new_returns version 13 (500 rows),
  both read with `versionAsOf`
* Software: Python 3.12.3 (the assigned serverless environment), scikit-learn 1.7.2, numpy 2.3.4,
  pandas 2.3.3, mlflow 3.12.0, shap 0.49.1 (pinned `%pip install` at the top of the notebook)
* Seed 42 for both candidates; input order `return_id` ascending; tie rule: score descending, then
  `return_id` ascending; capacity cutoffs 0.512328 (top 40 of 1,000 on 2023) and 0.557446 (top 20
  of 500 on 2024)
* To regenerate the CSVs from scratch: open `notebook.py` at the source commit in the Databricks Git
  folder on the assigned serverless Python 3.12 environment, run the `%pip install shap==0.49.1`
  cell, then `dbutils.library.restartPython()`, then run the notebook top to bottom. A fresh pair
  of MLflow runs is recorded in the experiment and all exports are written from that execution; a
  replay creates new run IDs - match the candidates by run name (candidate-logreg,
  candidate-tree), then compare cases, scores, flags and metrics.
* What could not be checked: the 2024 returns have no examination results yet, so the list's
  accuracy on 2024 cannot be measured, only its behavior on the 2023 holdout; the group A/B
  comparison cannot show causes; and the pushes explain what moved a score, never a finding about
  a taxpayer.