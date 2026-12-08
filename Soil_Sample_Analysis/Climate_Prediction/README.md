# Machine-learning comparison of plant measurement methods

This repository evaluates how well four plant measurement methods classify
three Köppen-Geiger climate groups. The scientific objective is comparison of
measurement methods, not development of a deployable prediction algorithm.

The machine-learning workflow has two deliberately separate stages:

1. Evaluate all prespecified model/representation/scaling configurations with
   nested repeated stratified cross-validation and use several metrics to make
   a descriptive model choice.
2. After choosing two model configurations, compare the four measurement
   methods within each chosen model using paired, variance-corrected tests.

Model-versus-model hypothesis tests are not part of the final workflow.

## Contents

- [Data layout](#data-layout)
- [Software environment](#software-environment)
- [Analysis cohort used by machine learning](#analysis-cohort-used-by-machine-learning)
- [Feature representations](#feature-representations)
- [Models](#models)
- [Hyperparameters and regularization](#hyperparameters-and-regularization)
- [Nested cross-validation](#nested-cross-validation)
- [Performance metrics](#performance-metrics)
- [Running the model comparison](#running-the-model-comparison)
- [Model-comparison outputs](#model-comparison-outputs)
- [Descriptive model choice](#descriptive-model-choice)
- [Comparing measurement methods](#comparing-measurement-methods)
- [Sensitivity-analysis method comparisons](#sensitivity-analysis-method-comparisons)
- [Empirical label-permutation tests](#empirical-label-permutation-tests)
- [DOME-aligned ML reporting table](#dome-aligned-ml-reporting-table)
- [Limitations and interpretation](#limitations-and-interpretation)
- [References](#references)

## Data layout

Place the companion `Chapter4_Zenodo` folder beside the `Chapter4` code
checkout. Its `inputs/` directory contains processed feature tables, the
morphology and soil metadata tables, and the ordered cohort. Its `outputs/`
directory contains the saved benchmark results and analysis tables. Run the
examples from the code checkout. To use a different data location, pass the
relevant input and output paths explicitly to the Python commands.

## Software environment

Create and activate the project environment before running any analysis:

```bash
conda activate ml_project
cd Chapter4
```

Install the model dependencies if needed:

```bash
python -m pip install -r requirements.txt
```

CLR transformation requires scikit-bio. With conda:

```bash
conda install -c conda-forge scikit-bio
```

The independent statistical-comparison script additionally uses SciPy and
Matplotlib:

```bash
python -m pip install -r requirements_statistics.txt
```

The final manuscript should report the operating system, Python version,
package versions and hardware used for the final run. A reproducible package
inventory can be saved after the run with:

```bash
python --version
python -m pip freeze > ../Chapter4_Zenodo/outputs/python_environment.txt
```

The current implementation was tested with scikit-learn 1.9.0. The exact
environment used for the published results should be archived because solver
defaults and logistic-regression APIs can change between versions.

## Analysis cohort used by machine learning

The manuscript contains the complete biological provenance and field sampling
description. This README documents only the cohort entering the ML workflow.

After method-specific cleaning, sample intersection and removal of missing
target labels, the current analysis contains 175 aligned samples:

| Climate class | Samples | Proportion |
|---|---:|---:|
| Arid | 36 | 20.6% |
| Cold | 69 | 39.4% |
| Temperate | 70 | 40.0% |
| Total | 175 | 100.0% |

Every measurement method uses the same 175 samples in the same order. The
four feature matrices are not merged or padded to a common taxon set. Each
method retains its own family-level columns.

The ML input methods are identified in result files as:

| Code | Measurement method |
|---|---|
| `trnl` | trnL DNA metabarcoding |
| `its2` | ITS2 DNA metabarcoding |
| `trnl_its2` | combined trnL and ITS2 data |
| `morph` | morphology-based data |

## Feature representations

Rows are samples and columns are taxa/families. Three representations are
created separately for each measurement method.

### Binary presence/absence

For sample \(i\) and taxon \(j\):

\[
x_{ij}^{(binary)} = \mathbf{1}(x_{ij} > 0).
\]

The binary matrix contains only 0 and 1. It is used by BernoulliNB and by the
binary logistic configurations.

### Proportion

Each sample is closed to sum to one:

\[
x_{ij}^{(prop)} = \frac{x_{ij}}{\sum_j x_{ij}}.
\]

This normalization is sample-local: it does not estimate a parameter from
other samples. It is used by the proportion logistic configurations.

### CLR

The code uses `skbio.stats.composition.multi_replace` with
`delta=1e-6` by default, followed by `skbio.stats.composition.clr`.

For a zero-replaced composition \(z_i\) with \(f\) features:

\[
CLR(z_{ij}) = \log(z_{ij}) - \frac{1}{f}\sum_{k=1}^{f}\log(z_{ik}).
\]

The zero replacement and CLR calculation are performed within each sample.
The default can be changed with `--clr-delta`. CLR coefficients describe
log-ratio contrasts and should not be interpreted as effects of an isolated
taxon holding every other component constant.

### Standardization

Configurations labeled `standard` apply `StandardScaler` before logistic
regression:

\[
x'_{j} = \frac{x_j-\bar{x}_{j,train}}{s_{j,train}}.
\]

The scaler is inside the scikit-learn pipeline. Its mean and standard
deviation are learned separately from each inner training partition and then
applied to the corresponding validation partition. After hyperparameter
selection, the scaler is refitted on the complete outer training partition and
applied to the untouched outer test partition. This prevents scaling leakage.

BernoulliNB is never standardized because scaling would destroy the 0/1 event
interpretation.

## Models

All ten unique configurations are retained. The default configuration set is:

| Representation | Classifier | Regularization | Solver | Scaling |
|---|---|---|---|---|
| binary | BernoulliNB | Jeffreys smoothing | none | none |
| binary | multinomial logistic | L2 | `newton-cg` | none |
| binary | multinomial logistic | L2 | `newton-cg` | standard |
| proportion | multinomial logistic | L2 | `newton-cg` | none |
| proportion | multinomial logistic | L2 | `newton-cg` | standard |
| CLR | multinomial logistic | L2 | `newton-cg` | none |
| CLR | multinomial logistic | L2 | `newton-cg` | standard |
| binary | multinomial logistic | elastic net | `saga` | standard |
| proportion | multinomial logistic | elastic net | `saga` | standard |
| CLR | multinomial logistic | elastic net | `saga` | standard |

With four measurement methods, the output contains 40 method/configuration
combinations. Changing the L2 solver changes all six L2 configurations but
does not change the three elastic-net configurations, which require SAGA.

### Bernoulli naive Bayes

`BernoulliNB` models taxon presence and absence conditional on climate class.
The implementation uses:

```python
BernoulliNB(alpha=0.5, binarize=None, fit_prior=True)
```

For a taxon present in \(m_{cj}\) of \(n_c\) training samples from class \(c\),
Jeffreys/Beta(0.5, 0.5) smoothing gives:

\[
P(x_j=1\mid y=c)=\frac{m_{cj}+0.5}{n_c+1}.
\]

Thus, the numerator receives `+0.5` and the denominator receives `+1`. The
empirical class proportions in each training partition are used as priors
because `fit_prior=True`. BernoulliNB has no \(C\) parameter and no inner-CV
hyperparameter search in the current design.

### Multinomial logistic regression

Logistic regression predicts all three climate classes jointly. The L2 models
penalize the squared coefficient magnitude. Elastic net combines L1 and L2
penalties. Regularization is particularly relevant because the number of taxa
can be much larger than the number of training samples.

Scikit-learn defines \(C\) as inverse regularization strength:

- smaller \(C\): stronger shrinkage;
- larger \(C\): weaker shrinkage;
- very large \(C\): behavior approaches an unregularized fit.

For standardized configurations, coefficients are expressed per one training
standard-deviation change. For unscaled configurations, coefficient magnitude
depends on the representation's original units. Coefficients from different
representations or methods therefore should not be compared solely by their
absolute magnitude.

### Outputs and interpretability

Every fitted model produces:

- a hard climate-class prediction;
- one probability per climate class;
- an outer-test confusion matrix;
- all requested performance metrics.

For every outer logistic fit, `fold_metrics.csv` also stores class intercepts
and one coefficient per class and feature. BernoulliNB is probabilistic and
relatively transparent through class priors and feature probabilities, but the
current output focuses on predictions rather than exporting every fitted
Bernoulli parameter.

## Hyperparameters and regularization

### Logistic C grid

The default grid is exactly:

```python
np.logspace(-4, 4, 9)
```

or:

```text
0.0001 0.001 0.01 0.1 1 10 100 1000 10000
```

The grid is logarithmic because useful regularization strengths commonly span
several orders of magnitude. It can be changed with `--c-values`, but every
value must be finite and strictly positive.

### Elastic-net mixing grid

Elastic-net logistic regression uses the same \(C\) grid and additionally
searches:

```text
l1_ratio = 0.25 0.50 0.75
```

where larger values place more emphasis on the L1 component. Change this grid
with `--l1-ratios`.

### Tuning metric

The default inner-CV scorer is:

```text
--tuning-metric recall_macro
```

Macro recall is the unweighted mean of class-specific recalls and is
numerically identical to multiclass balanced accuracy in scikit-learn. The
scorer can be changed to any valid scikit-learn scoring name, for example
`f1_macro`, `balanced_accuracy` or `accuracy`.

The chosen scorer defines the optimization target. It should be selected
before interpreting the results and reported exactly in the manuscript.

### Class weighting

The default is:

```text
--class-weight none
```

This means every training sample contributes weight 1 to the logistic loss;
larger classes therefore contribute more total loss. With
`--class-weight balanced`, scikit-learn assigns class \(c\):

\[
w_c=\frac{n}{K n_c},
\]

where \(n\) is the training size, \(K\) the number of classes and \(n_c\) the
class-specific training count. Balanced class weights alter model fitting;
they are not the same as evaluating or tuning with macro recall. The chosen
setting is applied identically to every logistic method/configuration in one
run and is recorded in the output.

### Convergence

The defaults are:

```text
L2 max_iter  = 1,000
SAGA max_iter = 10,000
```

They can be changed with `--l2-max-iter` and `--saga-max-iter`. Increasing
`max_iter` gives an optimizer more opportunities to converge but does not by
itself improve a model that has already converged. `fold_metrics.csv` records
the maximum iteration count for the selected estimator and whether it reached
the configured limit.

`hyperparameter_selection_counts.csv` reports selection frequencies and flags
whether \(C\) was selected at either grid boundary. A boundary selection is a
diagnostic to inspect; it does not automatically justify expanding the grid.

## Nested cross-validation

Nested CV separates hyperparameter selection from outer performance
estimation. The inner validation scores choose logistic hyperparameters. Only
the outer test scores are used to describe expected performance and to compare
measurement methods.

### Outer repeated stratified five-fold CV

The default outer splitter is:

```python
RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=20,
    random_state=1881,
)
```

For each of 20 repetitions:

1. The 175 sample indices are randomly repartitioned using the fixed random
   seed sequence.
2. Stratification preserves the climate-class proportions as closely as
   possible in each fold.
3. Five non-overlapping outer test folds are formed.
4. One fold (35 samples, 20%) is held out for testing and the other four folds
   (140 samples, 80%) form the outer training set.
5. This is repeated until every fold has served once as the test fold.

The approximate class composition of an outer split is:

| Class | Full cohort | Outer test fold | Outer training set |
|---|---:|---:|---:|
| Arid | 36 | 7 or 8 | 28 or 29 |
| Cold | 69 | 13 or 14 | 55 or 56 |
| Temperate | 70 | 14 | 56 |
| Total | 175 | 35 | 140 |

Within each repetition, every sample is tested exactly once. Across 20
repetitions, every sample is tested 20 times. The analysis therefore produces:

\[
5\ folds \times 20\ repeats = 100\ outer\ test\ evaluations
\]

per measurement-method/model combination.

All four measurement methods and all ten model configurations use the exact
same outer training and test sample indices. This pairing reduces irrelevant
split-to-split variation when methods are compared.

### Inner stratified five-fold CV

For outer split number \(s\), the code creates:

```python
StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=1881 + s,
)
```

The inner procedure uses only the 140 outer-training samples:

1. Approximately 112 samples form an inner training partition.
2. Approximately 28 samples form the corresponding inner validation partition.
3. Each candidate \(C\), and each \((C,l1\_ratio)\) combination for elastic
   net, is fitted on the inner training partition.
4. Macro recall, or the scorer supplied with `--tuning-metric`, is calculated
   on the inner validation partition.
5. Scores are averaged across the five inner folds.
6. `GridSearchCV` selects the candidate with the highest mean inner score.
7. The complete pipeline is refitted on all 140 outer-training samples using
   the selected hyperparameters.
8. It is evaluated once on the untouched 35-sample outer test fold.

This occurs separately for every outer split, measurement method and logistic
configuration. Consequently, \(C\) is allowed to differ among methods and
outer splits. With 100 outer splits, every logistic method/configuration has
100 selected \(C\) values rather than one universal \(C\).

BernoulliNB skips the inner search because `alpha=0.5` is fixed, but it uses the
same outer training and test partitions as the logistic models.

### Fold identity and randomization

The stored identifiers are:

```text
repeat = split_number // outer_folds + 1
fold   = split_number % outer_folds + 1
```

The random seed makes partitions reproducible. Changing `--seed`, fold counts
or repetition counts defines a different analysis and should be recorded as
such.

### Leakage controls

- Target labels from outer test samples are never used for inner tuning.
- `StandardScaler` is fitted only inside each training pipeline.
- Logistic hyperparameters are selected only from inner validation folds.
- Outer test scores do not select \(C\).
- All configurations receive identical outer splits.
- Binary conversion, row closure and CLR are sample-local transformations.
- No supervised feature selection is performed.

Feature columns that are zero across the complete cleaned cohort are removed
before CV. This uses no target labels but should be reported as cohort-level
unsupervised preprocessing.

### Why the run is computationally intensive

For one outer split and one measurement method, the default search performs:

- six L2 configurations: \(6\times(9\ C\ values\times5\ inner\ folds+1\ refit)\);
- three elastic-net configurations:
  \(3\times(9\ C\ values\times3\ ratios\times5\ folds+1\ refit)\);
- one BernoulliNB outer fit.

Across four methods and 100 outer splits, this is approximately 274,000 model
fits. `--jobs -1` uses all available CPU workers; smaller values such as
`--jobs 2` reduce resource pressure but increase elapsed time.

## Performance metrics

### Primary optimization metric: macro recall

For \(K=3\) climate classes:

\[
Recall_c=\frac{TP_c}{TP_c+FN_c},
\qquad
Recall_{macro}=\frac{1}{K}\sum_{c=1}^{K}Recall_c.
\]

Every climate class contributes equally, regardless of its sample count.
`balanced_accuracy` and `recall_macro` are therefore equal in this analysis.

### Secondary metrics

The output retains:

- macro-F1;
- recall for Arid, Cold and Temperate separately;
- micro recall;
- accuracy;
- balanced accuracy;
- macro, weighted and micro precision, recall and F1;
- per-class precision, recall, F1 and support;
- multiclass one-vs-rest macro ROC AUC when calculable;
- multiclass log loss.

Macro-F1 averages the three class-specific F1 scores and therefore considers
both precision and recall. Class-specific recall shows whether one climate is
systematically missed.

For single-label multiclass classification:

\[
Recall_{micro}=Accuracy.
\]

Both names are retained for transparency, but they contain the same numerical
information. Undefined precision/recall/F1 divisions are assigned zero by
`zero_division=0`.

Performance should not be summarized by a single mean alone. Report the
distribution or standard deviation across outer splits, class-specific
results, confusion matrices, hyperparameter stability and convergence
diagnostics.

## Running the model comparison

### Inspect all options

```bash
python run_cross_validation.py --help
```

### Default complete run

```bash
python run_cross_validation.py \
  --its2 "../Chapter4_Zenodo/inputs/feature_tables/Samples_its2_family_4e-04.feather" \
  --trnl "../Chapter4_Zenodo/inputs/feature_tables/Samples_trnl_family_4e-04.feather" \
  --morph "../Chapter4_Zenodo/inputs/Chris_Count_Data_Family_RA.csv" \
  --trnl-its2 "../Chapter4_Zenodo/inputs/feature_tables/Samples_trnl_its2_family_4e-04.feather" \
  --soil "../Chapter4_Zenodo/inputs/ALL_Sample_Soil_Features_cleaned_distance_prec_temp_KG_raw_rc_and_nonchim_Aug26.csv" \
  --target KG_Main \
  --methods trnl its2 morph trnl_its2 \
  --folds 5 \
  --repeats 20 \
  --inner-folds 5 \
  --seed 1881 \
  --clr-delta 1e-6 \
  --c-values 0.0001 0.001 0.01 0.1 1 10 100 1000 10000 \
  --l1-ratios 0.25 0.50 0.75 \
  --tuning-metric recall_macro \
  --l2-solver newton-cg \
  --class-weight none \
  --nb-alpha 0.5 \
  --l2-max-iter 1000 \
  --saga-max-iter 10000 \
  --jobs -1 \
  --output ../Chapter4_Zenodo/outputs/cross_validation
```

`run_model_comparison.py` runs the complete ten-configuration comparison. It
uses the alternative argument names `--outer-folds` and `--outer-repeats`, and
writes to `../Chapter4_Zenodo/outputs/model_comparison` by default. Configuration-subset runs use
`run_cross_validation.py`.

### Main configurable arguments

| Argument | Default | Meaning |
|---|---|---|
| `--methods` | all four | measurement matrices to run |
| `--cohort-file` | none | CSV containing the exact ordered starting sample identities |
| `--threshold` | none | threshold label written to the per-run manuscript table |
| `--taxonomic-level` | none | `Family` or `Genus`; required with `--threshold` |
| `--configuration` | all ten | one model configuration to run; repeat the option to select multiple configurations |
| `--folds` | 5 | outer stratified folds |
| `--repeats` | 20 | repetitions of the outer five-fold partition |
| `--inner-folds` | 5 | folds used for logistic hyperparameter selection |
| `--seed` | 1881 | reproducible split seed |
| `--clr-delta` | `1e-6` | multiplicative zero-replacement value |
| `--c-values` | `logspace(-4,4,9)` | logistic inverse-regularization grid |
| `--l1-ratios` | 0.25, 0.50, 0.75 | elastic-net mixing grid |
| `--tuning-metric` | `recall_macro` | inner-CV optimization target |
| `--l2-solver` | `newton-cg` | solver for all L2 configurations |
| `--class-weight` | `none` | logistic loss weighting (`none` or `balanced`) |
| `--nb-alpha` | 0.5 | Bernoulli feature smoothing |
| `--l2-max-iter` | 1,000 | L2 convergence limit |
| `--saga-max-iter` | 10,000 | elastic-net convergence limit |
| `--jobs` | -1 | parallel workers; -1 uses available cores |

Changing an option changes the fitted modeling procedure. Do not combine
fold-level CSV files from runs with different settings.

### Run selected configurations only

`--configuration` accepts one configuration identifier at a time and may be
repeated. Omitting it retains the default behavior and evaluates all ten
configurations. The accepted identifiers are:

```text
binary:bernoulli_nb:none
binary:logistic_l2:none
binary:logistic_l2:standard
proportion:logistic_l2:none
proportion:logistic_l2:standard
clr:logistic_l2:none
clr:logistic_l2:standard
binary:logistic_elasticnet:standard
proportion:logistic_elasticnet:standard
clr:logistic_elasticnet:standard
```

For example, the two selected configurations can be evaluated with:

```bash
python run_cross_validation.py \
  --its2 "../Chapter4_Zenodo/inputs/feature_tables/Samples_its2_family_0.001.feather" \
  --trnl "../Chapter4_Zenodo/inputs/feature_tables/Samples_trnl_family_0.001.feather" \
  --trnl-its2 "../Chapter4_Zenodo/inputs/feature_tables/Samples_trnl_its2_family_0.001.feather" \
  --soil "../Chapter4_Zenodo/inputs/ALL_Sample_Soil_Features_cleaned_distance_prec_temp_KG_raw_rc_and_nonchim_Aug26.csv" \
  --methods trnl its2 trnl_its2 \
  --cohort-file ../Chapter4_Zenodo/inputs/cohorts/main_175_samples.csv \
  --threshold 0.00100 \
  --taxonomic-level Family \
  --configuration binary:bernoulli_nb:none \
  --configuration proportion:logistic_l2:none \
  --folds 5 \
  --repeats 20 \
  --inner-folds 5 \
  --seed 1881 \
  --l2-solver newton-cg \
  --output ../Chapter4_Zenodo/outputs/sensitivity_threshold_name
```

The configuration identifier selects the representation, classifier and
scaling setting. The L2 solver is selected separately with `--l2-solver`;
BernoulliNB has no solver, and elastic-net logistic regression always uses
SAGA. Thus, `proportion:logistic_l2:none` together with
`--l2-solver newton-cg` identifies proportional, unscaled L2 logistic
regression fitted with the Newton-CG solver.

Use a different output directory for every feature-filtering threshold to
prevent overwriting results. Keeping the cohort, seed and CV settings fixed
uses the same outer partitions across threshold runs. If a threshold changes
the retained samples, the resulting fold scores are not fully paired across
thresholds.

The morphology path may be omitted when `morph` is absent from `--methods`.
For family- and genus-level sensitivity analyses, the supplied
`../Chapter4_Zenodo/inputs/cohorts/main_175_samples.csv` fixes the starting cohort to the exact 175
sample identities from the primary four-method analysis. The loader retains
those identities in their recorded order and then excludes only samples that
are unavailable after filtering the currently selected DNA tables. It does
not choose a new or random set of 175 samples. The default run still selects
all four methods and therefore requires `--morph`.

The two family-level threshold analyses can be run sequentially with:

```bash
./run_family_sensitivity.sh
```

This script evaluates only trnL, ITS2 and combined trnL+ITS2, starts from the
fixed 175-sample cohort, and writes separate results under
`../Chapter4_Zenodo/outputs/sensitivity_family/threshold_0.001` and
`../Chapter4_Zenodo/outputs/sensitivity_family/threshold_0.01`.

When `--threshold` and `--taxonomic-level` are supplied to
`run_cross_validation.py`, the run also writes
`manuscript_performance_table.csv` into its output directory. To rebuild the
complete cross-threshold table from all documented family and genus runs, use:

```bash
python generate_manuscript_performance_table.py \
  --family-models both \
  --genus-models bernoulli \
  --decimals 3 \
  --output ../Chapter4_Zenodo/outputs/manuscript_performance_table.csv
```

The default standalone table contains the two selected family-level
configurations and BernoulliNB at genus level, matching Supplementary Table 9.
Use `--genus-models both` to add the proportional L2 logistic-regression genus
results that are also present in the saved outputs. The logistic configuration
is labeled **proportional abundance**, not binary, because that is the
representation actually fitted in these runs.

### Validated sensitivity-analysis cohorts

Every sensitivity run starts from the exact ordered sample identities in
`../Chapter4_Zenodo/inputs/cohorts/main_175_samples.csv`; the workflow does not select a new set of 175
samples. Samples are excluded only when they are unavailable after filtering
one or more of the three selected DNA tables.

| Taxonomic level | Threshold | Retained | Arid | Cold | Temperate | Excluded from the starting cohort |
|---|---:|---:|---:|---:|---:|---|
| Family | `4e-04` (primary) | 175 | 36 | 69 | 70 | none |
| Family | `0.001` | 174 | 36 | 68 | 70 | `Sample52` |
| Family | `0.01` | 171 | 36 | 65 | 70 | `Sample9`, `Sample52`, `Sample73`, `Sample177` |
| Genus | `4e-04` | 173 | 36 | 68 | 69 | `Sample65`, `SampleR8` |
| Genus | `0.001` | 172 | 36 | 67 | 69 | `Sample52`, `Sample65`, `SampleR8` |
| Genus | `0.01` | 169 | 36 | 64 | 69 | `Sample9`, `Sample52`, `Sample65`, `Sample73`, `Sample177`, `SampleR8` |

For each new run, `analysis_cohort.csv` contains the retained samples and
their classes. `cohort_status.csv` contains all 175 requested samples and an
`included` indicator. Counts can also be summarized from existing prediction
files with:

```bash
python -c 'from pathlib import Path; import pandas as pd; [(lambda d,p: print("{}: {} samples; {}".format(p.parent,d["sample"].nunique(),d.drop_duplicates("sample")["truth"].value_counts().sort_index().to_dict())))(pd.read_csv(p,usecols=["sample","truth"]),p) for p in sorted(Path("../Chapter4_Zenodo/outputs").glob("sensitivity*/**/predictions.csv"))]'
```

## Equivalence and full-data diagnostics

Before relying on CV, the original Bernoulli implementation can be compared
against the scikit-learn implementation:

```bash
python run_equivalence.py \
  --its2 "../Chapter4_Zenodo/inputs/feature_tables/Samples_its2_family_4e-04.feather" \
  --trnl "../Chapter4_Zenodo/inputs/feature_tables/Samples_trnl_family_4e-04.feather" \
  --morph "../Chapter4_Zenodo/inputs/Chris_Count_Data_Family_RA.csv" \
  --trnl-its2 "../Chapter4_Zenodo/inputs/feature_tables/Samples_trnl_its2_family_4e-04.feather" \
  --soil "../Chapter4_Zenodo/inputs/ALL_Sample_Soil_Features_cleaned_distance_prec_temp_KG_raw_rc_and_nonchim_Aug26.csv"
```

This checks class priors, feature probabilities, posterior probabilities,
predictions, confusion matrices and multiclass metrics. The full-data metrics
written by this script are training diagnostics only. They are not estimates
of performance on new samples and must not replace the outer-CV results.

## Model-comparison outputs

The `--output` directory contains:

| File | Unit of observation | Purpose |
|---|---|---|
| `metric_summary.csv` | one method/configuration | means and SDs across outer test splits |
| `fold_metrics.csv` | one method/configuration/outer split | primary analysis table, selected hyperparameters, diagnostics and logistic coefficients |
| `hyperparameter_selection_counts.csv` | one selected hyperparameter combination | selection count, fraction and boundary flag |
| `predictions.csv` | one outer-test sample prediction | truth, prediction and class probabilities |
| `confusion_counts.csv` | one truth/prediction cell per split | outer-test confusion counts |
| `analysis_cohort.csv` | one included sample | exact sample IDs and target classes used in the current run |
| `cohort_status.csv` | one requested starting-cohort sample | inclusion status after current feature filtering; written when `--cohort-file` is supplied |

### Identity columns

Each table uses the model identity:

```text
method
representation
classifier
solver
scaling
```

New runs additionally record the tuning metric and class-weight setting.

### Fold-level tuning diagnostics

`fold_metrics.csv` includes:

```text
repeat
fold
selected_C
selected_l1_ratio
inner_best_score
selected_C_at_grid_boundary
max_n_iter
reached_max_iter
```

`selected_C` and `selected_l1_ratio` are missing for BernoulliNB because those
quantities do not apply. Logistic coefficient columns begin with `coef__` and
intercept columns begin with `intercept__`.

The coefficient table can be very wide because each outer fit retains one
coefficient for every climate class and taxon. Missing coefficient cells occur
when a feature belongs to another measurement method and are not failed fits.

## Descriptive model choice

Model choice should use `metric_summary.csv`, `fold_metrics.csv`, confusion
matrices and hyperparameter diagnostics. It is intentionally not based on a
model-versus-model p-value.

A defensible descriptive decision should consider, in advance:

1. primary macro recall;
2. macro-F1;
3. Arid, Cold and Temperate recalls;
4. micro recall/accuracy;
5. between-split variability;
6. convergence failures;
7. frequency of boundary \(C\) selections;
8. hyperparameter stability;
9. model simplicity and biological interpretability.

Avoid choosing a configuration from a negligible difference in one mean while
ignoring uncertainty or a failing climate class. The final report should state
the decision rule and show results for all ten configurations, not only the
selected models.

Because the same CV results inform model choice and the later method
comparison, inferential results are conditional on a data-informed model
choice. Unless the two configurations were prespecified independently of these
results, p-values should be described as post-selection or exploratory rather
than purely confirmatory.

## Comparing measurement methods

The inferential script is intentionally independent from model fitting:

```text
compare_selected_models_across_methods.py
run_method_statistics.sh
```

It reads an existing `fold_metrics.csv`, filters to the two explicitly supplied
model configurations and compares measurement methods only within each model.
It does not retrain models and does not compare the selected models to each
other.

### List valid model identifiers and metrics

```bash
./run_method_statistics.sh \
  --fold-metrics ../Chapter4_Zenodo/outputs/cross_validation/fold_metrics.csv \
  --list-options
```

### Example comparison

Replace the two `--model` definitions with the configurations selected from
the descriptive analysis:

```bash
./run_method_statistics.sh \
  --fold-metrics ../Chapter4_Zenodo/outputs/cross_validation/fold_metrics.csv \
  --model binary bernoulli_nb none none \
  --model proportion logistic_l2 newton-cg none \
  --methods trnl its2 morph trnl_its2 \
  --metric recall_macro \
  --test-train-ratio 0.25 \
  --confidence 0.95 \
  --p-adjust none \
  --output ../Chapter4_Zenodo/outputs/method_statistics
```

The metric is configurable. Examples include:

```text
recall_macro
f1_macro
recall_micro
balanced_accuracy
recall_arid
recall_cold
recall_temperate
log_loss
```

For metrics where smaller is better, use:

```bash
--metric log_loss --metric-direction lower
```

Metric direction affects only the descriptive leaderboard. The reported
effect is always method A minus method B.

### Paired comparisons

With four methods there are:

\[
\binom{4}{2}=6
\]

pairwise method comparisons within each selected model. The score vectors are
paired by `repeat` and `fold`; a run is rejected if selected methods do not
contain exactly the same split identifiers.

### Paired, two-sided Nadeau–Bengio corrected resampled t-test

For paired outer-test score differences \(d_1,\ldots,d_n\), the raw unscaled
effect size is:

\[
\bar d=\frac{1}{n}\sum_{i=1}^{n}d_i.
\]

The corrected standard error is:

\[
SE_{corrected}=\sqrt{\left(\frac{1}{n}+\frac{n_{test}}{n_{train}}\right)s_d^2},
\]

where \(s_d^2\) is the sample variance of paired differences. Under default
five-fold CV:

\[
\frac{n_{test}}{n_{train}}=\frac{35}{140}=0.25.
\]

The two-sided statistic is:

\[
t=\frac{\bar d}{SE_{corrected}},\qquad df=n-1.
\]

The corrected confidence interval is:

\[
\bar d \pm t_{1-\alpha/2,df}SE_{corrected}.
\]

This is the Nadeau–Bengio corrected resampled t-test. The paired differences
are aligned by outer-CV repeat and fold. The correction addresses dependence
caused by overlapping repeated-CV training sets. It does not make the 100
outer scores equivalent to 100
independent biological datasets, and it does not correct spatial dependence
among the original samples.

The implementation follows the scikit-learn statistical-comparison example:
NumPy calculates the paired differences and corrected variance, and
`scipy.stats.t` supplies the two-sided p-values and critical values.
Scikit-learn documents the calculation but does not expose it as a standalone
hypothesis-test function.

### Multiplicity

Raw two-sided p-values are always written. The default is:

```text
--p-adjust none
```

This leaves six unadjusted p-values per selected model. If used, they must be
labeled unadjusted and interpreted as exploratory because the probability of
at least one false positive increases with multiple comparisons.

Optional Holm adjustment is available:

```text
--p-adjust holm
```

Holm adjustment is applied to the six method comparisons separately within
each selected model. Holm does not require independent p-values. It addresses
multiplicity, whereas Nadeau–Bengio addresses dependence among repeated-CV
score differences; the two procedures solve different problems.

The confidence intervals are Nadeau–Bengio corrected but are not
multiplicity-adjusted. Failure to reject a null hypothesis does not demonstrate
equivalence. An equivalence claim would require a prespecified practically
equivalent margin and an appropriate equivalence analysis.

### Statistical-comparison outputs

| File | Description |
|---|---|
| `method_leaderboard.csv` | descriptive method means, SDs, sample count and rank within each chosen model |
| `method_pairwise_corrected_tests.csv` | effects, corrected CIs, test statistics, raw p-values and optional adjusted p-values |
| `method_pairwise_corrected_tests.png` | forest plot of method A minus method B effects and corrected CIs |
| `analysis_details.txt` | metric, models, methods, ratio, confidence level and adjustment setting |

## Sensitivity-analysis method comparisons

`compare_sensitivity_methods.py` reuses the same paired, two-sided
Nadeau–Bengio corrected resampled t-test to compare measurement methods at
each relative-abundance threshold and taxonomic level. It does not compare
models or thresholds with one another.

The default analysis includes:

- binary Bernoulli naive Bayes and unscaled proportional-abundance L2
  logistic regression fitted with `newton-cg`;
- macro recall and Arid-, Cold-, and Temperate-class recall;
- trnL, ITS2, combined trnL+ITS2, and morphology at family level;
- trnL, ITS2, and combined trnL+ITS2 at genus level; and
- thresholds 0.00040, 0.00100, and 0.01000.

Run the complete analysis with:

```bash
./run_sensitivity_statistics.sh
```

For each metric, model, threshold, and taxonomic level, outer-test scores are
paired by repeat and fold before the method contrasts are calculated. With
the documented defaults, this gives 144 family-level tests and 72 genus-level
tests (216 total). Morphology is included in family-level comparisons and is
excluded from genus-level comparisons.

Raw two-sided p-values are always retained. The sensitivity wrapper applies
per-condition Holm correction by default. Its default
`--holm-scope model_level_threshold_metric` defines a separate p-value family
for each model, taxonomic level, threshold, and metric. Consequently, Holm is
applied to the six pairwise method comparisons within each family-level
condition and to the three pairwise method comparisons within each genus-level
condition. For example, the six family-level method comparisons for binary
Bernoulli naive Bayes at threshold 0.00040 using macro recall form one Holm
family. The corresponding Arid, Cold, and Temperate recall comparisons form
three separate Holm families. Alternative scopes and unadjusted exploratory
output are available through `--help`:

```bash
python compare_sensitivity_methods.py --help
```

The Nadeau–Bengio correction accounts for dependence among repeated-CV score
differences; Holm controls multiplicity across the specified family of tests.
The corrected confidence intervals are not simultaneous or Holm-adjusted.

| File | Description |
|---|---|
| `all_pairwise_corrected_tests.csv` | all effects, corrected standard errors and CIs, raw p-values, Holm-adjusted p-values, and conclusions |
| `significant_pairwise_corrected_tests.csv` | comparisons passing the selected p-value rule; it can contain no data rows |
| `method_metric_summary.csv` | descriptive fold-score means, SDs, counts, and ranks |
| `significant_method_comparisons.png` | only Holm-significant comparisons; shows each method's outer-fold mean ± SD and the paired effect with its Nadeau–Bengio corrected 95% CI |
| `analysis_details.txt` | models, metrics, methods, correction scope, test counts, and other analysis settings |

## Empirical label-permutation tests

`run_permutation_tests.py` performs a separate, checkpointed test of whether
one selected classifier/method combination achieves higher macro recall than
expected after permuting the Köppen–Geiger labels. Macro recall is the only
test statistic, and no Holm or other multiplicity adjustment is applied.

For the observed data, the script reads the 100 existing outer-fold macro
recalls from the matching `fold_metrics.csv` and calculates their mean. For
each label permutation, it reruns the complete 5-fold × 20-repeat outer CV,
calculates one mean macro recall across those 100 scores, and discards the
individual fold scores. With 999 permutations, this produces exactly 999 null
test statistics. Logistic L2
analyses also repeat the five-fold inner search over
`logspace(-4, 4, 9)` independently within every permuted outer-training set.
The empirical one-sided p-value is

\[
p=\frac{1+\#\{S_{permuted}\geq S_{observed}\}}{B+1}.
\]

The 100 fold scores are never treated as independent observations. Therefore,
the empirical permutation test does not use an additional Nadeau–Bengio
correction. Nadeau–Bengio remains part of the separate paired method-comparison
analysis.

Choose exactly one classifier per command:

```text
--classifier bernoulli_nb
--classifier logistic_l2
```

`bernoulli_nb` fixes the representation to binary presence/absence and uses
`alpha=0.5`. `logistic_l2` fixes the representation to proportional abundance
and uses L2 regularization, `newton-cg`, no scaling, no class weighting, macro
recall for inner tuning, and the documented C grid.

### Combined trnL+ITS2 BernoulliNB: family

```bash
./run_permutation_tests.sh \
  --analysis-name combined_family_bernoulli \
  --classifier bernoulli_nb \
  --method trnl_its2 \
  --taxonomic-level Family \
  --threshold 0.00040 \
  --feature-table "../Chapter4_Zenodo/inputs/feature_tables/Samples_trnl_its2_family_4e-04.feather" \
  --soil "../Chapter4_Zenodo/inputs/ALL_Sample_Soil_Features_cleaned_distance_prec_temp_KG_raw_rc_and_nonchim_Aug26.csv" \
  --cohort-file "../Chapter4_Zenodo/inputs/cohorts/main_175_samples.csv" \
  --observed-output ../Chapter4_Zenodo/outputs/cross_validation \
  --permutations 999 \
  --batch-size 10 \
  --jobs -1 \
  --output ../Chapter4_Zenodo/outputs/permutation_tests/combined_family_bernoulli
```

### Combined trnL+ITS2 BernoulliNB: genus

The exact 173-sample observed genus cohort is used rather than selecting an
arbitrary 173 samples from the starting cohort.

```bash
./run_permutation_tests.sh \
  --analysis-name combined_genus_bernoulli \
  --classifier bernoulli_nb \
  --method trnl_its2 \
  --taxonomic-level Genus \
  --threshold 0.00040 \
  --feature-table "../Chapter4_Zenodo/inputs/feature_tables/Samples_trnl_its2_genus_4e-04.feather" \
  --soil "../Chapter4_Zenodo/inputs/ALL_Sample_Soil_Features_cleaned_distance_prec_temp_KG_raw_rc_and_nonchim_Aug26.csv" \
  --cohort-file "../Chapter4_Zenodo/outputs/sensitivity_genus/threshold_4e-04/analysis_cohort.csv" \
  --observed-output ../Chapter4_Zenodo/outputs/sensitivity_genus/threshold_4e-04 \
  --permutations 999 \
  --batch-size 10 \
  --jobs -1 \
  --output ../Chapter4_Zenodo/outputs/permutation_tests/combined_genus_bernoulli
```

### Morphology proportional L2 logistic regression: family

```bash
./run_permutation_tests.sh \
  --analysis-name morphology_family_logistic_l2 \
  --classifier logistic_l2 \
  --method morph \
  --taxonomic-level Family \
  --threshold 0.00040 \
  --feature-table "../Chapter4_Zenodo/inputs/Chris_Count_Data_Family_RA.csv" \
  --soil "../Chapter4_Zenodo/inputs/ALL_Sample_Soil_Features_cleaned_distance_prec_temp_KG_raw_rc_and_nonchim_Aug26.csv" \
  --cohort-file "../Chapter4_Zenodo/inputs/cohorts/main_175_samples.csv" \
  --observed-output ../Chapter4_Zenodo/outputs/cross_validation \
  --permutations 999 \
  --batch-size 10 \
  --jobs -1 \
  --output ../Chapter4_Zenodo/outputs/permutation_tests/morphology_family_logistic_l2
```

The two BernoulliNB commands can be run independently before the logistic
command. The script parallelizes permutations while keeping each logistic
inner search serial, preventing nested CPU oversubscription.

To benchmark first, replace `--permutations 999` with `--permutations 10`.
Rerunning the same command later with `--permutations 999` continues from the
existing checkpoint because permutation indices and seeds are deterministic.
An interrupted run is resumed by submitting the identical command again.

The permutation-level test statistics and final result are retained separately:

| File | Description |
|---|---|
| `permutation_scores.csv` | exactly one row per permutation: its seed, mean of 100 outer-fold macro recalls, runtime, and warning count |
| `permutation_summary.csv` | the single observed mean, number of permutation means at least as large as it, and the raw empirical p-value |
| `run_configuration.csv` | complete two-column analysis definition, readable in Excel, Numbers, or a text editor and used to validate resumed runs |

Fitted models, shuffled datasets, predictions, coefficients, and permuted
fold-level scores are discarded rather than written to disk. Statistical
significance is determined by counting how many of the 999 permutation means
are greater than or equal to the observed mean. No fold-by-fold observed-null
comparison is performed. No histogram or density plot is generated; the
inferential result is the raw empirical p-value in
`permutation_summary.csv`.

## DOME-aligned ML reporting table

The following is a project-specific adaptation of the **Optimization, Model
and Evaluation** portions of DOME Supplementary Table 1. Data-provenance items
are intentionally omitted because they are documented in the manuscript. The
structure is adapted and paraphrased rather than copied verbatim.

Source: Walsh et al., *DOME: recommendations for supervised machine learning
validation in biology*, Nature Methods 18, 1122-1127 (2021),
[article](https://doi.org/10.1038/s41592-021-01205-4) and
[Supplementary Table 1](https://media.springernature.com/original/springer-static/esm/art%3A10.1038%2Fs41592-021-01205-4/MediaObjects/41592_2021_1205_MOESM1_ESM.pdf).

| DOME area | Reporting item | Implementation in this project |
|---|---|---|
| Optimization | Algorithms | Bernoulli naive Bayes and multinomial logistic regression with L2 or elastic-net regularization. Ten prespecified representation/model/scaling configurations are evaluated for each measurement method. |
| Optimization | Meta-prediction | None. No stacking, voting or reuse of predictions from another trained model. |
| Optimization | Data encoding | Taxon-family abundance tables are encoded as binary presence/absence, row-wise proportions or multiplicative-zero-replaced CLR values. Standard scaling is optional only for logistic configurations. |
| Optimization | Tunable parameters | Bernoulli `alpha=0.5` is fixed. Logistic `C` is tuned over `logspace(-4,4,9)`; elastic net also tunes `l1_ratio` over 0.25, 0.50 and 0.75. Solver, class weighting, iteration limits and tuning scorer are explicit run arguments. |
| Optimization | Number of parameters | For \(f\) features and three classes, fitted logistic output contains approximately \(3f\) coefficients plus three intercepts. BernoulliNB estimates a class-conditional presence probability for every class-feature pair plus class priors. Exact \(f\) is method-specific. |
| Optimization | Features | Columns are family-level taxa. No supervised feature selection is performed. Method matrices retain different feature sets. Cohort-wide zero-only columns and prespecified unwanted taxon columns are removed before CV. |
| Optimization | Overfitting control | The study has many more features than samples for some methods. L2/elastic-net shrinkage and nested CV are used; outer test partitions are excluded from hyperparameter selection. No claim is made that small sample size is eliminated as a limitation. |
| Optimization | Regularization | Logistic models use L2 or elastic-net regularization. `C` is selected separately inside every outer training partition. Bernoulli probabilities use Jeffreys smoothing. |
| Optimization | Configuration availability | Commands, defaults, grids, seeds and configuration identity are documented here. `fold_metrics.csv` and `hyperparameter_selection_counts.csv` retain selected values. The final public repository URL and license should match the manuscript's code-availability statement. |
| Model | Interpretability | Logistic coefficients and intercepts are exported for every outer fit. Interpretation depends on scaling and representation; CLR coefficients are log-ratio contrasts. BernoulliNB is interpretable through priors and conditional presence probabilities. |
| Model | Output | Each fitted estimator returns a three-class label and probabilities for Arid, Cold and Temperate. Outer-test predictions and probabilities are saved per sample. |
| Model | Execution time | Runtime depends strongly on CPU workers and convergence. The default full analysis requires approximately 274,000 fits. Wall-clock time and final hardware should be recorded for the publication run; the current scripts do not benchmark runtime automatically. |
| Model | Software availability | Python source is contained in this repository. Core dependencies are NumPy, pandas, PyArrow, scikit-learn and scikit-bio; statistical comparison additionally uses SciPy and Matplotlib. Archive the final code revision and environment file. |
| Evaluation | Evaluation design | Internal nested repeated stratified five-fold CV: 20 outer repetitions and five inner folds. All methods/configurations share identical outer splits. There is no geographically independent external test set. |
| Evaluation | Performance measures | Primary tuning metric is macro recall by default. Secondary results include macro-F1, class-specific recall, micro recall/accuracy, other precision/recall/F1 averages, confusion matrices, macro OVR ROC AUC and log loss. |
| Evaluation | Comparisons | All model results are reported descriptively. After two model configurations are chosen, trnL, ITS2, morphology and combined trnL+ITS2 are compared pairwise within each chosen model. |
| Evaluation | Uncertainty and significance | Method effects are raw paired score differences evaluated with paired, two-sided Nadeau–Bengio corrected resampled t-tests and corrected confidence intervals. Two-sided raw p-values are retained. Holm adjustment is optional in the single-run comparison and is the default in the sensitivity wrapper, using the documented correction scope. Model-selection and spatial-dependence limitations must accompany inference. |
| Evaluation | Evaluation-file availability | Fold metrics, sample-level predictions, confusion counts, hyperparameter frequencies, pairwise test tables, analysis settings and plots are written as reusable files. These should accompany the paper or repository where permitted. |

## ML reporting checklist for the manuscript

At minimum, report:

- the 175-sample ML cohort and class counts;
- the four method identifiers and method-specific number of features;
- every preprocessing and representation definition;
- CLR zero-replacement value;
- whether scaling and class weighting were used;
- all ten candidate configurations;
- software/package versions;
- outer folds, repeats, inner folds and random seed;
- exact \(C\) and `l1_ratio` grids;
- inner tuning metric;
- how ties and boundary selections were handled;
- mean and variability for all prespecified metrics;
- class-specific recall and confusion matrices;
- selected-\(C\), selected-`l1_ratio` and convergence summaries;
- the descriptive rule used to choose the two models;
- whether model choice was data-informed;
- the metric used for method inference;
- the Nadeau–Bengio corrected resampled t-test formula and test/train ratio;
- raw effect sizes and corrected confidence intervals;
- whether p-values were unadjusted or Holm-adjusted;
- availability of fold-level scores, predictions, code and environment;
- absence of external or spatially grouped validation.

## Limitations and interpretation

### Small sample size and high dimensionality

Only 175 samples are available, while some feature matrices contain many more
taxa than samples. Repeated nested CV uses the available observations
efficiently and prevents hyperparameter leakage, but it cannot create new
independent biological information. Estimates may remain variable and
sensitive to the particular cohort.

### Spatial dependence

Samples from nearby locations cannot be separated into grouped folds without
making the already small training partitions inadequate. Ordinary stratified
CV therefore allows geographically close samples to occur in training and
test partitions.

The reported performance should be interpreted as internal discrimination
within the observed sampling domain. It is not evidence of transfer to new,
geographically independent regions. Spatial autocorrelation can reduce the
effective sample size and make performance optimistic. The Nadeau–Bengio
correction addresses repeated-CV overlap, not biological or spatial
correlation.

### No external validation

There is no independent external dataset. Outer CV is an internal performance
estimate. Full-data training metrics are not validation metrics.

### Reuse of CV results for model choice

The same nested-CV results are inspected to choose two model configurations
and then used for method comparisons. Statistical findings are therefore
conditional on that selection. The complete candidate results and selection
criteria should be reported to reduce selective-reporting risk.

### Multiple comparisons

Four methods create six pairwise tests within each chosen model. Unadjusted
p-values do not control the family-wise false-positive rate. If adjustment is
not used, emphasize effect sizes and corrected confidence intervals and label
the hypothesis tests exploratory.

### Metric interpretation

Macro recall weights climates equally but does not directly penalize false
positive assignment into a class. Macro-F1 adds precision, while micro recall
equals accuracy and is influenced by class frequency. Conclusions should be
based on the planned collection of metrics rather than whichever metric gives
the most favorable ranking.

## References

- Walsh I, Fishman D, Garcia-Gasulla D, et al. DOME: recommendations for
  supervised machine learning validation in biology. *Nature Methods*.
  2021;18:1122-1127. [doi:10.1038/s41592-021-01205-4](https://doi.org/10.1038/s41592-021-01205-4).
- Nadeau C, Bengio Y. Inference for the generalization error. *Machine
  Learning*. 2003;52:239-281.
- scikit-learn developers. [Statistical comparison of models using grid
  search](https://scikit-learn.org/stable/auto_examples/model_selection/plot_grid_search_stats.html).
