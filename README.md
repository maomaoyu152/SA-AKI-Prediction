# Severe AKI prediction at ICU hour six in patients with sepsis

This repository contains the analysis source for a single-centre retrospective study using MIMIC-IV 3.1 and MIMIC-IV-ED 2.2. Its research question is whether clinical information available six hours after admission to intensive care helps identify patients with a first recorded severe acute kidney injury (AKI) by ICU hour 24. This code is for research. No bedside or prospective validation has been performed.

## Scope

The analytic cohort uses the first eligible ICU stay per patient aged 18–89 years. It requires compatible infection and organ dysfunction timing, excludes AKI before the sepsis index and severe AKI by hour six, and separates patients with unascertainable outcomes. The primary outcome uses creatinine and kidney replacement therapy criteria after hour six through the earliest of ICU hour 24, hospital discharge or death. Urine output is examined in selected sensitivity analyses. S9c in the funnel is the study cohort. Other branches are methodological comparisons.

| Reference population | People | Recorded severe AKI |
| --- | ---: | ---: |
| Development | 4,922 | 293 |
| Later temporal evaluation | 3,069 | 273 |
| Era uncertain, full cohort analyses only | 649 | 43 |
| Total | 8,640 | 609 |

The inclusion flow starts with ICU stays. After selection of the first qualifying stay, 9,756 people met clinical criteria. Of these, 1,116 lacked a classifiable endpoint. The temporal evaluation uses inferred year intervals from one centre. Some later-period results informed model choices. Repeated five-fold cross-validation overlaps with this cohort. Interpret these analyses in that context.

## Check the source without clinical data

Run this command at the repository root in an ordinary Python environment. It compiles source in memory, checks the entry points, reads the figure mapping and exits. It does not load study modules or contact a database.

```shell
python -B reproduce.py
```

Many of the historical analysis modules perform work when imported. Use the launcher to run them in separate processes in their intended working directories.

## Access and confidentiality

Obtain individual authorized access to [MIMIC-IV 3.1](https://physionet.org/content/mimiciv/3.1/) and [MIMIC-IV-ED 2.2](https://physionet.org/content/mimic-iv-ed/2.2/). Follow the source data use agreements and [PhysioNet guidance for derived data and models](https://physionet.org/news/post/mimic-derived-datasets-models/). Obtain the releases independently through the approved access channels.

The source distribution omits patient records, cohort extracts, labels, participant splits, weights, prediction files and other run artifacts. Keep analysis outputs, logs, caches and temporary files in a secure work directory outside the repository. To export parameters, use a separate local copy of the scoring code in the authorized environment. Never push that copy or its localcore/weights directory. The analytical replay checks may read pickles produced earlier by the same local run. Never load pickles from third parties. Use a clean destination and never upload the working directory to a public code host.

## Reconstruct the analysis

Use an isolated environment. The reference analysis used Windows x64, Python 3.9.13 and CPU training with PyTorch 2.7.1+cu118. The requirements file pins the base PyTorch version. To match the original local build, provision the corresponding wheel from the approved PyTorch source first. Package builds, processor libraries, sorting of exact ties and upstream data versions can affect results. The numerical environment is a historical reference and should be isolated from any web-serving environment.

```shell
python -m pip install -r requirements.txt
```

Keep the compressed CSV files under their original `hosp` and `icu` directories and retain `CHANGELOG.txt` at the MIMIC-IV root. The MIMIC-IV-ED ZIP must include `mimic-iv-ed-2.2/ed/edstays.csv.gz` and `mimic-iv-ed-2.2/ed/pyxis.csv.gz`. Emergency department dispensing information is a proxy for medication exposure. It does not establish actual administration.

The following PowerShell example is for an authorized analyst. Set the four path variables to local absolute paths. Use distinct, new directories for the analysis and spill paths. The launcher stages only the supplied analysis source and launches the full extraction and training. Allow substantial disk and CPU capacity. The initial free-space check of 20 GiB for spill is a lower bound, not a total storage estimate. Some stages run multiple CPU workers. Keep Python assertions enabled.

```powershell
python -B -X utf8 reproduce.py --run `
    --mimic $MimicRoot --ed $EdArchive `
    --workspace $PrivateRun --spill $PrivateSpill
```

The command stops at the first failed step. Investigate deviations before any rerun. Do not remove numerical checks to force a match. Some modules rely on the exact reference release, cohort counts and run order.

| Source folder under `analysis/` | Role |
| --- | --- |
| `legacy/code`, `legacy/v31`–`legacy/v33` | Extraction, SQL, measurement definitions, networks and shared functions. The older cohort script supplies measurement definitions only. |
| `work/v331` | Infection evidence, medication orders, kidney criteria, eligibility timeline and flow. |
| `work/s9c`, `work/s9c_renal` | First eligible stay, sequences, baseline profiles, competing events, creatinine and urine sensitivity analyses. |
| `work/nt34` | Six-hour GRU and controls, model fitting, second stage, calibration and evaluation. |
| `work/v35`, `work/v36` | Feature combinations, fixed-model comparisons, resampling, transport analyses, risk updates and SHAP. |
| `work/plus36` | Clinical cross-checks, restricted refits, regression comparators, integrated gradients, uncertainty, figure inputs and intermediate Word tables. |
| `workflow` | Temporary directory checks and local validation utilities. |

The named analysis plans in the source folders document decisions at different stages. Later choices supersede earlier candidates. The plans and clinical labels retain the study language. The source has been organized for a fresh run, with explicit data and spill roots and without dependencies on historical submission bundles.

## Main model and GRU

The main tree model is `M3direct`, trained in `work/v35/compact35.py` and denoted `Direct` downstream. Its 51 inputs are eight static covariates, 29 latest values, four changes and ten renal features. The GRU uses six hourly bins and 29 non-treatment variables with measurement masks, elapsed time and count information. Preprocessing parameters are estimated within the relevant training partitions. The decay GRU uses nine epochs. During temporal evaluation the ten seed probabilities are averaged before the second-stage transformation. The second stage uses out-of-fold probabilities and ten renal features. The main score is `Nine_renal`. Calibration, conformal prediction and post hoc refits use distinct model files.

Reference temporal AUROCs are approximately 0.8915 for LightGBM and 0.8631 for the decay GRU. Their paired difference uses unrounded scores. The additional analyses compare the GRU with standard and shuffled-sequence controls and evaluate both models under narrower inclusion rules. These references help locate discrepancies and do not establish generalizability.

## Render the figures

After the complete analysis succeeds, the command below reads the generated aggregate tables in `$PrivateRun/work/plus36/tables`. It maps 36 internal filenames to the expected study labels and creates a new `plot` directory within that private run. Use an environment with Chinese fonts such as Microsoft YaHei. A separate plot environment may be used. To match the revised figure layout, use the versions in `figures/requirements.txt` on Python 3.14 for this step.

```powershell
python -B -X utf8 reproduce.py --plot --workspace $PrivateRun
```

The renderer produces eight main and ten supplemental figures as PNG, PDF and 600 dpi RGB TIFF with lossless LZW compression. Output resides under `plot/output` and `plot/output/TIFF`. The plot script has study-specific labels and display ranges. Check these against each run before using any figure. Intermediate Word tables in `work/plus36/report` do not include subsequent journal formatting edits.

## Verification boundary

Source checks validate file structure and syntax. The local numerical checks run during the data-dependent stages, with evidence bound to that run. The full pipeline has not been independently rerun from an empty workspace for this source release. Reproduction of the reported estimates requires the authorized source releases and a completed analysis.


## Interactive prediction

[Open the bilingual calculator](https://earlypredictionmodel.shinyapps.io/sepsis-aki/). Enter baseline characteristics, kidney measurements and the hourly observations available at ICU hour six. A blank CSV template is available for the hourly values. See the [input definitions](localcore/输入约定.md). LightGBM and GRU estimates are shown side by side.

The public app contains the interface, inference code and aggregate study results. To calculate a risk, select the authorized study model JSON once per session. Model verification and inference run in an isolated browser frame with network connections disabled. The form does not send the file or entries to Shiny. The [PhysioNet guidelines](https://physionet.org/news/post/mimic-derived-datasets-models/) cover both derived data and trained models. No model download is hosted here. Use only in an authorized research environment.

Use Python 3.12 to run the same web page locally.

~~~shell
python -m pip install -r publicsite/requirements.txt
python -m shiny run publicsite/app.py
~~~

## Scoring in an authorized local environment

Only use the restricted work area after completing the source pipeline. The two scoring pipelines require separately generated model parameters. Keep the whole checkout that contains the weights in the authorized environment and never push it. Export with the work directory that contains v35, nt34, s9c and v36. See [input definitions](localcore/输入约定.md). The server binds to loopback, uses no external scoring service and is intended for research replication. It does not check phenotype or cohort eligibility. The compact scoring runtime uses a separate environment from the training and figure software.

~~~shell
python -m pip install -r localcore/requirements.txt
python localcore/export.py WORK
python localserver.py
~~~

Open http://127.0.0.1:8178/ locally. The optional comparison script localcore/check.py needs pandas and pyarrow in addition to the listed packages. To recompute site statistics from authorized outputs run python buildsite.py WORK/plus36/tables. Inspect the summaries before any distribution. Do not include model files, patient records or prediction rows in any public bundle.

To package the original study parameters inside an authorized environment, run `python localcore/browser_export.py PATH_OUTSIDE_REPOSITORY.json`. Use a new path in a restricted directory. The exporter checks both original artifacts. The public form accepts only the exact study release by SHA-256. Independently retrained models can differ. Evaluate those with the local Python service after checking preprocessing and parameter compatibility.
