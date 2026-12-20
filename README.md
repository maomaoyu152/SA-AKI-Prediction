# Severe AKI prediction at ICU hour six in adults with sepsis

This study estimates the risk of a first recorded episode of stage 2 or 3 acute kidney injury (AKI) after the sixth hour of intensive care. Follow-up ends at ICU hour 24, hospital discharge or death, whichever comes first. The primary outcome uses serum creatinine and kidney replacement therapy. Sensitivity analyses also examine urine output.

[Analysis scripts](analysis/work) · [Model inputs in Chinese](localcore/输入约定.md) · [Figure code](figures/render.py) · [Study calculator](https://earlypredictionmodel.shinyapps.io/sepsis-aki/)

## Cohort

We selected the first eligible ICU stay for each patient aged 18–89 years. Culture and antibiotic records could precede ICU admission. Both events had to occur by hour six and meet the timing criteria in [pairs.py](analysis/work/v331/pairs.py). We excluded AKI before the sepsis index and severe AKI through hour six. Patients with stage 1 AKI at hour six could remain eligible.

Of 9,756 patients who met the clinical criteria, 1,116 lacked a classifiable outcome. The analysis cohort is labelled `S9c` in the selection tables.

| Group | Patients | Severe AKI events |
| --- | ---: | ---: |
| Development | 4,922 | 293 |
| Later evaluation | 3,069 | 273 |
| Uncertain period | 649 | 43 |
| **Total** | **8,640** | **609** |

The study uses inferred calendar periods from one hospital. Patients whose intervals crossed the cutoff or could not be assigned to a period contributed only to full-cohort analyses. Three repeats of fivefold cross-validation included all 8,640 patients. The later cohort overlaps this population, and some later results informed model selection. There was no independent external cohort. Performance in a new population may be lower.

## Models

| Model | Identifier | Inputs and fitting |
| --- | --- | --- |
| LightGBM | `M3direct` in training, `Direct` in the tables | 8 baseline variables, 29 latest available measurements, 4 changes and 10 renal features. The model uses 144 boosting rounds. |
| Time-decay GRU | `Nine_renal` | Six hourly intervals for 29 variables, with observation indicators, time since measurement and counts. The network also uses the 8 baseline variables. |
| Logistic regression | `Ridge` and `RCS` | Linear and spline specifications of the 51 tabular predictors, with ridge regularization. |

Each training partition supplies its own preprocessing parameters. The GRU trains for nine epochs. A second logistic regression combines the logit of the GRU probability with the ten renal features. This regression uses out-of-fold predictions during development. For later evaluation, we averaged probabilities across ten seeds before taking the logit and applying the second stage.

In the later cohort, the AUROC was 0.8915 for LightGBM and 0.8631 for the two-stage GRU. The paired comparisons use unrounded predictions. The [aggregate results](publicsite/summary.json) also include the two regression models. The calibration, conformal prediction and restricted-cohort analyses use separate fits.

## Check the source

From the repository root, run

```shell
python -B reproduce.py
```

This checks Python syntax, the analysis entry points and the figure mapping without loading patient data. Some modules start working as soon as they are imported, so the launcher runs each analysis step in a separate Python process. A complete run from an empty workspace has not been independently verified for this release.

## Reproduce the analysis

The extraction requires individual access to [MIMIC-IV 3.1](https://physionet.org/content/mimiciv/3.1/) and [MIMIC-IV-ED 2.2](https://physionet.org/content/mimic-iv-ed/2.2/). The repository contains code and aggregate results. Patient records, split assignments, predictions and fitted parameters remain in the controlled environment. Follow the [PhysioNet guidance on derived data and models](https://physionet.org/news/post/mimic-derived-datasets-models/).

The analysis ran on Windows x64 with Python 3.9.13 and CPU training. The original PyTorch build was `2.7.1+cu118`. The requirements file pins the base version. To match that build, install the corresponding PyTorch wheel in the analysis environment first.

```shell
python -m pip install -r requirements.txt
```

Set these four PowerShell variables to absolute paths.

| Variable | Contents |
| --- | --- |
| `$MimicRoot` | MIMIC-IV directory with `CHANGELOG.txt` and the original compressed CSV files under `hosp` and `icu`. |
| `$EdArchive` | MIMIC-IV-ED ZIP containing `edstays.csv.gz` and `pyxis.csv.gz` under `mimic-iv-ed-2.2/ed/`. Dispensing records provide indirect evidence of medication exposure. |
| `$PrivateRun` | New directory for the analysis, including protected intermediate files and model outputs. |
| `$PrivateSpill` | Separate new directory for temporary files. The initial check requires more than 20 GiB free. A full run can use substantially more. |

Both output paths must be outside the checkout and separate from each other and the input directories. Keep Python assertions enabled. Some checks depend on the original file versions, row order and cohort counts. The launcher stops if a step fails. For checks that read serialized objects, use only files created by the same local run.

```powershell
python -B -X utf8 reproduce.py --run `
    --mimic $MimicRoot --ed $EdArchive `
    --workspace $PrivateRun --spill $PrivateSpill
```

### Where the results come from

| Folder | Analysis |
| --- | --- |
| [legacy](analysis/legacy) | Source tables, SQL, measurement definitions and shared model functions. The older cohort script supplies definitions only. |
| [v331](analysis/work/v331) | Infection evidence, medication orders, kidney criteria and eligibility timeline. |
| [s9c](analysis/work/s9c) and [s9c_renal](analysis/work/s9c_renal) | First eligible stay, hourly sequences, baseline profiles, competing events and alternative kidney criteria. |
| [nt34](analysis/work/nt34) | GRU and control networks, second-stage regression, calibration and evaluation. |
| [v35](analysis/work/v35) and [v36](analysis/work/v36) | LightGBM fitting, model comparisons, resampling, transport analyses, risk updates and SHAP. |
| [plus36](analysis/work/plus36) | Regression comparators, subgroup refits, integrated gradients, uncertainty, plot inputs and intermediate Word tables. |
| [workflow](analysis/workflow) | Temporary storage and result checks. |

The dated analysis plans describe the decisions made at each stage. The [V3.6 plan](analysis/work/v36/plan36.md) and [supplementary analyses](analysis/work/plus36/plan.md) document the final model choices and subsequent comparisons.

## Figures

Use a separate plotting environment with Python 3.14 and a Chinese font such as Microsoft YaHei. Run the following commands after the analysis finishes.

```powershell
python -m pip install -r figures/requirements.txt
python -B -X utf8 reproduce.py --plot --workspace $PrivateRun
```

The launcher reads 36 aggregate tables from `$PrivateRun/work/plus36/tables` and creates a new `plot` directory. Eight main figures and ten supplementary figures are written to `plot/output` in PNG and PDF format. The `TIFF` subdirectory contains 600 dpi RGB images with lossless LZW compression. Check the fixed labels and axis limits against the new results.

## Reproduce individual scores

Use Python 3.12 in a separate, access-controlled copy of the source. The parameter exporter expects the `work` subdirectory of a completed run. It creates `localcore/weights` and stops if that directory already exists. Keep this copy outside public repositories.

```powershell
python -m pip install -r localcore/requirements.txt
$Work = Join-Path $PrivateRun 'work'
python localcore/export.py $Work
python localserver.py
```

Open [the local calculator](http://127.0.0.1:8178/). The scorer assumes the cohort criteria and timing rules have already been applied. The [input specification](localcore/输入约定.md) gives the units, missing-value conventions and a worked example. To compare scores with the original local predictions, install pandas and pyarrow and run `python localcore/check.py $Work`.

### Browser version

The browser implementation in [publicsite](publicsite) reads the original model JSON and performs inference within a sandboxed frame. The frame blocks network requests. The repository does not include the model file. To open this implementation locally, use a separate Python 3.12 environment.

```shell
python -m pip install -r publicsite/requirements.txt
python -m shiny run publicsite/app.py
```

The browser exporter checks the two original parameter files before writing a JSON file. In the authorized scoring environment, run `python localcore/browser_export.py $PrivateJson`, where `$PrivateJson` is a new file path ending in `.json` outside the repository. The browser checks the SHA-256 digest of the original release. For independently fitted parameters, use the Python scorer after checking feature order and preprocessing.

To rebuild the site's aggregate statistics, run `python buildsite.py "$Work/plus36/tables"` in the scoring environment and review `publicsite/summary.json` before distribution. The models have not been evaluated prospectively for clinical use.
