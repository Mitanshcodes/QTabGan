<div align="center">

# QTabGAN Reproduction Study

### Does a quantum circuit make better synthetic tabular data?

Independent reconstruction · Controlled comparisons · Reproducible experiments

![PyTorch](https://img.shields.io/badge/PyTorch-models_%26_training-EE4C2C?style=flat-square)
![PennyLane](https://img.shields.io/badge/PennyLane-reference_simulator-663399?style=flat-square)
![Optuna](https://img.shields.io/badge/Optuna-hyperparameter_search-2563EB?style=flat-square)
[![MIT license](https://img.shields.io/badge/License-MIT-374151?style=flat-square)](LICENSE)

University of Maryland · FIRE · Quantum Machine Learning

</div>

## The question

Real tables combine numbers, categories and relationships between columns. Generating plausible rows is useful only if those relationships survive: a predictor trained on generated data should still work on real people.

[QTabGAN](https://arxiv.org/abs/2602.12704v2) proposes a hybrid generator: a small quantum circuit produces a probability vector, and a classical neural network turns it into a table row. This project reconstructs that design and asks:

1. Can an independent implementation approach the paper's reported Adult results?
2. Does the quantum source add value compared with ordinary Gaussian noise?

The engineering work spans a differentiable circuit simulator, conditional GAN training, hyperparameter search, statistical evaluation and experiment reporting.

> **Main finding:** Systematic tuning substantially improved this reconstruction. On Adult, the tuned quantum and Gaussian models reached similar downstream macro F1; the planned five-seed composite-score comparisons did not detect a statistically significant overall quantum advantage. The Gaussian recipes required less measured training time.
>
> This is evidence from one dataset and simulator experiments—not proof that the approaches are equivalent, or a general claim about quantum machine learning.

**Explore:** [Architecture](#architecture) · [Results](#results) · [Experiments](#experiment-design) · [Figures](#figures) · [Run locally](#run-locally) · [Repository map](#repository-map) · [Limitations](#limitations)

For the complete research account, start with [DETAILS.md](DETAILS.md). For the experimental record and decisions, see [REPRODUCIBILITY.md](REPRODUCIBILITY.md) and the [written search plan](runs/optuna/PLAN.md).

## Architecture

```mermaid
flowchart LR
    Q["8-qubit circuit"] --> P["256 probabilities"]
    P --> M["Classical mapper"]
    Z["Gaussian noise: control"] --> M
    Y["Income label"] --> M
    M --> F["Generated row"]
    F --> D["Discriminator"]
    R["Real row"] --> D
    Y --> D
```

The quantum and Gaussian inputs are alternative generator sources, not inputs used together.

- **Circuit:** Hadamard initialization, optional per-row RY noise encoding, trainable RY/RZ rotations and a ring of CNOT gates. The selected quantum recipe uses 8 qubits, 4 layers and 300 measurement shots per generated row.
- **Mapper and discriminator:** label-conditioned feed-forward networks implemented in PyTorch, with configurable widths, output handling, losses and update schedules.
- **Simulator:** a batched statevector implementation checked against PennyLane for probabilities and gradients. Finite-shot samples are used in the forward pass; backpropagation uses a straight-through surrogate through exact probabilities. This is not hardware parameter-shift training.

Implementation: [model.py](qtabgan/model.py) · [sim.py](qtabgan/sim.py) · [configuration provenance](qtabgan/config.py)

### Controls and baselines

| Version | What it tests |
|---|---|
| Quantum | Circuit-derived latent input followed by a classical mapper |
| Gaussian control | Ordinary normal random input in the same model family |
| Frozen quantum | Whether updating the circuit matters in the earlier matched experiment |
| CTGAN | An established classical tabular generator, run with default settings |
| Independent marginals | A reference that preserves individual columns but destroys their relationships |
| Real-copy reference | A metric reference using real training rows as synthetic data |

Early matched runs hold the classical architecture fixed. Final search winners can have different network widths and training settings: they compare independently tuned recipes under equal trial budgets. The often-quoted **64-parameter difference** applies to an early matched configuration, not every final winner.

### Data

The experiments use the label-encoded Adult census table distributed with CTAB-GAN+: **48,842 rows and 14 columns**, including the income target. The task is to predict income above $50,000; approximately 24% of rows belong to that class.

| Split | Rows | Purpose |
|---|---:|---|
| Training during search | 31,258 | Fit the generator |
| Validation | 7,815 | Select settings |
| Held-out test | 9,769 | Evaluate selected configurations |

Confirmation generators use the full 39,073-row training portion. Splits are stratified with a fixed split seed. Numeric preprocessing follows the paper's clipping and scaling approach; categories are one-hot encoded. Preprocessing is fitted on generator-training rows.

## Results

### Can generated data train a useful predictor?

A 100-tree random forest is trained on each data source and evaluated on the same **9,769 real test rows**. Values below are mean ± sample standard deviation over five generator seeds; the real-data reference varies the forest seed instead.

| Training data | Accuracy | Macro F1 | AUROC |
|---|---:|---:|---:|
| First-pass QTabGAN | 0.709 ± 0.102 | 0.534 ± 0.087 | 0.653 ± 0.113 |
| Tuned QTabGAN | 0.807 ± 0.024 | **0.756 ± 0.015** | 0.875 ± 0.008 |
| Tuned Gaussian control | 0.829 ± 0.010 | **0.756 ± 0.010** | 0.871 ± 0.014 |
| Default CTGAN | 0.829 ± 0.005 | 0.759 ± 0.008 | 0.880 ± 0.004 |
| Real training data | 0.861 ± 0.003 | 0.797 ± 0.003 | 0.909 ± 0.001 |

**Read the metrics:** accuracy is the fraction of correct predictions; macro F1 weights both income classes equally; AUROC measures ranking across decision thresholds. AUROC is not accuracy. Always predicting the majority class already gives about 76.1% accuracy, which is why accuracy alone is insufficient.

Source: [five-seed results table](figures/teammate_style/results_table.md) and [cached forest evaluations](runs/teammate_style/rf_eval.json). These are the newer RF results, not the original five-classifier gap evaluation.

### What improved?

The newer RF evaluation improves from **0.534 to 0.756 macro F1** between the first-pass and tuned QTabGAN configurations. Within-class numeric variation increases from roughly **17% to 84%** of the real-data level, indicating a substantial reduction in repetitive output. The Gaussian control retains roughly 86% of real variation.

![Validation accuracy, macro F1, AUROC and average precision over training](figures/teammate_style/fig1b_validation_scores.png)

*Validation diagnostics: three seeds per model, evaluated every ten epochs. Lines show means and shaded bands show the seed minimum–maximum range, not confidence intervals. These curves are separate experiments from the five-seed test table.*

### Does the quantum source help overall?

The original confirmation study evaluates utility with five classifiers and combines F1 deficit, categorical JS distance and association error into a declared tuning score:

```text
score = (F1 deficit / 0.2365
       + categorical JS distance / 0.3299
       + association error / 2.906) / 3
```

Lower is better. The fixed scales come from pooled historical search results; this is a project-specific objective, not a standard benchmark or an accuracy percentage.

| Validation-ranked pair | Quantum score | Gaussian score | Paired p-value |
|---|---:|---:|---:|
| Quality rank 1 | 0.235 ± 0.037 | 0.255 ± 0.018 | 0.381 |
| Quality rank 2 | 0.222 ± 0.021 | 0.248 ± 0.020 | 0.222 |

Five seeds per configuration; score-comparison p-values are uncorrected. These comparisons did not detect a significant overall advantage. They do not establish equivalence. Individual metrics have different tradeoffs; the complete pairwise tests and their correction family are in [runs/confirm/summary.md](runs/confirm/summary.md).

## Experiment design

| Stage | Budget | Purpose |
|---|---|---|
| Initial reconstruction | Hand-selected settings and early controls | Establish a working implementation and diagnose collapse |
| Random search | 20 configurations per arm | Explore missing settings with matched shared choices |
| Sensitivity screening | 112 runs; 40 epochs; two seeds per configuration | Identify settings with substantial local effects |
| Quality search | 40 Optuna trials per arm; up to 60 epochs | Optimize the same quality objective |
| Paper-matching search | A separate 40 trials per arm | Approach reported gaps under an explicitly inferred evaluator |
| Confirmation | Six configurations × five seeds; 150 epochs | Evaluate validation-selected candidates on the test split |
| Training-length study | Two selected recipes × three seeds; 300 epochs | Describe quality changes with longer training |

Optuna uses TPE and successive-halving pruning, with the first check at epoch 20. Each quality study has 21 completed and 19 pruned trials. Equal trial counts are **not equal compute budgets**. The [plan](runs/optuna/PLAN.md), [search reports](runs/optuna/report_score.md) and [SQLite studies](runs/optuna/studies.db) preserve the decisions and outcomes.

### Evaluation choices matter

Two complementary evaluations appear in this repository:

1. **CTAB-GAN+-style evaluation:** train classifiers on real and synthetic data; report real-minus-synthetic accuracy, F1 and AUC deficits, averaged over five classifiers in confirmation.
2. **RF diagnostics:** train a single 100-tree random forest on a full generated table and report absolute test scores, as in the results table above.

They differ in preprocessing and synthetic training-row usage, so their F1 numbers should not be interchanged. Statistical fidelity metrics compare generated data with the full real table, including test rows; those statistics are not entirely holdout-isolated.

The paper-matching study uses **unscaled kNN as a guess** at the unpublished evaluation. Real-data accuracy is approximately 0.778 versus the paper's 0.776. The closest confirmed Gaussian configuration has an accuracy deficit of −0.36 ± 0.38 percentage points and weighted-F1 deficit of 0.0069 ± 0.0029. This approximates reported gaps under an inferred protocol; it does not recover the authors' actual evaluation.

### What still does not match?

- Both tuned recipes smooth over Adult's strong spike at exactly 40 working hours per week.
- Matching an average or spread does not ensure the full numeric distribution is correct.
- Tuned QTabGAN has higher high-income recall in the RF evaluation, but lower accuracy than the Gaussian control. That is a precision–recall tradeoff, not an overall win.
- The selected quantum recipes took about 1.7–11× the measured training time of their rank-matched Gaussian recipes. Runs shared a CPU and used different settings; this is a recipe-cost comparison, not an intrinsic quantum-hardware slowdown estimate.

The earlier **1.51 → 0.22** composite-score progression uses historical two-seed literal-settings results and five-seed tuned results. The newer five-seed literal-settings rerun scores approximately **1.37**. Keep those generations of results distinct when quoting improvements.

## Figures

| Evidence | Figure |
|---|---|
| Ranking and precision–recall on real test rows | [ROC and PR curves](figures/teammate_style/fig2_roc_pr.png) |
| Numeric distribution strengths and failures | [Empirical CDFs](figures/teammate_style/fig3_cdfs.png) |
| Cross-seed results and composite scores | [Forest plot](figures/teammate_style/fig4_forest.png) |
| Numeric variation and category coverage | [Diversity checks](figures/teammate_style/fig6_diversity.png) |
| Optimization history and approximate parameter importance | [Optuna](figures/teammate_style/fig7_optuna.png) |
| Relationships between columns | [Association heatmaps](figures/fig5_correlation_heatmaps.png) |

Each plot has source and interpretation notes: [newer figure guide](figures/teammate_style/README.md) · [original figure guide](figures/FIGURES.md). Captions matter: some plots show one seed, others means across seeds; some are validation experiments, others test evaluations. Descriptive figure recipes were selected using confirmation-test scores, so they are not independent new confirmation.

## Run locally

### Set up an environment

```bash
git clone https://github.com/Mitanshcodes/QTabGan.git
cd QTabGan
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install optuna matplotlib
bash scripts/get_data.sh
```

`optuna` and `matplotlib` are needed for search and plotting but are not currently listed in `requirements.txt`. Its core versions record the experiment environment; CTGAN is not pinned there (the reported version was a development build). Installation and exact rerun behavior depend on available package versions and platform support.

On PowerShell, activate with `.venv\Scripts\Activate.ps1`. Bash scripts require Git Bash, WSL or another Bash environment. Alternatively, place the [CTAB-GAN+ Adult.csv](https://github.com/Team-TUD/CTAB-GAN-Plus/blob/main/Real_Datasets/Adult.csv) at `data/Adult.csv`; the expected shape is 48,842 × 14. Raw data is not committed here.

### Start small

```bash
python -m pytest -q tests
python scripts/run.py --epochs 5 --eval quick --tune --out runs/readme_demo/quantum
python scripts/run.py --epochs 5 --eval quick --tune --source gaussian --out runs/readme_demo/gaussian
```

These are smoke experiments, **not** the final tuned configurations. The quantum command uses the configuration defaults; the early matched Gaussian example changes the latent source.

The seven core tests cover simulator probability/gradient agreement with PennyLane, finite-shot behavior, preprocessing, split sizes, circuit updates and frozen-circuit behavior. Run them in your environment; their presence is not a claim that they passed on every machine.

Inspect the documented configuration choices with `python -m qtabgan.config`. A run writes `result.json`, `history.json` and a locally generated `fake.csv` to its output directory.

### Reproduction workflows

<details>
<summary><strong>Search, confirmation and training-length commands</strong></summary>

```bash
python scripts/reference_points.py --out runs/reference
bash scripts/screen.sh
JOBS=6 bash scripts/optuna_pipeline.sh
bash scripts/training_length.sh
python scripts/summarize.py final runs/confirm runs/reference/result.json
```

The checked-in scripts use their recorded output paths and may resume or skip completed work already in `runs/`. Running them in this checkout does **not** automatically produce a new independent rerun. Use a separate experiment copy and fresh destinations when reproducing from scratch; inspect each script's path/selection rules first. `OPTUNA_ROOT` supports a separate search database, but confirmation and figure scripts also have their own fixed paths.

Parallel runs can be expensive. Set concurrency for your machine; do not interpret historical timing as a runtime guarantee.

</details>

<details>
<summary><strong>Rebuild the figures</strong></summary>

```bash
python scripts/make_figures.py
python scripts/make_teammate_figures.py
```

Some figures rebuild from committed metrics and histories. Distribution plots and fresh RF evaluation also need original data and generated `fake.csv` tables, which are not committed. The cached RF metrics support inspection, not a fresh independent evaluation. [teammate_style.sh](scripts/teammate_style.sh) records the additional runs, but retained result files alone cannot recreate missing synthetic tables without training.

</details>

## Repository map

```text
qtabgan/
  config.py       Model settings and paper/ambiguous/unstated provenance
  data.py         Dataset split, preprocessing and decoding
  sim.py          Batched differentiable statevector simulator
  model.py        Latent sources, mapper, discriminator and training
  evaluate.py     Utility deficits, fidelity metrics and paper-guess evaluation
  diagnostics.py  RF scores, calibration error and diversity diagnostics
scripts/          Training, search, confirmation and plotting entry points
tests/            Core simulator and pipeline correctness checks
runs/             Configurations, histories, metrics, logs and Optuna studies
figures/          Exported graphs, PDFs and interpretation notes
DETAILS.md        End-to-end research account
REPRODUCIBILITY.md Historical results, experimental choices and caveats
```

The source is an independent QTabGAN reconstruction. An earlier CTGAN-generator modification tested a different architecture; it is not the implementation used for the main QTabGAN study. The current CTGAN runner imports the classical `ctgan` package.

## Limitations

- **Scope:** one dataset, simulator experiments and a limited search budget. No real quantum-hardware experiment is reported.
- **Statistical power:** five confirmation seeds do not establish equivalence. Seed indices are paired; random streams need not be identical.
- **Model selection:** some figures use the recipe with the best mean confirmation-test score and are descriptive.
- **Baseline budget:** CTGAN was not given the same hyperparameter search, so this is not a state-of-the-art benchmark claim.
- **Implementation uncertainty:** the paper leaves training choices unclear. The inventory's counts of stated, ambiguous and unstated settings refer to a particular set of configuration fields.
- **Privacy:** generating synthetic rows does not itself establish a privacy guarantee; privacy leakage was not evaluated.

Potential extensions include extra datasets, tuned CTGAN comparisons, a prespecified equivalence test, and testing a combined output/moment-loss recipe. These are future work, not completed results in this repository.

## References

1. Kumari, S., Achutha, R., & Sivaraman, V. (2026). [QTabGAN: A Hybrid Quantum-Classical GAN for Tabular Data Synthesis](https://arxiv.org/abs/2602.12704v2).
2. Xu, L., Skoularidou, M., Cuesta-Infante, A., & Veeramachaneni, K. (2019). [Modeling Tabular Data Using Conditional GAN](https://arxiv.org/abs/1907.00503). NeurIPS.
3. Zhao, Z., Kunar, A., Birke, R., & Chen, L. Y. (2022). [CTAB-GAN+: Enhancing Tabular Data Synthesis](https://arxiv.org/abs/2204.00401). See also the [public evaluation code](https://github.com/Team-TUD/CTAB-GAN-Plus).
4. Akiba, T., Sano, S., Yanase, T., Ohta, T., & Koyama, M. (2019). [Optuna: A Next-generation Hyperparameter Optimization Framework](https://arxiv.org/abs/1907.10902). KDD.

## License

Code is released under the [MIT License](LICENSE). Dataset and upstream-library terms remain those of their respective sources.
