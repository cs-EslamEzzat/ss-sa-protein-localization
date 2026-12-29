# SS+SA: scatter search with simulated annealing for protein localization

Code for the article **"Combining scatter search with simulated annealing for optimizing protein localization prediction"**
(Eslam E. M. Attia, Osman Ali Sadek Ibrahim, Abdelmgeid A. Ali; *Network Modeling Analysis in Health Informatics and Bioinformatics* 15, 106, 2026).
https://doi.org/10.1007/s13721-026-00770-y

Archived version: https://doi.org/10.5281/zenodo.25754391

## Method in brief

- Linear scoring model `L = X W`; the prediction is the class with the highest score.
- Fitness: accuracy on the training set.
- **Scatter search**: 25 initial solutions, a reference set of the 12 best, and every pair of
  reference solutions combined as `α A + (1 − α) B` with random `α`, for 20 generations.
- **Simulated annealing** improves every combined solution: Gaussian steps (σ = 0.2), initial
  temperature 250, cooling rate 0.98, 400 iterations.
- The initial population is drawn from one of six distributions: normal, uniform, lognormal,
  exponential, gamma or Cauchy.

## Evaluation protocol

- UCI E. coli (336 proteins, 7 attributes, 8 classes) and Yeast (1484 proteins, 8 attributes, 10 classes).
- One stratified 80/20 split (`random_state = 42`), weighted precision, recall and F1.

## Usage

Python 3.9 or newer.

```bash
pip install -r requirements.txt
python ss_sa_protein_localization.py --dataset ecoli --drop-first-row   # setup of the article
python ss_sa_protein_localization.py --dataset ecoli                    # all 336 proteins
python ss_sa_protein_localization.py --dataset yeast
python ss_sa_protein_localization.py --quick                            # smoke test
python ss_sa_protein_localization.py --help                             # all options
```

The dataset is downloaded from UCI; use `--data FILE` for a local copy. Add `--seeds 42 43 44` to
repeat the search.

## Files

| Path | Content |
|---|---|
| `ss_sa_protein_localization.py` | Command-line version with seeds and saved results |
| `notebook/original_notebook.ipynb` | The original research notebook, unmodified |
| `results/article_table11_ecoli.csv` | E. coli results reported in the article (Table 11) |
| `results/article_table9_yeast.csv` | Yeast results reported in the article (Table 9) |

Running the script writes its own tables and figures to `results/ecoli/` or `results/yeast/`.

## Results reported in the article

**E. coli** (Table 11)

| Initialization | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Uniform | 0.9254 | 0.9398 | 0.9254 | 0.9281 |
| Exponential | 0.9104 | 0.9151 | 0.9104 | 0.9093 |
| Cauchy | 0.8657 | 0.8805 | 0.8657 | 0.8717 |
| Normal | 0.8657 | 0.9214 | 0.8657 | 0.8678 |
| Lognormal | 0.8358 | 0.8731 | 0.8358 | 0.8363 |
| Gamma | 0.8060 | 0.8811 | 0.8060 | 0.8226 |

**Yeast** (Table 9)

| Initialization | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| Cauchy | 0.5758 | 0.5528 | 0.5758 | 0.5543 |
| Normal | 0.5657 | 0.5509 | 0.5657 | 0.5504 |
| Lognormal | 0.5488 | 0.5309 | 0.5488 | 0.5270 |
| Gamma | 0.5354 | 0.4954 | 0.5354 | 0.5059 |
| Exponential | 0.5253 | 0.5208 | 0.5253 | 0.5045 |
| Uniform | 0.5253 | 0.4875 | 0.5253 | 0.5026 |

These values are copied from the article. The search is stochastic and the original runs did not use
a fixed seed, so a new run gives different values, which can be lower than those reported.

## Notes

- The SS+SA settings above are taken from the original notebook.
- `--drop-first-row` gives the E. coli test set of the article (67 proteins): the original notebook
  read the first protein as a header line.

## Data

UCI Machine Learning Repository: [E. coli](https://archive.ics.uci.edu/dataset/39/ecoli),
[Yeast](https://archive.ics.uci.edu/dataset/110/yeast).

## License

MIT License (see `LICENSE`).
