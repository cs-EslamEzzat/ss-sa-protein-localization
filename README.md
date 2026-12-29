# SS+SA: scatter search with simulated annealing for protein localization

Code for the article **"Combining scatter search with simulated annealing for optimizing protein localization prediction"**
(Eslam E. M. Attia, Osman Ali Sadek Ibrahim, Abdelmgeid A. Ali; *Network Modeling Analysis in Health Informatics and Bioinformatics* 15, 106, 2026).
https://doi.org/10.1007/s13721-026-00770-y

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
| `results/ecoli/`, `results/yeast/` | Ten seeds (42 to 51), setup of the article |
| `results/ecoli_336/` | Ten seeds with all 336 E. coli proteins |
| `results/ecoli/uniform_100_seeds.csv` | 100 further seeds for the uniform distribution |

## Results over repeated runs

The original notebook did not fix a random seed, so the values in the article come from single runs
that cannot be repeated exactly. The tables compare them with ten seeded runs of this code.

**E. coli** (335 proteins, 67 in the test set)

| Initialization | Article accuracy | Mean accuracy ± SD | Min to max | Mean F1 ± SD |
|---|---|---|---|---|
| Normal | 0.8657 | 0.8448 ± 0.0283 | 0.8060 to 0.8955 | 0.8457 ± 0.0332 |
| Uniform | 0.9254 | 0.8313 ± 0.0498 | 0.7463 to 0.8955 | 0.8336 ± 0.0489 |
| Lognormal | 0.8358 | 0.8478 ± 0.0220 | 0.8209 to 0.8806 | 0.8494 ± 0.0196 |
| Exponential | 0.9104 | 0.8433 ± 0.0301 | 0.8060 to 0.8955 | 0.8475 ± 0.0314 |
| Gamma | 0.8060 | 0.8478 ± 0.0252 | 0.8060 to 0.8955 | 0.8525 ± 0.0239 |
| Cauchy | 0.8657 | 0.8567 ± 0.0256 | 0.8209 to 0.9104 | 0.8590 ± 0.0301 |

In 100 further runs with the uniform distribution, accuracy was 0.8454 ± 0.0291
(range 0.7761 to 0.9104); none reached the 0.9254 reported in the article.

**Yeast** (297 proteins in the test set)

| Initialization | Article accuracy | Mean accuracy ± SD | Min to max | Mean F1 ± SD |
|---|---|---|---|---|
| Normal | 0.5657 | 0.5246 ± 0.0139 | 0.5084 to 0.5488 | 0.5081 ± 0.0139 |
| Uniform | 0.5253 | 0.5303 ± 0.0187 | 0.4916 to 0.5589 | 0.5124 ± 0.0196 |
| Lognormal | 0.5488 | 0.5232 ± 0.0238 | 0.4747 to 0.5556 | 0.5092 ± 0.0224 |
| Exponential | 0.5253 | 0.5222 ± 0.0173 | 0.4916 to 0.5421 | 0.5042 ± 0.0143 |
| Gamma | 0.5354 | 0.5239 ± 0.0199 | 0.4949 to 0.5556 | 0.5061 ± 0.0182 |
| Cauchy | 0.5758 | 0.4980 ± 0.0518 | 0.3771 to 0.5488 | 0.4676 ± 0.0644 |

Differences between the distributions are small compared with the variation between seeds.

## Notes on the original setup

- The original notebook read the E. coli file as if it had a header line, so the first protein was
  not used (335 of 336). `--drop-first-row` reproduces this.
- The features are standardized on all proteins before the split.
- The best distribution is selected by its F1 score on the test set.

## Data

UCI Machine Learning Repository: [E. coli](https://archive.ics.uci.edu/dataset/39/ecoli),
[Yeast](https://archive.ics.uci.edu/dataset/110/yeast).

## License

MIT License (see `LICENSE`).
