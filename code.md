# Code and statement

## How to run

From the repository folder, with Python 3.12 or newer:

```
pip install -r requirements.txt
python code/numerical.py
python code/model.py
```

| Script | What it prints | Output file | Figures |
|---|---|---|---|
| `code/numerical.py` | Finite-difference check, Newton iteration table, result, bisection check | `code/numerical_output.txt` | `figures/newton_convergence.png` |
| `code/model.py` | Data checks, split, results table, learning curve, residuals, permutation importance | `code/model_output.txt` | `figures/model_comparison.png`, `figures/model_learning_curve.png`, `figures/model_residuals.png`, `figures/model_importance.png` |

`code/model.py` takes about 30 s. Random seed: 42, set as `SEED = 42` at the top of `code/model.py`; `code/numerical.py` uses no random numbers.

The Week 9 and Week 10 lab scripts are kept in `lab/` (`lab/w09.py`, `lab/w10_poly.py`, `lab/w10_figures.py`); they use the Week 9 power-plant data in `data/ccpp.csv` and are not part of the project results.

## References

[1] A. Tanwar, "Global Data on Sustainable Energy (2000–2020)," Kaggle, 2023. [Online]. Available: https://www.kaggle.com/datasets/anshtanwar/global-data-on-sustainable-energy (licence CC BY 4.0).

[2] P. Tüfekci and H. Kaya, "Combined Cycle Power Plant," UCI Machine Learning Repository, 2014, doi: 10.24432/C5002N.

[3] A. S. Sedra and K. C. Smith, <cite>Microelectronic Circuits</cite>, 7th ed. New York, NY, USA: Oxford University Press, 2015.

[4] T. Hastie, R. Tibshirani, and J. Friedman, <cite>The Elements of Statistical Learning</cite>, 2nd ed. New York, NY, USA: Springer, 2009.

[5] L. Breiman, "Random forests," <cite>Machine Learning</cite>, vol. 45, no. 1, pp. 5–32, 2001.

[6] F. Pedregosa *et al.*, "Scikit-learn: Machine learning in Python," *Journal of Machine Learning Research*, vol. 12, pp. 2825–2830, 2011.

[7] C. R. Harris *et al.*, "Array programming with NumPy," *Nature*, vol. 585, pp. 357–362, 2020.

## AI-use statement

- **Tool and date:** Claude (Anthropic), chat assistant, 25 November – 23 December 2026.
- **Purpose:** explaining the assignments and concepts, writing the scripts, drafting the site pages, the site design, the form answers and the video script.
- **What was used:** the scripts `lab/w09.py`, `lab/w10_poly.py`, `lab/w10_figures.py`, `code/numerical.py` and `code/model.py`; the first drafts of every page of this site; the site design; the Week 10 slides; the video script. The choice of method #2 and of the dataset, which I downloaded from Kaggle, are mine.
- **How it was checked:** I ran every script on my own computer and compared the printed numbers with the site; the numerical result was confirmed by a finite-difference check of the Jacobian and by bisection, a different method; the model results were checked with a fresh clone of the repository.
