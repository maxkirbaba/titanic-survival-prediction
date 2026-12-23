# Titanic survival prediction

**English** · [Русский](README.ru.md) · [Analysis notebook (Russian)](notebooks/titanic_classification.ipynb) · [PyTorch classifier](src/torch_mlp.py)

Which improved survival predictions more on this dataset, switching algorithms or designing features? With seven input fields, the neural network led at **82.87%** accuracy. Three new features brought logistic regression from 79.63% to 83.01%. Tuning regularization raised it to **83.43%** on five-fold cross-validation.

On the 179 passengers set aside for the final check, logistic regression classified **148 correctly (82.68%)**. These are local results on labeled passengers from `train.csv`.

## Experiment

Each model used the same five stratified folds on 712 passengers. The first two columns compare feature sets at fixed model settings. The last column tunes each model on its preferred feature set.

| Model | 7 original fields | 7 fields + 3 features | After tuning |
|---|---:|---:|---:|
| Logistic regression | 79.63% | **83.01%** | **83.43%** |
| Random forest | 80.62% | 81.04% | 82.30% |
| Gradient boosting | 82.58% | 82.30% | 82.59% |
| PyTorch MLP | **82.87%** | 82.44% | 82.87% |

Logistic regression and the forest used ten fields for tuning. Boosting and the neural network used seven. Logistic regression tied at `C=10` and `C=100`. The search selected the first tied value, `C=10`.

### From errors to features

The baseline used `Pclass`, `Age`, `SibSp`, `Parch`, `Fare`, `Sex` and `Embarked`. It predicted survival too often for women in third class. Combining sex and ticket class reduced errors in this group from 45 to 38. The final model made 33 errors in the same group.

| Feature | Definition |
|---|---|
| `SexPclass` | One category for each sex and ticket-class combination |
| `IsChild` | Age 12 or younger, older than 12, or unknown |
| `BigFamily` | At least five family members aboard, including the passenger |

Adding a title extracted from the passenger's name improved the baseline by 2.11 percentage points. Adding it on top of the three features above cost 0.98 points, so the final model leaves it out.

### What the neural network added

The [PyTorch classifier](src/torch_mlp.py) works with scikit-learn pipelines and grid search. A grid of 24 configurations selected the original settings of 16 hidden units, 100 epochs, `lr=0.01` and `weight_decay=0`.

In a separate experiment, 20% of each outer training fold was used to choose the epoch with the lowest validation loss. A fresh pipeline then trained on the full outer training fold for that many epochs. Mean accuracy fell from 82.87% to 82.44%.

### How to interpret the difference

The [preprocessing pipeline](src/ml_tools.py) learns imputation, scaling and categorical encoding from each training split. Feature and parameter choices reuse the same folds, so the best CV score may be optimistic. The top two models differed by only four correct out-of-fold predictions (594 vs. 590). Passengers on the same ticket could be split across folds. The holdout result was already known from an earlier project version, which limits its independence.

## Reproduce the results

1. Download the two Kaggle CSVs following the [data instructions](data/README.md).
2. Run the following commands from the repository root. The setup was tested on Linux with Python 3.13.5 and CPU PyTorch.

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
```

3. Open [the notebook](notebooks/titanic_classification.ipynb) in VS Code with the Jupyter extension. Select the `.venv` kernel, restart it and run all cells. The working directory can be the repository root or `notebooks/`.
4. Section 6.9 compares the four models. Section 7 checks the selected pipeline on the holdout. Section 8 refits it on all 891 labeled passengers and writes 418 predictions to `submission.csv` in the repository root. Repeating the run replaces that file.

The notebook includes saved tables and plots for readers who want to inspect the experiment without downloading the data.
