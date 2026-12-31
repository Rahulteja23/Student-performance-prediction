# Student performance prediction

A small linear regression exercise using study hours and attendance to estimate exam marks. The [CSV](dataset/student_data.csv) contains just nine rows, with both inputs increasing together. This is a worked example of model evaluation.

## Run

Use a fresh Python 3.12 environment with the packages in [requirements.txt](requirements.txt). From the repository root, run

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python src/model.py
```

The script resolves the CSV relative to its own location. It prints the mean absolute error (MAE) in marks and displays two scatter plots.

## Result and limitation

With seed 42, seven examples train the model and two are held out. The training-median baseline has an MAE of 20.00 marks and the fitted model has an MAE of 0.86 marks. With only two test observations and strongly correlated features, these numbers give very little evidence for use with other students. A useful next test would hold out an entire class from a larger, appropriately anonymized dataset.

## Automated check

[The regression test](test_example.py) starts the script from another directory with a headless plotting backend. It checks that the holdout is disjoint from training, the baseline uses the training median, and the fitted model reproduces the reported error. [GitHub Actions](.github/workflows/verify.yml) runs it on pushes to main and on pull requests.
