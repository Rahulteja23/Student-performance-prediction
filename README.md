# Student performance prediction

A small linear regression exercise using study hours and attendance to estimate exam marks. The [CSV](dataset/student_data.csv) contains just nine rows, with both inputs increasing together. This is a worked example of model evaluation.

## Run

Use a Python environment with the packages in [requirements.txt](requirements.txt). From the repository root, run

```bash
python -m pip install -r requirements.txt
python src/model.py
```

The script resolves the CSV relative to its own location. It prints the mean absolute error (MAE) in marks and displays two scatter plots.

## Result and limitation

With seed 42, seven examples train the model and two are held out. The training-median baseline has an MAE of 20.00 marks and the fitted model has an MAE of 0.86 marks. With only two test observations and strongly correlated features, these numbers give very little evidence for use with other students. A useful next test would hold out an entire class from a larger, appropriately anonymized dataset.
