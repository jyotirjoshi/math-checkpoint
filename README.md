# Math Checkpoint

**Student performance prediction · Jyotir Joshi**

How much do the first two math grades tell us about a student's final result? This Streamlit app compares two logistic regression models on the same 395 students. One uses study and school context. The other adds grades from the first two periods.

[Read the project report](Jyotir_Joshi_Report.pdf) · [Explore the data](student-mat.csv) · [View the Python source](app.py)

## Try a prediction

Enter a sample profile and select **Compare estimates**. Each percentage estimates the chance of reaching at least 10 out of 20 in the final math grade. To see how prior grades affect the second model, change only the second grade and compare again.

| Student profile | Prediction and evaluation |
| --- | --- |
| ![Student profile form with study hours, school context and earlier grades](screenshots/overview.png) | ![Two estimated probabilities and cross-validation results](screenshots/results.png) |

## Run locally

Use Python 3.12 and Git. The app trains from the included CSV on first launch.

```bash
git clone https://github.com/jyotirjoshi/math-checkpoint.git
cd math-checkpoint
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux. Then run

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501) if the browser does not open automatically.

## Results

| Model | Accuracy | Balanced accuracy | Students below 10 correctly identified | False alerts |
| --- | ---: | ---: | ---: | ---: |
| Majority baseline | 67.1% | 50.0% | 0 of 130 | 0 |
| Context only | 72.2% | 60.2% | 33 of 130 | 13 |
| Context + grades | **89.4%** | **88.0%** | **109 of 130** | 21 |

Adding grades identified 76 more students who scored below 10, with eight additional false alerts. A false alert means the model predicted a score below 10 for someone who reached the threshold.

### How the comparison works

- **Context** includes weekly study time, previous failures, travel time, plans for higher education and extra school support.
- **Earlier grades** are the first and second period scores (`G1` and `G2`). The final grade (`G3`) defines the outcome and is excluded from the inputs.
- **Evaluation** uses five stratified folds with a fixed seed of 42. Each pipeline fits the scaler and classifier on the training folds only. Balanced accuracy averages the recall of the two classes.
- **Interactive estimates** use models refitted on all 395 records after evaluation. The app does not save form submissions.

The data covers two Portuguese schools. Results may differ elsewhere. Use this as a learning exercise and avoid using the estimates to assign grades or make decisions about student support.

## Sources and credits

- [Paulo Cortez, Student Performance (2008)](https://doi.org/10.24432/C5TG7T), UCI Machine Learning Repository. The included `student-mat.csv` is the unchanged, semicolon-delimited mathematics dataset, distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
- [Mohsin Shafait’s Student Performance Prediction](https://github.com/mohsinshafait/student-performance-prediction) inspired the project and supplied the CSV copy. Math Checkpoint uses a new implementation to compare predictions with and without earlier grades.
