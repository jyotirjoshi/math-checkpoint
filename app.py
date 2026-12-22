"""Math Checkpoint | Jyotir Joshi
Project inspiration: https://github.com/mohsinshafait/student-performance-prediction
Data: P. Cortez (2008), UCI Student Performance, doi:10.24432/C5TG7T (CC BY 4.0).
"""
from pathlib import Path

import pandas as pd
import streamlit as st
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CONTEXT = ["studytime", "failures", "traveltime", "higher", "schoolsup"]
WITH_GRADES = CONTEXT + ["G1", "G2"]


def load_data():
    frame = pd.read_csv(Path(__file__).with_name("student-mat.csv"), sep=None, engine="python")
    for key in ["higher", "schoolsup"]:
        frame[key] = frame[key].map({"yes": 1, "no": 0})
    if frame[WITH_GRADES + ["G3"]].isna().any().any():
        raise ValueError("Missing or invalid data in the selected columns.")
    return frame[WITH_GRADES], (frame.G3 >= 10).astype(int)


def classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))


def evaluate(x, y):
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = []
    for label, cols, model in [
        ("Majority vote", CONTEXT, DummyClassifier(strategy="most_frequent")),
        ("Context only", CONTEXT, classifier()),
        ("Context + grades", WITH_GRADES, classifier()),
    ]:
        pred = cross_val_predict(model, x[cols], y, cv=folds)
        tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
        scores.append({"Model": label, "Accuracy": f"{accuracy_score(y, pred):.1%}",
                       "Balanced accuracy": f"{balanced_accuracy_score(y, pred):.1%}",
                       "Below 10 detected": f"{tn} of {tn+fp}",
                       "False alerts": int(fn)})
    return pd.DataFrame(scores).set_index("Model")


@st.cache_resource
def train():
    x, y = load_data()
    return evaluate(x, y), [classifier().fit(x[c], y) for c in (CONTEXT, WITH_GRADES)]


def main():
    st.set_page_config(page_title="Math Checkpoint | Jyotir Joshi", page_icon="📐")
    st.caption("JYOTIR JOSHI   /   STUDENT PERFORMANCE PREDICTION")
    st.title("Math Checkpoint")
    st.write("How does the estimated chance of scoring at least 10/20 change once grades are available?")
    scores, models = train()
    with st.form("profile"):
        left, right = st.columns(2)
        study = left.selectbox("Weekly study hours", [1, 2, 3, 4], index=1,
                               format_func=lambda i: ["Under 2", "2–5", "5–10", "Over 10"][i-1])
        travel = right.selectbox("Travel to school", [1, 2, 3, 4],
                                 format_func=lambda i: ["Under 15 min", "15–30 min", "30–60 min", "Over 60 min"][i-1])
        failures = left.selectbox("Previous class failures", [0, 1, 2, 3])
        higher = right.checkbox("Plans to pursue higher education", value=True)
        support = right.checkbox("Receives extra school support")
        g1 = left.slider("First grade / 20", 0, 20, 11)
        g2 = right.slider("Second grade / 20", 0, 20, 12)
        submit = st.form_submit_button("Compare estimates", type="primary")
    if submit:
        row = pd.DataFrame([[study, failures, travel, int(higher), int(support), g1, g2]],
                           columns=WITH_GRADES)
        for panel, model, fields, label in zip(st.columns(2), models, [CONTEXT, WITH_GRADES],
                                               ["Context only", "Context + grades"]):
            p = model.predict_proba(row[fields])[0, 1]
            panel.metric(label, f"{p:.1%}")
            panel.progress(float(p))
            panel.write("Likely to reach 10" if p >= .5 else "Likely below 10")
    st.subheader("How the models performed")
    st.dataframe(scores)
    st.caption("Five-fold cross-validation on 395 records. Balanced accuracy gives equal weight to both outcomes. A false alert flags a student who actually scored at least 10.")
    st.info("For classroom exploration only. These estimates come from two Portuguese schools and should never determine grades or access to support.")
    st.markdown("[UCI data · P. Cortez](https://doi.org/10.24432/C5TG7T) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) · [Project inspiration · Mohsin Shafait](https://github.com/mohsinshafait/student-performance-prediction)")


if __name__ == "__main__":
    main()
