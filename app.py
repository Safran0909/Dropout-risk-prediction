"""
Project 13: Dropout Risk Prediction - Streamlit front end (neo-brutalism theme)
Run:  streamlit run app.py
"""
import json
import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

import style as ui
import train_model as tm

st.set_page_config(page_title="Dropout Risk Predictor", page_icon="🎓", layout="wide")
st.markdown(ui.CSS, unsafe_allow_html=True)

LOW, HIGH = tm.MEDIUM_CUTOFF, tm.HIGH_CUTOFF   # Low < 30%, Medium 30-60%, High > 60%


# ---------------------------------------------------------------- loading
@st.cache_resource(show_spinner="Training models on first run...")
def load_models():
    if not os.path.exists("models/results.json"):
        tm.main()
    models = {
        "Logistic Regression": joblib.load("models/logistic_regression.joblib"),
        "Random Forest": joblib.load("models/random_forest.joblib"),
    }
    with open("models/results.json") as f:
        results = json.load(f)
    return models, results


@st.cache_data
def load_dataset():
    return tm.to_binary(tm.load_data()) if os.path.exists(tm.DATA_PATH) else None


def risk_level(p):
    return "Low" if p < LOW else "Medium" if p < HIGH else "High"


def html(s):
    st.markdown(s, unsafe_allow_html=True)


def lr_contributions(pipe, row):
    """Per-feature push towards dropout (+) or staying (-) from the logistic model."""
    x = pipe.named_steps["prep"].transform(row)
    x = x.toarray() if hasattr(x, "toarray") else np.asarray(x)
    contrib = x[0] * pipe.named_steps["clf"].coef_[0]
    grouped = {}
    for n, c in zip(tm.feature_names(pipe), contrib):
        g = tm.group_name(n)
        grouped[g] = grouped.get(g, 0) + float(c)
    return pd.Series(grouped).sort_values()


models, results = load_models()
data = load_dataset()
best = max(results["models"], key=lambda k: results["models"][k]["roc_auc"])

# ---------------------------------------------------------------- header
legend = (ui.badge("Low risk: under 30%", ui.GREEN) + ui.badge("Medium risk: 30-60%", ui.WARN) +
          ui.badge("High risk: over 60%", ui.RED))
html(f'<div class="nb-title"><h1>Student Dropout Risk Predictor</h1>'
     f'<p>Logistic Regression and Random Forest trained on {results["n_students"]:,} students '
     f'({results["dropout_rate"]:.0%} dropped out). Data: UCI Predict Students\' Dropout and Academic Success.</p>{legend}</div>')

tab_predict, tab_perf, tab_explore, tab_batch = st.tabs(
    ["Predict a student", "Model performance", "Explore the data", "Score a class (CSV)"])

# ================================================================ PREDICT
with tab_predict:
    st.subheader("Enter student details")
    with st.form("student"):
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("##### Student profile")
            course = st.selectbox("Course", list(tm.COURSES), index=list(tm.COURSES).index(9500),
                                  format_func=lambda k: tm.COURSES[k])
            age = st.number_input("Age at enrollment", 16, 70, 19)
            gender = st.radio("Gender", ["Female", "Male"], horizontal=True)
            st.markdown("##### Financial aid")
            scholarship = st.toggle("Scholarship holder", False)
            debtor = st.toggle("Has unpaid dues (debtor)", False)
            fees_ok = st.toggle("Tuition fees up to date", True)
            st.markdown("##### Hostel")
            displaced = st.toggle("Lives away from home (hostel / displaced)", False)
        with c2:
            st.markdown("##### Marks")
            admission = st.slider("Admission grade", 90.0, 200.0, 125.0, 0.5)
            prev_grade = st.slider("Previous qualification grade", 90.0, 200.0, 130.0, 0.5)
            st.markdown("##### Semester 1")
            s1_enr = st.number_input("Units enrolled", 0, 30, 6, key="s1e")
            s1_app = st.number_input("Units approved", 0, 30, 5, key="s1a")
            s1_grade = st.slider("Average grade (0-20)", 0.0, 20.0, 12.0, 0.1, key="s1g")
        with c3:
            st.markdown("##### Attendance")
            st.caption("The dataset tracks exams sat, not class attendance %. "
                       "Units with no evaluation are the closest signal.")
            s1_eval = st.number_input("S1 evaluations taken", 0, 50, 7, key="s1v")
            s1_noeval = st.number_input("S1 units with no evaluation", 0, 15, 0, key="s1n")
            st.markdown("##### Semester 2")
            s2_enr = st.number_input("Units enrolled", 0, 30, 6, key="s2e")
            s2_app = st.number_input("Units approved", 0, 30, 5, key="s2a")
            s2_grade = st.slider("Average grade (0-20)", 0.0, 20.0, 12.0, 0.1, key="s2g")
            s2_eval = st.number_input("S2 evaluations taken", 0, 50, 7, key="s2v")
            s2_noeval = st.number_input("S2 units with no evaluation", 0, 15, 0, key="s2n")
        submitted = st.form_submit_button("Predict dropout risk", type="primary")

    if submitted:
        row = pd.DataFrame([{
            "Admission grade": admission,
            "Previous qualification (grade)": prev_grade,
            "Curricular units 1st sem (grade)": s1_grade,
            "Curricular units 2nd sem (grade)": s2_grade,
            "Curricular units 1st sem (enrolled)": s1_enr,
            "Curricular units 1st sem (approved)": s1_app,
            "Curricular units 2nd sem (enrolled)": s2_enr,
            "Curricular units 2nd sem (approved)": s2_app,
            "Curricular units 1st sem (evaluations)": s1_eval,
            "Curricular units 1st sem (without evaluations)": s1_noeval,
            "Curricular units 2nd sem (evaluations)": s2_eval,
            "Curricular units 2nd sem (without evaluations)": s2_noeval,
            "Age at enrollment": age,
            "Scholarship holder": int(scholarship),
            "Debtor": int(debtor),
            "Tuition fees up to date": int(fees_ok),
            "Displaced": int(displaced),
            "Gender": 1 if gender == "Male" else 0,
            "Course": course,
        }])[tm.FEATURES]

        p_lr = models["Logistic Regression"].predict_proba(row)[0, 1]
        p_rf = models["Random Forest"].predict_proba(row)[0, 1]
        p_avg = (p_lr + p_rf) / 2

        st.write("")
        a, b, c = st.columns(3)
        a.markdown(ui.risk_card("Overall (average of both models)", p_avg, risk_level(p_avg)), unsafe_allow_html=True)
        b.markdown(ui.risk_card("Logistic Regression", p_lr, risk_level(p_lr)), unsafe_allow_html=True)
        c.markdown(ui.risk_card("Random Forest", p_rf, risk_level(p_rf)), unsafe_allow_html=True)

        band = results["bands"][risk_level(p_avg)]
        st.caption(f"On held-out students, {band['actual_dropout_rate']:.0%} of those scored "
                   f"{risk_level(p_avg)} risk actually dropped out.")

        st.markdown("#### What is driving this score")
        contrib = lr_contributions(models["Logistic Regression"], row)
        up = contrib[contrib > 0.1].sort_values(ascending=False).head(5)
        down = contrib[contrib < -0.1].head(5)
        d1, d2 = st.columns(2)
        with d1:
            st.markdown("**Pushing risk up**")
            html("".join(ui.badge(tm.LABELS.get(k, k), ui.RED) for k in up.index) or "Nothing notable.")
        with d2:
            st.markdown("**Keeping risk down**")
            html("".join(ui.badge(tm.LABELS.get(k, k), ui.GREEN) for k in down.index) or "Nothing notable.")
        st.caption("Drivers come from the Logistic Regression coefficients.")

# ================================================================ PERFORMANCE
with tab_perf:
    m = results["models"][best]
    st.subheader(f"Best model: {best}")
    st.caption(f"Scored on {results['n_test']:,} held-out students the models never saw during training, "
               "using the standard 50% cut-off.")
    cols = st.columns(5)
    for col, (label, key, color) in zip(cols, [
            ("Accuracy", "accuracy", ui.YELLOW), ("Precision", "precision", ui.GREEN),
            ("Recall", "recall", ui.RED), ("F1 score", "f1", ui.WARN), ("ROC-AUC", "roc_auc", ui.CYAN)]):
        val = f"{m[key]:.4f}" if key == "roc_auc" else f"{m[key]:.2%}"
        col.markdown(ui.card(label, val, color), unsafe_allow_html=True)

    st.markdown("#### Both models side by side")
    rows = [{"Model": n, "Accuracy": v["accuracy"], "Precision": v["precision"], "Recall": v["recall"],
             "F1": v["f1"], "ROC-AUC": v["roc_auc"], "CV ROC-AUC": v["cv_roc_auc"]}
            for n, v in results["models"].items()]
    st.dataframe(pd.DataFrame(rows).set_index("Model").style.format("{:.3f}"), width="stretch")

    st.markdown("#### Catching more dropouts: flag Medium risk and above")
    lr_f = results["models"]["Logistic Regression"]["flag_medium_plus"]
    lr_m = results["models"]["Logistic Regression"]
    st.write(f"At the 50% cut-off, Logistic Regression catches {lr_m['recall']:.0%} of real dropouts (recall), "
             f"and {lr_m['precision']:.0%} of the students it flags do drop out (precision). "
             f"If the college instead flags everyone at **Medium risk or above (30%+)**, it catches "
             f"{lr_f['recall']:.0%} of dropouts, but flags {lr_f['flagged_share']:.0%} of all students "
             f"and precision falls to {lr_f['precision']:.0%}. A lower cut-off trades more false alarms for fewer missed dropouts.")
    rows = [{"Model": n, "Precision": v["flag_medium_plus"]["precision"], "Recall": v["flag_medium_plus"]["recall"],
             "F1": v["flag_medium_plus"]["f1"], "Share of students flagged": v["flag_medium_plus"]["flagged_share"]}
            for n, v in results["models"].items()]
    st.dataframe(pd.DataFrame(rows).set_index("Model").style.format("{:.3f}"), width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        fig, ax = ui.nb_fig()
        for (name, v), col in zip(results["models"].items(), [ui.CYAN, ui.RED]):
            ax.plot(v["roc"]["fpr"], v["roc"]["tpr"], label=f"{name} (AUC {v['roc_auc']:.3f})", color=col, lw=3.5)
        ax.plot([0, 1], [0, 1], "--", color="#000", lw=2)
        ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
        ax.set_title("ROC curves", fontweight="bold", loc="left")
        ax.legend(loc="lower right", fontsize=8, edgecolor="#000", fancybox=False)
        plt.tight_layout()
        st.pyplot(fig)
    with c2:
        fig, axes = plt.subplots(1, 2, figsize=(6.2, 3.6))
        fig.patch.set_facecolor("#fff")
        for ax, (name, v) in zip(axes, results["models"].items()):
            cm = np.array(v["confusion_matrix"])
            ax.imshow(cm, cmap=ui.CONFUSION_CMAP)
            for (i, j), val in np.ndenumerate(cm):
                ax.text(j, i, val, ha="center", va="center", fontweight="bold")
            ax.set_xticks([0, 1], ["Stayed", "Dropout"], fontsize=8)
            ax.set_yticks([0, 1], ["Stayed", "Dropout"], fontsize=8)
            ax.set_title(name, fontsize=9, fontweight="bold"); ax.set_xlabel("Predicted", fontsize=8)
            for s in ax.spines.values():
                s.set_linewidth(2.5)
        axes[0].set_ylabel("Actual", fontsize=8)
        fig.suptitle("Confusion matrices", fontsize=11, fontweight="bold", x=0.02, ha="left")
        plt.tight_layout()
        st.pyplot(fig)

    st.markdown("#### What the risk levels mean")
    band_df = pd.DataFrame(results["bands"]).T
    band_df.columns = ["Students scored", "Actually dropped out"]
    band_df["Actually dropped out"] = band_df["Actually dropped out"].map("{:.0%}".format)
    st.dataframe(band_df, width="stretch")

    st.markdown("#### Which factors matter most")
    imp = results["models"]["Random Forest"]["importance"]
    imp_df = pd.DataFrame({"Feature": list(imp), "Importance": list(imp.values())})
    imp_df["Theme"] = imp_df["Feature"].map(tm.THEME_OF)
    top = imp_df.iloc[::-1]
    fig, ax = ui.nb_fig(8, 5)
    ax.barh(top["Feature"].map(tm.LABELS), top["Importance"], color=top["Theme"].map(ui.THEME_COLORS),
            edgecolor="#000", linewidth=2.5)
    ax.set_title("Random Forest feature importance", fontweight="bold", loc="left")
    present = {k: c for k, c in ui.THEME_COLORS.items() if k in set(imp_df["Theme"])}
    handles = [plt.Rectangle((0, 0), 1, 1, facecolor=c, edgecolor="#000", linewidth=2) for c in present.values()]
    ax.legend(handles, present.keys(), fontsize=8, loc="lower right", edgecolor="#000", fancybox=False)
    plt.tight_layout()
    st.pyplot(fig)
    by_theme = imp_df.groupby("Theme")["Importance"].sum().sort_values(ascending=False)
    st.write("**Importance by project theme:** " + ", ".join(f"{k} {v:.0%}" for k, v in by_theme.items()))

# ================================================================ EXPLORE
with tab_explore:
    if data is None:
        st.info(f"Place {tm.DATA_PATH} next to app.py to see charts of the dataset.")
    else:
        st.subheader("Dropout rate across the dataset")
        st.caption(f"{len(data):,} students who either graduated or dropped out "
                   f"(overall dropout rate {data['dropout'].mean():.0%}).")
        g = lambda col, names: data.groupby(col)["dropout"].mean().rename(names)
        charts = [
            (g("Tuition fees up to date", {0: "Fees overdue", 1: "Fees paid"}), ui.RED, "By tuition fee status", False),
            (g("Scholarship holder", {0: "No scholarship", 1: "Scholarship"}), ui.WARN, "By scholarship", False),
            (g("Debtor", {0: "No dues", 1: "Has dues"}), ui.YELLOW, "By unpaid dues", False),
            (g("Displaced", {0: "Lives at home", 1: "Away from home"}), ui.LAVENDER, "By living away from home", False),
            (g("Curricular units 2nd sem (approved)", {}), ui.CYAN, "By semester 2 units approved", False),
            (g("Curricular units 1st sem (approved)", {}), ui.GREEN, "By semester 1 units approved", False),
        ]
        for i in range(0, len(charts), 2):
            cols = st.columns(2)
            for col, (s, color, title, horiz) in zip(cols, charts[i:i + 2]):
                with col:
                    st.pyplot(ui.nb_bar(s, color, title, horizontal=horiz))
        st.pyplot(ui.nb_bar(g("Course", tm.COURSES).sort_values(), ui.GREEN, "By course", horizontal=True, h=5.2))
        st.markdown("#### Preview of the data")
        st.dataframe(data.drop(columns=["dropout"]).head(50), width="stretch")

# ================================================================ BATCH
with tab_batch:
    st.subheader("Score many students at once")
    st.write("Upload a CSV with the same columns as the dataset (the original `data.csv` format works, "
             "semicolon or comma separated). Each student gets a dropout probability and a risk level.")
    if data is not None:
        st.download_button("Download a sample template",
                           data[tm.FEATURES].head(5).to_csv(index=False).encode(),
                           "template.csv", "text/csv")
    up = st.file_uploader("Student CSV", type="csv")
    if up is not None:
        raw = pd.read_csv(up, sep=None, engine="python", encoding="utf-8-sig")
        raw = tm.clean(raw)
        missing = [c for c in tm.FEATURES if c not in raw.columns]
        if missing:
            st.error("These columns are missing from your file: " + ", ".join(missing))
        else:
            p = (models["Logistic Regression"].predict_proba(raw[tm.FEATURES])[:, 1] +
                 models["Random Forest"].predict_proba(raw[tm.FEATURES])[:, 1]) / 2
            out = raw.copy()
            out["dropout_probability"] = p.round(3)
            out["risk_level"] = [risk_level(v) for v in p]
            out = out.sort_values("dropout_probability", ascending=False)
            counts = out["risk_level"].value_counts()
            m1, m2, m3 = st.columns(3)
            m1.markdown(ui.card("High risk", int(counts.get("High", 0)), ui.RED), unsafe_allow_html=True)
            m2.markdown(ui.card("Medium risk", int(counts.get("Medium", 0)), ui.WARN), unsafe_allow_html=True)
            m3.markdown(ui.card("Low risk", int(counts.get("Low", 0)), ui.GREEN), unsafe_allow_html=True)
            st.write("")
            st.dataframe(out, width="stretch")
            st.download_button("Download scored students", out.to_csv(index=False).encode(),
                               "scored_students.csv", "text/csv", type="primary")
