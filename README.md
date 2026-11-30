# Project 13: Dropout Risk Prediction (UCI dataset)

Supervised learning with **Logistic Regression** and **Random Forest**, plus a Streamlit front end
with a neo-brutalism theme.

Dataset: "Predict Students' Dropout and Academic Success", Realinho, V., Vieira Martins, M., Machado, J.,
& Baptista, L. (2021), UCI Machine Learning Repository, https://doi.org/10.24432/C5MC89 (CC BY 4.0).

## Run it
```bash
pip install -r requirements.txt
python train_model.py        # optional: the app trains automatically on first launch
streamlit run app.py
```
Keep `data.csv` in the same folder.

## What the app does
- **Predict a student:** form for marks, attendance proxy, financial aid, hostel proxy; dropout probability from both models, a risk level and the main drivers.
- **Model performance:** accuracy, precision, recall, F1, ROC-AUC, ROC curves, confusion matrices, what each risk band means, feature importance by theme.
- **Explore the data:** dropout rate by fee status, scholarship, dues, living away from home, units approved, course.
- **Score a class (CSV):** upload many students, download risk levels.

## Method
- Target: Dropout = 1, Graduate = 0. "Enrolled" rows are excluded (no final outcome yet), leaving 3,630 students (39% dropout).
- 80/20 stratified split, 5-fold CV on the training part. No class weights, so probabilities stay well calibrated.
- Risk levels: Low < 30%, Medium 30-60%, High > 60% dropout probability (average of both models).
- 19 features by theme. Marks: admission and previous grades, semester grades, units enrolled and approved.
  Attendance (proxy): evaluations taken and units with no evaluation. Financial aid: scholarship, debtor, tuition up to date.
  Hostel (proxy): displaced. Profile: age, gender, course.

## Results (726 held-out students)
Logistic Regression: accuracy 93.7%, precision 91.9%, recall 91.9%, F1 91.9%, ROC-AUC 0.975.
Random Forest: accuracy 91.3%, precision 92.0%, recall 85.2%, F1 88.5%, ROC-AUC 0.970.
Actual dropout rate by risk level on unseen students: Low 3%, Medium 30%, High 97%.

## Limitations (state these in the report)
- The dataset has no attendance % or hostel column. Attendance is proxied by evaluations taken / units with no
  evaluation, hostel by "Displaced" (lives away from home). "Displaced" has almost no influence on the models.
- The models use semester 1 and 2 results, so they are most useful after the first year, not at enrollment.
- Data comes from one Portuguese institution and may not generalise to other colleges.
