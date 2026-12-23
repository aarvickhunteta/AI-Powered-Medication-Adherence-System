AI-Powered Medication Adherence System
A Design Thinking with AI (DTAI) mini project at JK Lakshmipat University, 2026-27, Semester 1.

Supervisor: Dr. Devisha Arunadevi Tiwari

What this project does
Many patients with long-term illnesses miss doses or stop their medicine early. The WHO reports that only about half of patients with chronic illnesses take their medication as prescribed. Doctors and nurses cannot track every patient, so non-adherence is often noticed too late.

This project is a small, low-cost, open-source prototype that:

looks at a patient's past 30 days and predicts whether they are likely to be non-adherent in the next 30 days
labels each patient Low, Medium or High risk
shows a reminder message matched to that risk level
gives providers a dashboard that lists high-risk patients first
Features
Part	What it does
Patient view	Enter six details and get a risk level, a percentage chance and a reminder message. A button lets the patient confirm a dose.
Common questions	A fixed FAQ on missed doses, side effects and stopping early.
Provider dashboard	Counts of Low, Medium and High risk patients, a bar chart, and a table of high-risk patients (40 simulated patients).
How it works
The patient's details are turned into the same columns the model was trained on.
The saved Logistic Regression model gives a probability of non-adherence.
The probability is converted to a level: Low below 0.33, Medium from 0.33 to 0.66, High at 0.66 and above. These cut-offs are our own choice.
The app shows a message based on the level.
Model results
Data: 3,000 simulated patients. Test set: 600 unseen patients (80/20 split). A majority-class baseline is included for comparison, and 5-fold cross-validation is in the notebook.

Model	Accuracy	Precision	Recall	F1-score	ROC-AUC
Majority-class baseline	0.633	0.000	0.000	0.000	0.500
Logistic Regression	0.747	0.705	0.532	0.606	0.816
Random Forest	0.708	0.620	0.527	0.570	0.763
XGBoost	0.727	0.656	0.536	0.590	0.787
Logistic Regression had the best F1-score, so it is the model used in the app.

Repository contents
File	Purpose
app.py	The Streamlit web app
medication_model.joblib	The saved model and the list of features it expects
medication_adherence_model_v2.ipynb	Notebook that creates the data, trains and compares the models, and saves the model
requirements.txt	Python packages for the app
Run it on your computer
Download or clone this repository so that app.py and medication_model.joblib are in the same folder.
Open a terminal in that folder and install the packages:
pip3 install -r requirements.txt
Start the app:
python3 -m streamlit run app.py
On Windows, use python instead of python3 if that fails.
Open the link shown in the terminal, usually http://localhost:8501.
To retrain the model, run the notebook from top to bottom. It also needs xgboost and matplotlib. It creates a new medication_model.joblib. If the app cannot load the model, retrain it with your own scikit-learn version and replace the file.

Tools used
Python, Pandas, NumPy, Scikit-learn, XGBoost, Matplotlib, Streamlit, Jupyter/Colab, VS Code.

Limitations
The data is simulated, so the scores show that the method works, not how accurate it would be on real patients.
Recall is about 0.53, so at the default cut-off about half of at-risk patients are missed. A lower cut-off would catch more.
Reminders appear on screen only. SMS and app notifications are not sent.
The chatbot is a fixed FAQ, not an AI chatbot.
Nothing is saved between sessions.
Privacy and ethics
Only simulated data is used. Do not add real patient data to this repository.
Real use would need patient consent and proper data protection.
The app gives general guidance only and is not medical advice. Final decisions stay with doctors.
Future work
Connect to real clinic records
Send reminders by SMS or app notification
Build a mobile app
Test on real data with consent
Team
S.No.	Name
1	Himanshu Upadhyay
2	Varun Soni
3	Aarvick Khunteta
4	Shubham Gupta
References
World Health Organization (2003). Adherence to Long-Term Therapies: Evidence for Action. Geneva: WHO.
Osterberg, L., & Blaschke, T. (2005). Adherence to Medication. New England Journal of Medicine, 353(5), 487-497.
Brown, M. T., & Bussell, J. K. (2011). Medication Adherence: WHO Cares? Mayo Clinic Proceedings, 86(4), 304-314.
