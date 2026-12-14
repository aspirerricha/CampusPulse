# Campus Pulse

**Spot struggling students early, before the results come out.**

Campus Pulse is a student academic risk prediction platform. It takes attendance, internal marks and assignment data, gives every student a risk score, and shows mentors *why* a student is flagged, so help can reach them in time.

---

## The Problem

Colleges collect attendance, internal marks and assignment data all the time, but almost nobody uses it to catch students who are slipping.

- Attendance is marked manually and usually late
- Mentors only find out about at-risk students after the results are out
- By then, it's too late to help

Early support can reduce failures and dropouts. We just need to see the signs sooner.

## Our Solution

Campus Pulse **predicts** instead of only recording.

1. An **ESP32 + RFID reader** at the classroom door records attendance in real time
2. Attendance is combined with **internal marks** and **assignment data**
3. A **Random Forest** model gives each student a **risk score**
4. A **Streamlit dashboard** shows risk levels and trends by subject, department and semester

And it doesn't just say *who* is at risk, it says *why*. For example: "attendance dropped 20% in the last 3 weeks."

## What the Dashboard Does

| Feature | What you get |
|---|---|
| **Overview** | Total students, high and medium risk counts, average attendance |
| **Risk charts** | Risk distribution and average risk by department |
| **Ranked table** | Every student sorted by risk score |
| **Student detail** | Risk score, level, and the reasons behind the flag |
| **Student vs group** | Compare one student against the group average |
| **Filters** | Filter by department and semester |
| **CSV upload** | Use your own data instead of the sample data |

Risk levels: Low (below 0.4), Medium (0.4 to 0.7), High (0.7 and above)

## Tech Stack

| Layer | Technology |
|---|---|
| Hardware | ESP32, RC522 RFID reader, RFID cards/tags |
| Communication | Wi-Fi + HTTP REST API |
| Backend / API | FastAPI (Python) |
| Database | Supabase (PostgreSQL) |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn (Random Forest; Logistic Regression as baseline) |
| Explainable AI | Feature importance / SHAP |
| Dashboard | Streamlit |
| Visualization | Plotly |
| Development | Python, Jupyter / Google Colab, VS Code, GitHub |
| Deployment | Streamlit Community Cloud |

## Run It

```bash
# 1. Install the libraries
pip install -r requirements.txt

# 2. Start the dashboard
streamlit run app.py
```

That's it. The app creates its own sample data, so you **don't need any CSV file** to get started.


## Project Screenshots
<img width="938" height="442" alt="image" src="https://github.com/user-attachments/assets/ea5e762d-5803-49f5-9e07-0e4e9e2e6d5d" />



## Using Your Own Data

Upload a CSV from the sidebar with these columns(Coming soon):

```
student_id, name, department, semester,
attendance_pct, attendance_change_3wk, internal_marks, assignment_pct
```

- Add an `at_risk` column (0 or 1) and the model trains on your data
- Leave it out and your students are scored by the model trained on the sample data

## Project Structure

```
campus_pulse/
├── app.py             # Streamlit dashboard + ML model
├── requirements.txt   # Python libraries
└── README.md
```

## Good to Know

- **This is decision support.** A risk score is a warning sign, not a guaranteed outcome. Mentors should always use their own judgment.
- **The sample data is synthetic.** The model in this prototype is trained on made-up students. With real pass/fail history, it would learn from actual results.
- **Student data is sensitive.** For public demos, use synthetic data only. For real use, we plan authentication, role-based access and row-level security.

## Team

Built for a hackathon by **RoseCookies**.

---

