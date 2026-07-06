# 🎓 Campus Companion AI
## 🚀 Live Demo

https://campus-companion-ai-z5xuwey4dappdbv7bzmywvk.streamlit.app/

**AI-powered Smart Campus Prediction System**

Campus Companion AI is an intelligent machine learning application that helps students and faculty make data-driven decisions about campus life. It provides real-time predictions for canteen crowd levels, library seat availability, and student attendance risk — all through an interactive Streamlit dashboard.

---

## ✨ Features

### 🍽️ Canteen Crowd Predictor
Predict how crowded the campus canteen will be at different times of the day. Plan your meals to avoid long queues and find the best time to grab a bite.

- **Inputs:** Day of week, time, weather, exam week, lunch break, student count, attendance data
- **Output:** Low / Medium / High crowd level with recommendations

### 📚 Library Seat Availability
Check how many seats are likely to be available in the library before you walk over. Find the perfect study spot without the guesswork.

- **Inputs:** Day of week, time, weather, exam week, current seats, student count
- **Output:** Available / Limited / Full with recommendations

### 📊 Attendance Risk Predictor
Identify students who may be at risk of low attendance and take proactive measures to support their academic success.

- **Inputs:** Current attendance %, classes missed, planned leave, exam week, campus context
- **Output:** Safe / Warning / Critical with intervention recommendations

---

## 🧠 Machine Learning Models

| Model | Algorithm | Target | Classes |
|-------|-----------|--------|---------|
| Canteen Crowd | Random Forest Classifier | Crowd level | Low, Medium, High |
| Library Status | Random Forest Classifier | Seat availability | Available, Limited, Full |
| Attendance Risk | Random Forest Classifier | Risk level | Safe, Warning, Critical |

All models are trained on a synthetic campus activity dataset with **5,000 samples** and **12 features**, achieving high accuracy through automated model selection (Random Forest, Decision Tree, Logistic Regression comparison).

---

## 🛠️ Technologies Used

| Technology | Purpose |
|------------|---------|
| **Python 3.10+** | Core programming language |
| **Streamlit** | Web application framework & UI |
| **scikit-learn** | Machine learning algorithms |
| **Pandas** | Data manipulation & analysis |
| **NumPy** | Numerical computing |
| **Plotly** | Interactive visualizations |
| **Matplotlib / Seaborn** | Static visualizations & reports |
| **Joblib** | Model serialization & persistence |

---

## 📁 Project Structure

```
CampusCompanionAI/
│
├── app.py                          # Main application entry point
├── requirements.txt                # Project dependencies
├── README.md                       # Project documentation
├── .gitignore                      # Git ignore rules
│
├── data/
│   ├── raw/                        # Raw campus activity dataset
│   └── processed/                  # Encoded dataset for training
│
├── training/
│   ├── generate_dataset.py         # Synthetic dataset generator
│   ├── preprocessing.py            # Data preprocessing pipeline
│   ├── train_canteen_model.py      # Canteen model training
│   ├── train_library_model.py      # Library model training
│   └── train_attendance_model.py   # Attendance model training
│
├── pages/
│   ├── dashboard.py                # Main dashboard with overview
│   ├── canteen.py                  # Canteen prediction page
│   ├── library.py                  # Library prediction page
│   └── attendance.py               # Attendance risk page
│
├── utils/
│   ├── preprocessing.py            # Data preprocessing utilities
│   ├── recommendation.py           # Recommendation engine
│   └── helpers.py                  # General helper functions
│
├── assets/
│   ├── logo.png                    # Application logo
│   └── styles.css                  # Custom CSS styling
│
├── saved_models/
│   ├── canteen_model.pkl           # Trained canteen model
│   ├── library_model.pkl           # Trained library model
│   ├── attendance_model.pkl        # Trained attendance model
│   └── encoders/                   # Label encoders (9 files)
│
└── reports/                        # Model evaluation reports
    ├── canteen_classification_report.txt
    ├── canteen_confusion_matrix.png
    ├── canteen_feature_importance.png
    ├── library_classification_report.txt
    ├── library_confusion_matrix.png
    ├── library_feature_importance.png
    ├── attendance_classification_report.txt
    ├── attendance_confusion_matrix.png
    └── attendance_feature_importance.png
```

---

## 🚀 Installation

### Prerequisites
- Python 3.10 or higher
- pip package manager

### Setup

1. **Clone the repository**
   ```bash
   git clone https://github.com/your-username/CampusCompanionAI.git
   cd CampusCompanionAI
   ```

2. **Create a virtual environment (recommended)**
   ```bash
   python -m venv venv
   
   # On Windows:
   venv\Scripts\activate
   
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

---

## 🏃 Running the Application

```bash
streamlit run app.py
```

Then open your browser at **http://localhost:8501**.

The dashboard provides an overview of all three prediction modules. Use the sidebar to navigate between pages.

---

## 🧪 Training Models

Each model can be trained independently. The training pipeline includes data loading, feature preparation, model comparison (Random Forest, Decision Tree, Logistic Regression), and automatic best-model selection.

```bash
# Step 1: Generate the dataset (if not already present)
python training/generate_dataset.py

# Step 2: Preprocess the data
python utils/preprocessing.py

# Step 3: Train individual models
python training/train_canteen_model.py
python training/train_library_model.py
python training/train_attendance_model.py
```

Training outputs:
- Saved model (`.pkl`) in `saved_models/`
- Classification report (`.txt`) in `reports/`
- Confusion matrix (`.png`) in `reports/`
- Feature importance plot (`.png`) in `reports/`

---

## 📊 Screenshots

> *Screenshots will be added here.*

| Dashboard | Canteen Prediction | Library Prediction | Attendance Risk |
|-----------|-------------------|-------------------|-----------------|
| Overview with metrics and info cards | Crowd level gauge with recommendations | Seat availability gauge | Risk assessment with interventions |

---

## 🔮 Future Improvements

- [ ] **Real-time data integration** — Connect to live campus sensors and APIs
- [ ] **User authentication** — Student and admin login with personalized dashboards
- [ ] **Historical analytics** — Track prediction trends over days, weeks, and months
- [ ] **Multi-campus support** — Deploy across multiple campus locations
- [ ] **Mobile app** — Native mobile application using the ML API
- [ ] **Deep learning models** — Experiment with neural networks for improved accuracy
- [ ] **Email/SMS alerts** — Automatic notifications for attendance risk warnings
- [ ] **Multi-language support** — Interface in multiple languages

---

## 👨‍💻 Author

**Machine Learning Project**  
Built with Python, Scikit-Learn, and Streamlit

---

## 📄 License

This project is for educational and research purposes.

---

<p align="center">
  <b>Campus Companion AI</b><br>
  Machine Learning Project<br>
  Developed using Python, Scikit-Learn and Streamlit<br>
  <br>
  © 2026
</p>
