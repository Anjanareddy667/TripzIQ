# 🌍 TripzIQ – AI-Powered Travel Recommendation System

TripzIQ is an intelligent travel recommendation platform designed to help users discover destinations based on their interests, budget, travel duration, group preferences, and location.

The system uses Machine Learning and data-driven recommendation techniques to provide personalized travel suggestions and help users discover lesser-known destinations.

## 🚀 Key Features

- **Personalized Recommendations:** Suggests travel destinations based on user preferences.
- **TF-IDF Text Processing:** Uses TF-IDF vectorization with unigram and bigram features for processing destination-related text.
- **Hidden Gems Discovery:** Identifies less popular destinations using popularity, crowd levels, and ratings.
- **Budget-Based Filtering:** Helps users explore destinations according to their budget.
- **Duration-Based Recommendations:** Considers available travel time.
- **Distance-Based Recommendations:** Incorporates geographical distance into destination selection.
- **Interactive Interface:** Provides an interactive experience using Streamlit.

## 🧠 Machine Learning Approach

The project uses a content-based recommendation approach with feature engineering and weighted scoring.

### Recommendation Components

1. Text preprocessing and TF-IDF vectorization.
2. User preference-based destination matching.
3. Weighted scoring for personalized recommendations.
4. Hidden Gems identification using:
   - Inverse popularity
   - Crowd level
   - Destination ratings

## 🛠️ Tech Stack

- **Programming Language:** Python
- **Machine Learning:** Scikit-learn
- **Data Processing:** Pandas, NumPy
- **Text Processing:** TF-IDF
- **Frontend:** Streamlit
- **Dataset:** Excel

## 📂 Project Structure

```text
TripzIQ/
│
├── app.py
├── tripziq_features.py
├── requirements.txt
├── README.md
│
├── data/
│   └── indian_travel_destinations.xlsx
│
└── docs/
    └── ppt3.pdf
```

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/Anjanareddy667/TripzIQ.git
```

### 2. Navigate to the project directory

```bash
cd TripzIQ
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the application

```bash
streamlit run app.py
```

## 🎯 Project Objective

To make travel planning smarter and more personalized through Machine Learning, helping users discover destinations that match their interests while uncovering hidden travel gems.

---

**TripzIQ – Discover More. Travel Smarter.** 🌍
