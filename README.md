
# 📱 Samsung Mobile Review Sentiment Analysis

## Project Overview
This project uses Natural Language Processing (NLP) and Machine Learning to analyse customer reviews of Samsung mobile phones and classify them into three sentiment categories:

- Positive
- Negative
- Neutral

The project includes an interactive Streamlit web application for analysing individual reviews and multiple reviews through CSV upload.

## Features
- Text preprocessing and cleaning
- Exploratory Data Analysis (EDA)
- TF-IDF text vectorization
- Sentiment classification using multiple ML algorithms
- Model comparison and evaluation
- Individual review sentiment prediction
- Batch prediction using CSV files
- Interactive Streamlit dashboard

## Machine Learning Models
- Logistic Regression
- Multinomial Naive Bayes
- Linear Support Vector Machine (SVM)
- Multi-Layer Perceptron (MLP)

The Linear SVM model was selected based on its macro F1-score.

## Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- NLTK
- Matplotlib
- Seaborn
- Streamlit
- Jupyter Notebook

## Project Structure
```text
NLP-Sentiment-Analysis/
├── app/
│   └── app.py
├── models/
├── notebooks/
│   └── NLP_Sentiment_Analysis.ipynb
├── data/
├── screenshots/
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run the Application

1. Clone this repository:
   ```bash
   git clone https://github.com/Pavan2829/NLP-Sentiment-Analysis.git
   ```

2. Navigate to the project directory:
   ```bash
   cd NLP-Sentiment-Analysis
   ```

3. Install the required dependencies:
   ```bash
   pip install -r requirements.txt
   ```

4. Run the Streamlit application:
   ```bash
   streamlit run app/app.py
   ```

Note: The trained model files must be generated or obtained separately and placed in the `models/` folder before running the application.


## 📸 Application Screenshots

### 1. Home Page
![Application Home Page](screenshots/home.png)

### 2. Individual Sentiment Prediction
![Individual Prediction](screenshots/individual_prediction.png)

### 3. Batch Sentiment Prediction
![Batch Prediction](screenshots/batch_prediction.png)


## 🚀 Live Demo

Try the application here:

https://samsung-review-sentiment.streamlit.app/



## Author
**Pavan Kumar Jangala**

B.Tech – Computer Science and Engineering (Data Science)

GitHub: https://github.com/Pavan2829
