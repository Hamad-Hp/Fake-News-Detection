Fake News Detection System

An English Fake News Detection System built using Machine Learning and Natural Language Processing (NLP). This project analyzes news articles and predicts whether the given information is REAL, FAKE, or UNCERTAIN.

Project Overview

The system uses machine learning algorithms to classify news articles based on their textual content. TF-IDF vectorization is used to extract text features before classification.

Technologies Used
Python
Machine Learning
Natural Language Processing (NLP)
Scikit-learn
Pandas
NumPy
TF-IDF Vectorization
Streamlit
Dataset

The project uses two CSV datasets:

True.csv – Contains real news articles.
Fake.csv – Contains fake news articles.

These datasets are used to train and evaluate the machine learning models.

Machine Learning Algorithms

Three classification algorithms are implemented:

Logistic Regression
Multinomial Naive Bayes
Random Forest Classifier
Feature Extraction

TF-IDF (Term Frequency-Inverse Document Frequency) is used to convert text into numerical features that machine learning algorithms can process.

Project Structure
text
Fake-News-Detection-System/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
├── True.csv
├── Fake.csv
│
└── trained_model.pkl



Installation

Clone the repository:

bash
git clone https://github.com/Hamad-Hp/Fake-News-Detection-System.git


Navigate to the project directory:

bash
cd Fake-News-Detection-System


Install the required dependencies:

bash
pip install -r requirements.txt

Train the Model

Run the following command:

bash
python train_model.py


This trains the machine learning models using the provided datasets.

Run the Application

Start the Streamlit application:

bash
streamlit run app.py


Open the local URL displayed in your terminal to use the application.

Output

The system provides three possible predictions:

REAL – The model classifies the input as real news.
FAKE – The model classifies the input as fake news.
UNCERTAIN – The model does not have sufficient confidence to make a classification.
Limitations
Predictions depend on the quality and diversity of the training dataset.
The system analyzes text patterns rather than independently verifying news against trusted sources.
Predictions may be inaccurate for historical, scientific, technological, or unfamiliar topics.

Note: This project is an educational machine learning system and should not be treated as a definitive fact-checking service.

Future Improvements
Improve classification accuracy.
Add more diverse and verified datasets.
Improve detection of historical and scientific news.
Implement advanced NLP models.
Add source-based fact verification.

Author

Developed as a Machine Learning and Natural Language Processing project.

License

This project is intended for educational and research purposes.
