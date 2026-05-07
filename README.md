# SMS Spam Classifier

## Overview
This project is a machine learning-based SMS Spam Classifier that classifies messages as spam or ham (not spam).

## Features
- Text preprocessing (lowercasing, stopword removal)
- TF-IDF vectorization
- Naive Bayes classification
- Interactive user input for real-time prediction

## Technologies Used
- Python
- Scikit-learn
- NLTK
- Pandas

## How to Run
1. Install dependencies:
   pip install pandas scikit-learn nltk

2. Run the script:
   python spam_classifier.py

## Model Details
- Algorithm: Multinomial Naive Bayes
- Vectorizer: TF-IDF
- Handles real-world noisy SMS data

The model predicts based on learned patterns from real SMS data.

## Example
Input: "You have won a free ticket"
Output: spam

Input: "Hey, are we meeting today?"
Output: ham