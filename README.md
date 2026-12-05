# automatic-doodle
a machine learning project  for classifying customer support messages using Python and scikit-learn
Automatic Doodle — Customer Support Intent Classifier

Project Overview

Automatic Doodle is a supervised machine-learning project that classifies customer support messages into predefined categories using Natural Language Processing (NLP).

The objective is to automatically identify the intent behind a customer’s message and direct it to the appropriate support category.

Problem Statement

Customer support teams receive large volumes of messages daily. Manually categorizing these messages can be time-consuming.

This project explores how machine learning can automate the classification process and improve customer support workflows.

Machine Learning Approach

This project uses:

* Natural Language Processing (NLP)
* TF-IDF Vectorization for text feature extraction
* Logistic Regression for supervised text classification
* Scikit-learn for model development and evaluation

Classification Categories

1. Delivery
2. Billing
3. Returns
4. Account Support
5. Technical Support

Technologies

* Python
* Pandas
* Scikit-learn
* Joblib
* Pytest
* Git and GitHub

Project Objectives

* Prepare and organize a labeled text dataset.
* Perform text feature extraction.
* Train a supervised machine-learning model.
* Evaluate model performance using accuracy, precision, recall, and F1-score.
* Save and reuse the trained model.
* Test predictions using new customer messages.

Expected Output

The application should accept a customer message and return its predicted support category.

Example:

Input: “Where is my package?”

Output: “Delivery”

Project Status

In development.

This is an educational machine-learning project. Model performance will be reported after training and evaluation.

Future Improvements

* Expand the training dataset.
* Compare multiple classification algorithms.
* Add a confusion matrix.
* Build a REST API using FastAPI.
* Deploy the application online.
