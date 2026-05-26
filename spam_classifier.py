import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

def train_and_evaluate_classifier(X, y, classifier_type='naive_bayes'):
    """
    Trains and evaluates a spam classifier.
    
    Args:
        X (list or pd.Series): The email text data.
        y (list or pd.Series): The labels (e.g., 'spam' or 'ham').
        classifier_type (str): 'naive_bayes' or 'svm'.
    """
    print(f"--- Training {classifier_type.upper()} Classifier ---")
    
    # 1. Feature Extraction using TF-IDF
    # Convert text data into numerical vectors
    vectorizer = TfidfVectorizer(stop_words='english')
    X_vectorized = vectorizer.fit_transform(X)
    
    # 2. Train/Test Split
    # Split data into 80% training and 20% testing
    X_train, X_test, y_train, y_test = train_test_split(
        X_vectorized, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 3. Model Selection & Training
    if classifier_type == 'naive_bayes':
        # Multinomial Naive Bayes is excellent for text classification
        model = MultinomialNB()
    elif classifier_type == 'svm':
        # Support Vector Machine with a linear kernel is also great for text
        model = SVC(kernel='linear')
    else:
        raise ValueError("Invalid classifier_type. Choose 'naive_bayes' or 'svm'.")
        
    model.fit(X_train, y_train)
    
    # 4. Evaluation
    y_pred = model.predict(X_test)
    
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("\nClassification Report:\n", classification_report(y_test, y_pred, zero_division=0))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
    print("\n")
    
    return model, vectorizer

def predict_new_emails(model, vectorizer, new_emails):
    """
    Predicts whether new emails are spam or ham using the trained model.
    """
    print("--- Predictions on New Emails ---")
    new_emails_vectorized = vectorizer.transform(new_emails)
    predictions = model.predict(new_emails_vectorized)
    
    for email, prediction in zip(new_emails, predictions):
        print(f"[{prediction.upper()}] Email: '{email}'")


def cross_validate_classifier(X, y, classifier_type='naive_bayes', cv=5):
    """
    Performs stratified cross-validation using a pipeline (TF-IDF + classifier).
    Prints mean and std of accuracy across folds.
    """
    print(f"--- {classifier_type.upper()} Cross-Validation ({cv}-fold) ---")
    if classifier_type == 'naive_bayes':
        clf = MultinomialNB()
    elif classifier_type == 'svm':
        clf = SVC(kernel='linear')
    else:
        raise ValueError("Invalid classifier_type. Choose 'naive_bayes' or 'svm'.")

    pipeline = make_pipeline(TfidfVectorizer(stop_words='english'), clf)
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = cross_val_score(pipeline, X, y, cv=skf, scoring='accuracy')
    print(f"CV Accuracy: {scores.mean():.3f} ± {scores.std():.3f}\n")
    return scores

if __name__ == "__main__":
    # --- Example Dataset ---
    # In a real-world scenario, you would load this from a CSV file using pandas:
    # df = pd.read_csv('spam_dataset.csv')
    # X = df['text_column']
    # y = df['label_column']
    
    data = {
        'text': [
            "Win a free iPhone now! Click here to claim your prize.",
            "Hey John, are we still on for the meeting at 3 PM?",
            "CONGRATULATIONS! You have been selected to receive a $1000 Walmart gift card.",
            "Please review the attached quarterly financial report before tomorrow's presentation.",
            "Urgent: Your bank account has been compromised. Log in immediately to verify your identity.",
            "I'm running a bit late, see you in 10 minutes.",
            "Get cheap medication online! No prescription needed.",
            "Can you send me the recipe for that cake you made last week?",
            "Make money fast! Work from home and earn thousands of dollars a week.",
            "Happy birthday! Hope you have a great day."
        ],
        'label': ['spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham', 'spam', 'ham']
    }
    
    df = pd.DataFrame(data)
    X = df['text']
    y = df['label']
    
    # Run stratified 5-fold cross-validation for both classifiers
    cross_validate_classifier(X, y, classifier_type='naive_bayes', cv=5)
    cross_validate_classifier(X, y, classifier_type='svm', cv=5)
    
    # Train and evaluate using Naive Bayes
    nb_model, nb_vectorizer = train_and_evaluate_classifier(X, y, classifier_type='naive_bayes')
    
    # Train and evaluate using SVM
    svm_model, svm_vectorizer = train_and_evaluate_classifier(X, y, classifier_type='svm')
    
    # Test on some new, unseen emails
    new_emails_to_test = [
        "Earn $500 a day by clicking this link!",
        "Could you forward me the notes from yesterday's class?",
        "Your PayPal account has been limited. Please click to restore access."
    ]
    
    # Using the SVM model for predictions as an example
    predict_new_emails(svm_model, svm_vectorizer, new_emails_to_test)
