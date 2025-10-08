import pandas as pd
import numpy as np
from collections import Counter
data = pd.DataFrame({
    'Hours_Studied': [2.0, 3.5, 5.0, 1.0, 4.0, 6.0, 1.5, 3.0, 2.5, 4.5],
    'Hours_Slept': [7.0, 6.0, 8.0, 5.0, 6.5, 8.5, 6.0, 7.0, 5.0, 7.5],
    'Prior_Grade': [70, 65, 80, 50, 78, 85, 60, 75, 55, 82],
    'Result': ['fail', 'fail', 'pass', 'fail', 'pass', 'pass', 'fail', 'pass', 'fail', 'pass']
})

data['Result'] = data['Result'].map({'fail':0, 'pass':1})
X = data[['Hours_Studied', 'Hours_Slept', 'Prior_Grade']].values
y = data['Result'].values
train_size = int(0.8 * len(X))
X_train, X_test = X[:train_size], X[train_size:]
y_train, y_test = y[:train_size], y[train_size:]
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
X_train_scaled = (X_train - mean) / std
X_test_scaled = (X_test - mean) / std

def euclidean_distance(a, b):
    return np.sqrt(np.sum((a - b)**2))


def knn_predict(X_train, y_train, X_test, k=3):
    predictions = []
    for test_point in X_test:
        distances = [euclidean_distance(test_point, train_point) for train_point in X_train]
        k_indices = np.argsort(distances)[:k]
        k_labels = [y_train[i] for i in k_indices]
        most_common = Counter(k_labels).most_common(1)[0][0]
        predictions.append(most_common)
    return np.array(predictions)


def evaluate(y_true, y_pred):
    accuracy = np.sum(y_true == y_pred) / len(y_true)
    tp = np.sum((y_pred==1) & (y_true==1))
    tn = np.sum((y_pred==0) & (y_true==0))
    fp = np.sum((y_pred==1) & (y_true==0))
    fn = np.sum((y_pred==0) & (y_true==1))
    precision = tp / (tp + fp) if (tp+fp) > 0 else 0
    recall = tp / (tp + fn) if (tp+fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision+recall) > 0 else 0
    confusion = np.array([[tn, fp],
                          [fn, tp]])
    return accuracy, precision, recall, f1, confusion

y_pred = knn_predict(X_train_scaled, y_train, X_test_scaled, k=3)
accuracy, precision, recall, f1, confusion = evaluate(y_test, y_pred)
print(f"Accuracy: {accuracy}")
print(f"Precision: {precision}")
print(f"Recall: {recall}")
print(f"F1-Score: {f1}")
print(f"Confusion Matrix:\n{confusion}")
new_student = np.array([3, 6.5, 77])
new_student_scaled = (new_student - mean) / std
new_prediction = knn_predict(X_train_scaled, y_train, [new_student_scaled], k=3)
print("Prediction ", 'pass' if new_prediction[0]==1 else 'fail')
