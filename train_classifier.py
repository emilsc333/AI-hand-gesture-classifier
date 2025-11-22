import csv
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

labels = []
features = []


with open('gesture_data.csv', 'r') as f:
    reader = csv.reader(f)
    for row in reader:
        labels.append(row[0])
        features.append(list(map(float, row[1:])))


features = np.array(features)   # converts lists to numpy arrays
labels = np.array(labels)


X_train, X_test, y_train, y_test = train_test_split(features, labels, test_size = 0.2, random_state = 42)


clf = RandomForestClassifier(n_estimators = 100, random_state = 42)
clf.fit(X_train, y_train)


y_pred = clf.predict(X_test)


acc = accuracy_score(y_test, y_pred)
print(f'Accuracy:{acc*100:.2f}%')


joblib.dump(clf,'gesture_classifier_model.pkl')
print('Model saved as gesture_classifier_model.pkl')
