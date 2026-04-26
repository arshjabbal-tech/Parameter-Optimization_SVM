import numpy as np
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

def random_search_svm(X_train, X_test, y_train, y_test, iterations=100):
    best_acc = 0
    best_params = None
    convergence = []

    for i in range(iterations):
        C = np.random.uniform(0.01, 1000)
        gamma = np.random.uniform(0.0001, 10)
        kernel = np.random.choice(['linear', 'rbf', 'poly'])

        model = SVC(C=C, gamma=gamma, kernel=kernel)
        model.fit(X_train, y_train)

        preds = model.predict(X_test)
        acc = accuracy_score(y_test, preds)
        print(f"Iteration {i}: acc={acc}")
        if acc > best_acc:
            best_acc = acc
            best_params = (kernel, C, gamma)

        convergence.append(acc)

    return best_acc, best_params, convergence