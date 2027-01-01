import numpy as np
from Decision_Tree.decision_tree import Decision_Tree_Classifier as Tree


class ADA_BOOST:

    def __init__(self, n_estimator):
        self.n_estimator = n_estimator
        self.alpha = []
        self.estimators = []
        self.X_train = None
        self.y_train = None
        self.n_samples = None
        self.weights = None
        self.classes = None

    def Cal_weighted_error(self, pred):
        incorrect = self.y_encoded != pred
        return np.sum(self.weights * incorrect)

    def Cal_alpha(self, err):
        err = np.clip(err, 1e-10, 1 - 1e-10)
        alpha = 0.5 * np.log((1 - err) / err)
        self.alpha.append(alpha)
        return alpha

    def Update_weights(self, pred, alpha):
        self.weights = self.weights * np.exp(
            -alpha * self.y_encoded * pred
        )
        return self

    def Normalize_updated_weights(self):
        self.weights = self.weights / np.sum(self.weights)
        return self

    def fit(self, X_train, y_train):
        self.X_train = np.asarray(X_train)
        self.y_train = np.asarray(y_train)
        self.classes = np.unique(y_train)
        if len(self.classes) != 2:
            raise ValueError("AdaBoost implementation requires binary classification.")
        self.y_encoded = np.where(
            self.y_train == self.classes[0], -1, 1
        )
        self.n_samples = len(y_train)
        self.weights = np.ones(self.n_samples) / self.n_samples

        for i in range(self.n_estimator):

            tree = Tree(max_depth=1)

            tree.fit(
                self.X_train,
                self.y_train,
                self.weights
            )

            pred = tree.predict(self.X_train)

            pred = np.where(
                pred == self.classes[0], -1, 1
            )

            err = self.Cal_weighted_error(pred)

            
            if err >= 0.5:
                break

            alpha = self.Cal_alpha(err)

            self.estimators.append(tree)

            self.Update_weights(pred, alpha)

            self.Normalize_updated_weights()
            if err < 1e-10:
                break

        return self

    def predict(self, X):

        X = np.asarray(X)

        final_prediction = np.zeros(len(X))

        for tree, alpha in zip(self.estimators, self.alpha):

            pred = tree.predict(X)

            pred = np.where(
                pred == self.classes[0], -1, 1
            )

            final_prediction += alpha * pred

        return np.where(
            final_prediction >= 0,
            self.classes[1],
            self.classes[0]
        )