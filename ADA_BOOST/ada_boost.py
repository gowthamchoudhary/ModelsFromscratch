import numpy as np
# from Decision_Tree.decision_tree import Decision_Tree_Classifier as Tree
from sklearn.tree import DecisionTreeClassifier as Tree
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import AdaBoostClassifier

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
        self.current_index = None
    def Cal_weighted_error(self,pred):
        err = np.sum(self.weights[self.y_train!=pred])/np.sum(self.weights)
        return err
    def Cal_alpha(self,err):
        err = np.clip(err,1e-10,1 - 1e-10)
        return 0.5*np.log((1-err)/err)   
    @staticmethod 
    def Encode_values(y):
        encoded_value = np.where(y==0,-1,1)
        return encoded_value
    def Update_weights(self,pred):
        encoded_pred=self.Encode_values(pred)
        encoded_y = self.Encode_values(self.y_train)
        self.weights = self.weights*np.exp(-self.alpha[self.current_index]*encoded_pred*encoded_y)
        normalized_weights = self.weights/np.sum(self.weights)
        self.weights = normalized_weights
        return self.weights


    def fit(self,X_train,Y_train):
        self.X_train=np.asarray(X_train)
        self.y_train=np.asarray(Y_train)
        self.n_samples = len(X_train)
        self.weights = np.ones(self.n_samples)/self.n_samples
        for i in range(self.n_estimator):
            self.current_index = i
            tree = Tree(max_depth=1)
            tree.fit(X_train,Y_train,sample_weight=self.weights)
            pred = tree.predict(X_train)
            err = self.Cal_weighted_error(pred)
            if err>=0.5 :
                break
            if err == 0:
                self.alpha.append(self.Cal_alpha(err))
                
                self.estimators.append(tree)
                break
            self.alpha.append(self.Cal_alpha(err))
            self.Update_weights(pred)
            self.estimators.append(tree)
    def prediction(self,x_test):
        x_test = np.asarray(x_test)
        tree_prediction = []
        weighted_pred = 0
        for i in range(len(self.estimators)):
            tree = self.estimators[i]
            pred = tree.predict(x_test)
            pred= self.Encode_values(pred)
            tree_prediction.append(pred)
            weighted_pred+=tree_prediction[i]*self.alpha[i]
        sign= np.sign(weighted_pred)
        final_pred = np.where(sign==-1,0,1)
        return final_pred
        
data = load_breast_cancer()
X,y =data.data,data.target
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
mera_model = ADA_BOOST(n_estimator=50)
mera_model.fit(X_train,y_train)
mera_pred = mera_model.prediction(X_test)
print("\n-------Mera MODEL-------\n")
print("Estimators Trained:\n",len(mera_model.estimators))
print("first 5 alphas:\n",np.round(mera_model.alpha[:5],4))
print("weights sum check:\n",np.sum(mera_model.weights))
print("Accuracy:\n",np.mean(mera_pred==y_test))
sk_model = AdaBoostClassifier(estimator=Tree(max_depth=1),n_estimators=50,random_state=42)
sk_model.fit(X_train,y_train)
sk_preds = sk_model.predict(X_test)
print("\n--------Sklearn AdaBoost--------\n:")
print("  Accuracy:          ", np.mean(sk_preds == y_test))
print("  Agreement (%):     ", np.mean(mera_pred == sk_preds) * 100)