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
            tree.fit(X_train,Y_train,self.weights)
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
        

            


