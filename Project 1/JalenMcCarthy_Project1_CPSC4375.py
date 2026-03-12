import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import LabelEncoder

#Create class that implements logistic regression model
#for multi-class classification
class LogisticRegression:

    #Default parameters for LogisiticRegression class
    def __init__(self, learning_rate=0.0001, num_iterations=10000, fit_intercept=True, verbose=False):
        self.learning_rate = float(learning_rate)
        self.num_iterations = int(num_iterations)
        self.fit_intercept = fit_intercept
        self.verbose = verbose

    # Help add column of 1's to input matrix to help with logistic
    # regression equation
    def add_intercept(self, X):
        intercept = np.ones((X.shape[0], 1))
        return np.concatenate((intercept, X), axis=1)

    # Calculate sigmoid function value
    #Sigmoid/Logistic function
    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    # Calculates probability distribution for each category
    def softmax(self, z):
        exp_z = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp_z / np.sum(exp_z, axis=1, keepdims=True)

    #Help measure how well the model's predictions and actual values
    #are to each other
    def loss(self, h, y):
        return (-y * np.log(h)).mean()

    # Train model on input data and target values.
    # Function performs gradient descent to help min. loss function
    def fit(self, X, y):
        if self.fit_intercept:
            X = self.add_intercept(X)
        self.theta = np.zeros((X.shape[1], len(np.unique(y))))

        for i in range(self.num_iterations):
            z = np.dot(X, self.theta)
            h = self.softmax(z)
            gradient = np.dot(X.T, (h - self.one_hot(y))) / y.size
            self.theta -= self.learning_rate * gradient

            if self.verbose == True and i % 1000 == 0:
                z = np.dot(X, self.theta)
                h = self.softmax(z)
                loss = self.loss(h, self.one_hot(y))
                print(f'Loss: {loss} \t')

    #Predict probabilities of target class for input data that
    #is using the trained model
    def predict_prob(self, X):
        if self.fit_intercept:
            X = self.add_intercept(X)
        return self.softmax(np.dot(X, self.theta))

    # Predict target class for input data using the trained model.
    def predict(self, X):
        return np.argmax(self.predict_prob(X), axis=1)

    # One-hot encode target values to help with prediction accuracy
    def one_hot(self, y):
        num_classes = len(np.unique(y))
        one_hot_y = np.zeros((len(y), num_classes))
        for i in range(len(y)):
            one_hot_y[i, y[i]] = 1
        return one_hot_y

def main():
     # Load Iris data set from CSV file
    df = pd.read_csv('Iris.csv')
    
    #Taking all the rows and cols except last col, which is y
    # Take all rows in last column
    X = df.iloc[:, :-1].values
    y = df.iloc[:, -1:].values

    # Replace categorical values with numerical values
    df['Species'].replace(0, 'Iris-setosa', inplace = True)
    df['Species'].replace(1, 'Iris-versicolor', inplace = True)
    df['Species'].replace(2, 'Iris-virginica', inplace = True)

    #Use LabelEncoder and fit_transform to transform special
    #names into numerical values
    le = LabelEncoder()
    y = le.fit_transform(df['Species']).reshape(-1,1)

    #User input for learning rate and number of iterations
    learning_rate = float(input("Enter the learning rate: "))
    num_iterations = int(input("Enter the number of iterations: "))

    #Create an instance of logistic regression with user inputs
    model = LogisticRegression(learning_rate = learning_rate, num_iterations = num_iterations)

    #Split dataset into training set and testing set
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.3, random_state = 0)

    #Train model
    model.fit(X_train, y_train)

    #Make predictions on the testing set
    y_pred = model.predict(X_test)

    # Compute accuracy of the model
    accuracy = accuracy_score(y_test, y_pred)
    print(f'Accuracy: {accuracy}')

    #Create scatter plot 
    fig, ax = plt.subplots()
    for species, group in df.groupby('Species'):
        ax.scatter(group['SepalLengthCm'], group['SepalWidthCm'], label = species)
    ax.legend()
    ax.set_xlabel('Sepal Length (cm)')
    ax.set_ylabel('Sepal Width (cm)')
    ax.set_title('Iris Data')
    plt.show()
    
main()