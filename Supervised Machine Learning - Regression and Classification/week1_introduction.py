
"""
Supervised learning
Regression is a type of supervised learning where the output variable is continuous (infinitely possible outputs, e.g. housing prices).
Classification is a type of supervised learning where the output variable is categorical (small number of outputs, eg. dog/cat, 1/2, True/False).

Unsupervised learning
Clustering is a type of unsupervised learning where the task is to group data points into clusters based on similarity, without using predefined labels.

Linear regression
Linear regression is a statistical and machine learning method used to model the relationship between one dependent variable (the outcome you want to predict) and one or more independent variables (the inputs or predictors). At its core, linear regression tries to fit a straight line (in higher dimensions, a hyperplane) through the data that best represents the relationship between inputs and output.

input - feature, output - target, f - function f or model, ŷ (y hat) - estimate/prediction from f
fwb(x)= wx + b OR f(x) = wx + b - linear regressino with one variable
w, b - parameters/coefficients/weights 
Here, w represents the weight (or coefficient), which tells us how strongly the input feature influences the prediction, and 
b is the bias (or intercept), which shifts the line up or down.

Cost function (square error cost function)
J(w,b) = (1 / 2m) * Σ ( (ŷ - y)² ). The goal of the cost function is to minimize J(w,b)
We train the model by minimizing a cost function, typically Mean Squared Error (MSE), which measures the difference between the predicted values and the actual values. The smaller the cost, the better the fit.
They are optimized using algorithms like Gradient Descent, which updates the weights step by step to reduce the cost function.

"""

import math
import numpy as np
import matplotlib.pyplot as plt

x_train = np.array([1.0, 2.0])
y_train = np.array([300.0, 500.0])
print(f'x_train = {x_train}')
print(f'y_train = {y_train}')

print(f'x_train.shape = {x_train.shape}')
m = x_train.shape[0]
m = len(x_train)
print(f"Number of training examples is: {m}")

w = 200
b = 100

def compute_model_output(x, w, b):
    m = x.shape[0]
    f_wb = np.zeros(m)
    for i in range(m):
        f_wb[i] += w * x[i] + b
    return f_wb

# tmp_f_wb = compute_model_output(x_train, w, b)
# plt.plot(x_train, tmp_f_wb, c='b', label='ŷ')
# plt.scatter(x_train, y_train, marker='x', c='r',label='Actual Values')
# plt.title('Housing Prices')
# plt.ylabel('Price (in $1000s)')
# plt.xlabel('Size (in 1000s of sqft)')
# plt.legend()
# plt.show()

def compute_cost(x, y, w, b):
    m = x.shape[0]
    cost = 0
    for i in range(m):
        f_wb = w * x[i] + b
        cost += (f_wb - y[i])**2

    return cost/(2*m)

cost = compute_cost(x_train, y_train, w, b)
print(f'cost = {cost}')

# Gradient Descent
# w = w - alpha * dj_dw ,  b = b - alpha * dj_db
# dj_dw = (1/m) * Σ[(w*x[i] + b - y[i]) * x[i]]
# alpha - learning rate, dj_dw - derivative
# "Batch" gradient descent means updating the parameters using the gradients computed from the entire training set in each iteration.

def compute_gradient(x, y, w, b):
    m = x.shape[0]
    dj_dw = 0
    dj_db = 0
    for i in range(m):
        f_wb = w * x[i] + b # ŷ
        dj_dw_i = (f_wb - y[i]) * x[i]
        dj_db_i = (f_wb - y[i])
        dj_dw += dj_dw_i
        dj_db += dj_db_i
    dj_dw /= m
    dj_db /= m
    return dj_dw, dj_db

def gradien_descent(x, y, w_in, b_in, alpha, num_iters, cost_function, gradient_function):
    J_history = []
    p_history = []
    w = w_in
    b = b_in

    for i in range(num_iters):
        dj_dw, dj_db = gradient_function(x, y, w, b)

        w -= alpha * dj_dw
        b -= alpha * dj_db

        if i < 100000:
            J_history.append(cost_function(x, y, w, b))
            p_history.append([w, b])
        
        if i % math.ceil(num_iters/10) == 0:
            print(f'Iteration {i:4}: Cost {J_history[-1]:0.2e} ',
                  f'dj_dw: {dj_dw:0.3e}, dj_db: {dj_db:0.3e}',
                  f'w: {w:0.3e}, b: {b:0.5e}')
    return w, b, J_history, p_history

w,b,J_hist, p_h = gradien_descent(x_train, y_train, 0, 0, 0.02, 10000, compute_cost, compute_gradient)
print(f'w: {w}, b: {b}')

tmp_f_wb = compute_model_output(x_train, w, b)
plt.plot(x_train, tmp_f_wb, c='b', label='ŷ')
plt.scatter(x_train, y_train, marker='x', c='r',label='Actual Values')
plt.title('Housing Prices')
plt.ylabel('Price (in $1000s)')
plt.xlabel('Size (in 1000s of sqft)')
plt.legend()
plt.show()

# fig, (ax1, ax2) = plt.subplots(1, 2, constrained_layout=True, figsize=(12,4))
# ax1.plot(J_hist[:100])
# ax2.plot(1000 + np.arange(len(J_hist[1000:])), J_hist[1000:])
# ax1.set_title("Cost vs. iteration(start)");  ax2.set_title("Cost vs. iteration (end)")
# ax1.set_ylabel('Cost')            ;  ax2.set_ylabel('Cost') 
# ax1.set_xlabel('iteration step')  ;  ax2.set_xlabel('iteration step') 
# plt.show()


