# Regression with multiple features (multiple linear regression)
# f(x) = w1*x1 + w2*x2 + ... + wn*xn + b = w.x + b
# w and b for linear regression can be found with "Normal equation" (only for LR). Slow for features > 10,000

import copy, math
import numpy as np
import matplotlib.pyplot as plt

# Vectors
# w = np.array([1.0, 2.5, -3.3])
# b = 4
# x = np.array([10, 20, 30])
# f = np.dot(w, x) + b

# np.zeros(4) # [0. 0. 0. 0.]
# foo = np.arange(4.) # [0. 1. 2. 3.]
# np.random.rand(4) # [0.28325465 0.5625787  0.27707844 0.77508296]
# np.random.random_sample(4) # [0.28955652 0.01668814 0.36726537 0.05709168]
# np.sum(foo)
# np.mean(foo) 
# np.zeros((1, 5)) # [[0. 0. 0. 0. 0.]]
# np.zeros((2, 1)) # [[0.], [0.]]
# np.arange(6).reshape(-1, 2) # [[0 1], [2 3], [4 5]]


X_train = np.array([[2104, 5, 1, 45], [1416, 3, 2, 40], [852, 2, 1, 35]])
y_train = np.array([460, 232, 178])
b_init = 785.1811367994083
w_init = np.array([ 0.39133535, 18.75376741, -53.36032453, -26.42131618])

def compute_cost(X, y, w, b): 
    m = X.shape[0]
    cost = 0.0
    for i in range(m):                                
        f_wb_i = np.dot(X[i], w) + b           #(n,)(n,) = scalar (see np.dot)
        cost = cost + (f_wb_i - y[i])**2       #scalar
    cost = cost / (2 * m)                      #scalar    
    return cost

cost = compute_cost(X_train, y_train, w_init, b_init)
print(f'Cost at optimal w : {cost}')

def compute_gradient(X, y, w, b): 
    m,n = X.shape
    dj_dw = np.zeros((n,))
    dj_db = 0.

    for i in range(m):                             
        err = (np.dot(X[i], w) + b) - y[i]   
        for j in range(n):                         
            dj_dw[j] = dj_dw[j] + err * X[i, j]    
        dj_db = dj_db + err                        
    dj_dw = dj_dw / m                                
    dj_db = dj_db / m                                
        
    return dj_db, dj_dw

#Compute and display gradient 
tmp_dj_db, tmp_dj_dw = compute_gradient(X_train, y_train, w_init, b_init)
print(f'dj_db at initial w,b: {tmp_dj_db}')
print(f'dj_dw at initial w,b: {tmp_dj_dw}')


def gradient_descent(X, y, w_in, b_in, cost_function, gradient_function, alpha, num_iters): 
    """
    Performs batch gradient descent to learn w and b. Updates w and b by taking 
    num_iters gradient steps with learning rate alpha
    
    Args:
      X (ndarray (m,n))   : Data, m examples with n features
      y (ndarray (m,))    : target values
      w_in (ndarray (n,)) : initial model parameters  
      b_in (scalar)       : initial model parameter
      cost_function       : function to compute cost
      gradient_function   : function to compute the gradient
      alpha (float)       : Learning rate
      num_iters (int)     : number of iterations to run gradient descent
      
    Returns:
      w (ndarray (n,)) : Updated values of parameters 
      b (scalar)       : Updated value of parameter 
      """
    
    # An array to store cost J and w's at each iteration primarily for graphing later
    J_history = []
    w = copy.deepcopy(w_in)  #avoid modifying global w within function
    b = b_in
    
    for i in range(num_iters):

        # Calculate the gradient and update the parameters
        dj_db,dj_dw = gradient_function(X, y, w, b)   ##None

        # Update Parameters using w, b, alpha and gradient
        w = w - alpha * dj_dw               ##None
        b = b - alpha * dj_db               ##None
      
        # Save cost J at each iteration
        if i<100000:      # prevent resource exhaustion 
            J_history.append( cost_function(X, y, w, b))

        # Print cost every at intervals 10 times or as many iterations if < 10
        if i% math.ceil(num_iters / 10) == 0:
            print(f"Iteration {i:4d}: Cost {J_history[-1]:8.2f}   ")
        
    return w, b, J_history #return final w,b and J history for graphing

# initialize parameters
initial_w = np.zeros_like(w_init)
initial_b = 0.
# some gradient descent settings
iterations = 1000
alpha = 5.0e-7
# run gradient descent 
w_final, b_final, J_hist = gradient_descent(X_train, y_train, initial_w, initial_b,
                                                    compute_cost, compute_gradient, 
                                                    alpha, iterations)
print(f"b,w found by gradient descent: {b_final:0.2f},{w_final} ")
m,_ = X_train.shape
for i in range(m):
    print(f"prediction: {np.dot(X_train[i], w_final) + b_final:0.2f}, target value: {y_train[i]}")


# plot cost versus iteration  
fig, (ax1, ax2) = plt.subplots(1, 2, constrained_layout=True, figsize=(12, 4))
ax1.plot(J_hist)
ax2.plot(100 + np.arange(len(J_hist[100:])), J_hist[100:])
ax1.set_title("Cost vs. iteration");  ax2.set_title("Cost vs. iteration (tail)")
ax1.set_ylabel('Cost')             ;  ax2.set_ylabel('Cost') 
ax1.set_xlabel('iteration step')   ;  ax2.set_xlabel('iteration step') 
plt.show()


# Feature scalling
# 1. Devide each feature by the maximum value
# 2. Mean normalization (~-1 to ~1 for x and y axises), μ
# For example: 300 <= x1 <= 2000, μ1 = 600, (x - 600)/(2000 - 300), -0.18 <= x1 <= 0.82
# For example:   0 <= x2 <= 5   , μ2 = 2.3, (x - 2.3)/(5 - 0)     , -0.46 <= x1 <= 0.54
# 3. Z-score normalization (standard deviation - σ (sigma))
# σ1 = 450, μ1 = 600, x1 = (x1 - μ1) / σ1, -0.67 <= x1 <= 3.1
# σ2 = 1.4, μ1 = 2.3, x2 = (x2 - μ2) / σ2, -1.60 <= x2 <= 1.9
 
from utils.week2_scaling_features_data import load_house_data

X_train, y_train = load_house_data()
X_features = ['size(sqft)','bedrooms','floors','age']

# Make sure gradient descent is working correctly
# Create a learning curve plot. After some iterations, we'll notice that the cost function
# is likely converged after x amount of iterations.
# Let e (epsilon) be 1e-3. If J(w,b) deacreases by <= e in one iteration, this means that we can declare convergence

# Polynomial regression
# f(x) = w1*x + w2*(x**2) + b, # f(x) = w1*x + w2*(x**2) + w3*(x**3) + b, # f(x) = w1*x + w2*(math.sqrt(x)) + b

