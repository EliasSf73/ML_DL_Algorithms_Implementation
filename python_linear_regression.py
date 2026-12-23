"""Linear regression with full-batch gradient descent."""

from collections.abc import Callable
import numpy as np


def mse_and_gradient_python(
    X: list[list[float]], y: list[float], weights: list[float]
) -> tuple[float, list[float]]:
    """Return mean squared error and its gradient using Python lists.

    X is a nonempty rectangular design matrix with one column per weight.
    y contains one target per row. The caller supplies a column of ones if
    fitting an intercept. Leave the inputs intact.
    """
    n=len(X) # number of datasets
    error=0
    
    w_gradient=[0]*len(weights)
    
    for i in range(n):# iterate over all datasets

        xi,yi=X[i],y[i]
        pred_y= sum(x*w for x,w in zip(xi,weights, strict=True))
        squared_error=(yi-pred_y)**2
        error+=1/n*squared_error
        # w_gradient[-1]+=-2/n*(yi-pred_y)
        # wj for each dataset i's feature j (xij)
        for j in range(len(weights)):
            w_gradient[j]+=-2/n*xi[j]*(yi-pred_y)
    
    
    return error,w_gradient

    

    # raise NotImplementedError


def fit_python(
    X: list[list[float]], y: list[float], learning_rate: float, iterations: int
) -> list[float]:
    """Fit with full-batch updates from zero weights and return the weights.

    Use the same design matrix convention as mse_and_gradient_python.
    An iteration count of zero returns the initial weights.
    """
    weights=[0]*len(X[0])
    for i in range (iterations):
        gradients=mse_and_gradient_python(X,y,weights)[1]
        for k in range(len(weights)):
            weights[k]-= learning_rate*gradients[k]

    return weights


    # raise NotImplementedError


def mse_and_gradient_numpy(X, y, weights):
    """Return mean squared error and its gradient using NumPy array operations.

    For X of shape (m, d), y has shape (m,) and weights has shape (d,).
    Return a scalar loss and an ndarray of shape (d,). X includes any
    intercept column. Leave the inputs intact.
    """
    n=len(X)
    predictions= np.dot(X,weights)
    residuals= y-predictions
    gradients=-2/n * np.dot(X.T,residuals )
    mse=1/n*np.sum(np.square(residuals))
    return mse,gradients
    # raise NotImplementedError


def fit_numpy(X, y, learning_rate: float, iterations: int):
    """Fit the same model with vectorized NumPy updates from zero weights.

    Return an ndarray of shape (d,). Zero iterations returns zero weights.
    """
    # initialize weights
    weights=[0]*len(X[0])
    weights=np.array(weights, dtype=float)
    for i in range(iterations):
        # for each iteration compute gradients
        gradients= mse_and_gradient_numpy(X,y,weights)[1]
        # update each weight per iteration
        
        weights+= -learning_rate*gradients

    return weights


    raise NotImplementedError


def numerical_gradient(
    objective: Callable[[list[float]], float],
    weights: list[float],
    epsilon: float = 1e-5,
) -> list[float]:
    """Estimate each partial derivative by centered finite differences.

    Use the given positive step and preserve the input weights.
    """
    gradients=[0]*len(weights)
    for j in range(len(weights)):
        weights_left,weights_right=weights.copy(),weights.copy()
        weights_left[j]=weights_left[j]-epsilon
        weights_right[j]=weights_right[j]+epsilon
        gradients[j]= (objective(weights_right)-objective(weights_left))/ (2*epsilon)
    
   
    return gradients
    raise NotImplementedError
