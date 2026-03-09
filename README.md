# Cuadratic-Minimization
Minimization for cuadratic equations
import numpy as np
import matplotlib.pyplot as plt
from src.gradient_descent import gradient_descent

# Function f(x) = x^2 + 2x + 1
def f(x):
    return (x[0] + 1)**2

def grad_f(x):
    return np.array([2*(x[0] + 1)])

x0 = np.array([5.0])
x_min, history = gradient_descent(f, grad_f, x0, lr=0.1)

print("Minimum found at:", x_min)
plt.plot(history)
plt.xlabel("Iteration")
plt.ylabel("f(x)")
plt.title("Gradient Descent Convergence")
plt.show()
