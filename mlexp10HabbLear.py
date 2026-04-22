import numpy as np

# Initial weights and Input vectors
w = np.array([1, -1, 0, 0.5])
Xi = [
    np.array([1, -2, 1.5, 0]),
    np.array([1, -0.5, -2, -1.5]),
    np.array([0, 1, -1, 1.5])
]

c = 1  # Learning rate

print("Initial weight vector:", w)
print("-" * 30)

for i, x in enumerate(Xi):
    # 1. Calculate net input (Dot Product)
    net = np.dot(w, x)
    
    # 2. Activation Function (f(net))
    f_net = np.sign(net)
    
    # If net is 0, np.sign returns 0. Often in Hebb, we treat 0 as 1.
    if f_net == 0: f_net = 1 
    
    # 3. Calculate weight adjustment (dw = c * f(net) * Xi)
    dw = c * f_net * x
    
    # 4. Update weights
    w = w + dw
    
    print(f"Iteration {i+1}:")
    print(f"  Input Xi: {x}")
    print(f"  Net: {net:.2f} | f(net): {f_net}")
    print(f"  Updated w: {w}\n")

print("-" * 30)
print("Final weight vector:", w)