import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import quad
from sympy import symbols, lambdify
from sympy.parsing.sympy_parser import (
    standard_transformations,
    implicit_multiplication_application,
    convert_xor,
    parse_expr,
)

# ----------------------------
# Step 1: User input
# ----------------------------
x_sym = symbols('x')

print("Enter expressions using standard Python/math notation.  These functions must be defined for all real numbers.")
print("Examples: sin(x), exp(-x), x**2, x, etc.\n")

inputTarget = input('Enter the target function f(x): ').strip()

# ----------------------------
# Step 2: Helper to turn a string into a fast numpy callable
# ----------------------------
def string_to_callable_if_passed(expr_str):
    """
    Convert a string like "sin(x) + x**2" into a function(x) -> float/array.
    """
    transformations = (standard_transformations +
                       (implicit_multiplication_application, convert_xor))
    expr = parse_expr(expr_str, transformations=transformations)
    func = lambdify(x_sym, expr, modules=['numpy', 'scipy'], dummify=False)
    return func

def string_to_callable(expr_str, name="function"):
    try:
        func_raw = string_to_callable_if_passed(expr_str)

        def func(x):
            val = func_raw(x)
            # If val is scalar and x is array, broadcast it
            if np.isscalar(val) and np.ndim(x) > 0:
                return np.full_like(x, val, dtype=float)
            return val

        # Test on scalar points only
        test_points = [0.1, 1.0, 2.0]
        for tp in test_points:
            val = func(tp)
            if not np.isfinite(val):
                raise ValueError("Function returned non-finite value")

        return func

    except Exception as e:
        print(f"Error parsing or evaluating {name}: {e}")
        raise



# Create the actual callable functions
f  = string_to_callable(inputTarget)   # target function
num_basis = int(input("How many basis functions? "))

basis = []
for i in range(num_basis):
    expr = input(f"Enter basis function g{i+1}(x): ").strip()
    basis.append(string_to_callable(expr, name=f"g{i+1}"))


# ----------------------------
# Step 3: Define interval (you can change it if you want)
# ----------------------------
print("\nEnter the interval [a, b] for the least-squares approximation.  If |a-b|>100, numerical integration may be slow or inaccurate")
while True:
    try:
        a = float(input("  Left endpoint a = "))
        b = float(input("  Right endpoint b = "))
        if b <= a:
            print("Error: b must be greater than a")
            continue
        break
    except:
        print("Please enter valid numbers")

print(f"\nUsing approximation interval [{a}, {b}]")


# ----------------------------
# Step 4: Compute Gram matrix G_ij = ∫ g_i(x) g_j(x) dx
# ----------------------------
n = len(basis)
G = np.zeros((n, n))

for i in range(n):
    for j in range(i, n):                 # symmetric matrix → compute only upper part
        integrand = lambda x: basis[i](x) * basis[j](x)
        integral, _ = quad(integrand, a, b, points=[0])  # points=[0] helps with possible singularities at 0
        G[i, j] = G[j, i] = integral

# ----------------------------
# Step 5: Compute right-hand side vector b_j = ∫ f(x) g_j(x) dx
# ----------------------------
b_vec = np.zeros(n)
for j in range(n):
    integrand = lambda x: f(x) * basis[j](x)
    integral, _ = quad(integrand, a, b, points=[0])
    b_vec[j] = integral


# ----------------------------
# Step 6: Solve the normal equations G c = b for the coefficients c
# ----------------------------
try:
    coeffs = np.linalg.solve(G, b_vec)
except np.linalg.LinAlgError:
    print("Gram matrix is singular – basis functions are linearly dependent on the interval.")
    raise

print("\nCoefficients:")
for i, c in enumerate(coeffs, 1):
    print(f"  c{i} (for g{i}(x)) = {c:.10f}")

# ----------------------------
# Step 7: Define the approximation and compute L2 error
# ----------------------------
def approximation(x):
    return sum(coeffs[i] * basis[i](x) for i in range(n))


# L2 error ||f - approx|| on [a,b]
error_integrand = lambda x: (f(x) - approximation(x))**2
l2_error = np.sqrt(quad(error_integrand, a, b)[0])

print(f"L2 approximation error on [{a},{b}]: {l2_error:.10f}")


# ----------------------------
# Step 8: Plot the result
# ----------------------------
xs = np.linspace(a, b, 800)
ys_target = f(xs)
ys_approx = approximation(xs)

plt.figure(figsize=(15, 9))
plt.plot(xs, ys_target, label=r"Target $f(x)$", linewidth=2)
plt.plot(xs, ys_approx, '--', label=r"Approximation $c_1 g_1 + c_2 g_2 + c_3 g_3 + ...$", linewidth=2)
plt.title(f"Least-Squares Approximation with User-Defined Basis\n"
          f"Error = {l2_error:.2e}")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True, alpha=0.4)
plt.tight_layout()
plt.show()