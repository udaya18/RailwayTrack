# Patch 1: Define weights and bias
W1, W2 = 1, 1
BIAS = -1.5


# Patch 2: Step activation function
def step(z):
    return 1 if z > 0 else 0


# Patch 3: Perceptron function
def perceptron(x1, x2):
    z = W1 * x1 + W2 * x2 + BIAS
    return step(z)


# Patch 4: Main function and nested loops
def main():
    print("x1 x2 |   z   | output")

    for x1 in (0, 1):
        for x2 in (0, 1):
            z = W1 * x1 + W2 * x2 + BIAS
            print(f" {x1}  {x2} | {z:4.1f}  |   {perceptron(x1, x2)}")


# Patch 5: Python entry-point check
if __name__ == "__main__":
    main()