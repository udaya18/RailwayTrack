# Patch 1: Define weights and bias

W1, W2 = 1, 1

BIAS_OR = -0.5
BIAS_AND = -1.5

W3, W4 = 1, -1
BIAS_OUTPUT = -0.5


# Patch 2: Step activation function

def step(z):
    return 1 if z > 0 else 0


# Patch 3: XOR perceptron function

def perceptron(x1, x2):

    # Hidden neuron A: OR
    z1 = W1 * x1 + W2 * x2 + BIAS_OR
    A = step(z1)

    # Hidden neuron B: AND
    z2 = W1 * x1 + W2 * x2 + BIAS_AND
    B = step(z2)

    # Output neuron
    z3 = W3 * A + W4 * B + BIAS_OUTPUT
    Y = step(z3)

    return z1, A, z2, B, z3, Y


# Patch 4: Main function and nested loops

def main():

    print("x1 x2 | OR | AND | XOR")

    for x1 in (0, 1):
        for x2 in (0, 1):

            z1, A, z2, B, z3, Y = perceptron(x1, x2)

            print(f" {x1}  {x2} |  {A} |  {B}  |  {Y}")


# Patch 5: Python entry-point check

if __name__ == "__main__":
    main()