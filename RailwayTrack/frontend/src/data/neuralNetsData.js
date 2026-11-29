export const AND_GATE_DATA = {
  filePath: 'D:\\Project\\Perceptron\\AND.py',
  weights: { w1: 1, w2: 1, bias: -1.5 },
  code: `# Patch 1: Define weights and bias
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
    main()`,
  terminalOutput: `x1 x2 |   z   | output
 0  0 | -1.5  |   0
 0  1 | -0.5  |   0
 1  0 | -0.5  |   0
 1  1 |  0.5  |   1`,
  rows: [
    { x1: 0, x2: 0, z: -1.5, expected: 0, predicted: 0 },
    { x1: 0, x2: 1, z: -0.5, expected: 0, predicted: 0 },
    { x1: 1, x2: 0, z: -0.5, expected: 0, predicted: 0 },
    { x1: 1, x2: 1, z: 0.5, expected: 1, predicted: 1 },
  ],
  accuracy: '100% (4/4)',
};

export const OR_GATE_DATA = {
  filePath: 'D:\\Project\\Perceptron\\OR.py',
  weights: { w1: 1, w2: 1, bias: -0.5 },
  code: `# Patch 1: Define weights and bias
W1, W2 = 1, 1
BIAS = -0.5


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
    main()`,
  terminalOutput: `x1 x2 |   z   | output
 0  0 | -0.5  |   0
 0  1 |  0.5  |   1
 1  0 |  0.5  |   1
 1  1 |  1.5  |   1`,
  rows: [
    { x1: 0, x2: 0, z: -0.5, expected: 0, predicted: 0 },
    { x1: 0, x2: 1, z: 0.5, expected: 1, predicted: 1 },
    { x1: 1, x2: 0, z: 0.5, expected: 1, predicted: 1 },
    { x1: 1, x2: 1, z: 1.5, expected: 1, predicted: 1 },
  ],
  accuracy: '100% (4/4)',
};

export const MLP_XOR_DATA = {
  filePath: 'D:\\Project\\MLP_XOR.py',
  weights: {
    w1: 1,
    w2: 1,
    biasOr: -0.5,
    biasAnd: -1.5,
    w3: 1,
    w4: -1,
    biasOutput: -0.5,
  },
  code: `# Patch 1: Define weights and bias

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
    main()`,
  terminalOutput: `x1 x2 | OR | AND | XOR
 0  0 |  0 |  0  |  0
 0  1 |  1 |  0  |  1
 1  0 |  1 |  0  |  1
 1  1 |  1 |  1  |  0`,
  rows: [
    { input: '(0, 0)', x1: 0, x2: 0, z1: -0.5, A: 0, z2: -1.5, B: 0, z3: -0.5, expected: 0, predicted: 0, squaredError: 0 },
    { input: '(0, 1)', x1: 0, x2: 1, z1: 0.5, A: 1, z2: -0.5, B: 0, z3: 0.5, expected: 1, predicted: 1, squaredError: 0 },
    { input: '(1, 0)', x1: 1, x2: 0, z1: 0.5, A: 1, z2: -0.5, B: 0, z3: 0.5, expected: 1, predicted: 1, squaredError: 0 },
    { input: '(1, 1)', x1: 1, x2: 1, z1: 1.5, A: 1, z2: 0.5, B: 1, z3: -0.5, expected: 0, predicted: 0, squaredError: 0 },
  ],
  accuracy: '100% (4/4)',
};
