import numpy as np
from mnist import MNIST

# функции активации
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    return x * (1 - x)

#входы и правильные ответы
training_inputs = np.array([
    [1, 0, 1],
    [1, 1, 1],
    [1, 0, 0],
    [0, 1, 1]
])

training_outputs = np.array([[0, 1, 1, 0]]).T

#инициализация весов
np.random.seed(1)
# 3 входа → 23 нейрона
weights_input_hidden = 2 * np.random.random((3, 23)) - 1
# 23 нейрона → 1 выход
weights_hidden_output = 2 * np.random.random((23, 1)) - 1

#обучение
for epoch in range(1000):
    # прямой проход
    input_layer = training_inputs
    hidden_layer = sigmoid(np.dot(input_layer, weights_input_hidden))
    output_layer = sigmoid(np.dot(hidden_layer, weights_hidden_output))

 # ошибка
    output_error = training_outputs - output_layer

 # обратное распространение
    output_delta = output_error * sigmoid_derivative(output_layer)
    hidden_error = output_delta.dot(weights_hidden_output.T)
    hidden_delta = hidden_error * sigmoid_derivative(hidden_layer)

 # обновление весов
    weights_hidden_output += hidden_layer.T.dot(output_delta) * 0.198
    weights_input_hidden += input_layer.T.dot(hidden_delta) * 0.74

print("Результаты после обучения:")
print(output_layer)
#код теста
def test_neural_netwok():
    nn = NeuralNetwork(input_size=3, hidden_sizes=[5, 7,], output_size=2)

    test_inputs = [
        np.array([0.1, 0.2, 0.3]),
        np.array([0.5, 0.5, 0.5]),
        np.array([1.0, 0.0, 0.0])
    ]

    for x in test_inputs:
        out = nn.forward(x)

        assert out.shape[0] == 2, f"ошибка: неверный размер выхода {out.shape[0]}"

        assert np.all(out >= 0) and np.all(out <= 1), f"ошибка:выход за пределами [0.1] {out}"

    print(f"все тесты ройдены")

    if __name__ == "__main__":
        test_neural_netwok()

mnist = MNIST('.')
x_train, y_train =
mnist.load_training()
x_test, y_test = mnist.load_testing()

x_train = np.array(x_train) / 255.0
x_test = np.array(x_test) / 255.0
y_train = np.array(y_train)
y_test = np.array(y_test)

W1 = np.random.randn(784, 23) * 0.01
b1 = np.zeros((23,))

W2 = np.random.randn(23, 10) * 0.01
b2 = np.zeros((10,))
     #функцыя активации
def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def coftmax(x):
    exp = np.exp(x - x.max())
    return exp / exp.sum()

def forward(x):
    z1 = x @ W1 + b1
    a1 = sigmoid(z1)

    z2 = a1 @ W2 + b2
    a2 = softmax(z2)

    return a1, a2

lr = 0.01

def train_step(x, y):
    global W1, b1, W2, b2
#прямой проход
a1, a2 = forward(x)
# one-hot для правильного ответа
y_vec = np.zeros(10)
y_vec[y] = 1
#градиенты выходного слоя
dz2 = a2 - y_vec
dW2 = np.outer(a1, dz2)
db2 = dz2

dz1 = (W2 @ dz2) * a1 * (1 - a1)
dW1 = np.outer(x, dz1)
db1 = dz1
#обновление весов
W2 -= lr * dW2
b2 -= lr * db2
W1 -= lr * dW1
b1 -= lr * db1

for i in range(10000):
    idx = np.random.randint(0,
len(x_train))
    x = x_train[idx]
    y = y_train[idx]

    train_step(x, y)

    if i % 1000 == 0:
        print("step:", i)

correct = 0
for i in range(1000):
    x = x_test[i]
    y = y_test[i]

    _, out = forward(x)
    pred = np.argmax(out)

    if pred == y:
        correct += 1
print("Accuracy:", correct / 1000)
