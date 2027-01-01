public class BackpropagationMathLibrary {
    public static double sigmoid(double z) {
        double zc = Math.max(-500.0, Math.min(500.0, z));
        return 1.0 / (1.0 + Math.exp(-zc));
    }

    public static double trainXorBpnn(int epochs, double lr) {
        double[][] X = {{0, 0}, {0, 1}, {1, 0}, {1, 1}};
        double[] Y = {0, 1, 1, 0};
        double[][] W1 = {{0.4, -0.5}, {0.3, 0.6}};
        double[] b1 = {0.1, -0.1};
        double[] W2 = {0.5, -0.4};
        double b2 = 0.0;
        double loss = 0.0;

        for (int ep = 0; ep < epochs; ep++) {
            loss = 0.0;
            for (int i = 0; i < X.length; i++) {
                double x0 = X[i][0], x1 = X[i][1];
                double h0 = sigmoid(x0 * W1[0][0] + x1 * W1[1][0] + b1[0]);
                double h1 = sigmoid(x0 * W1[0][1] + x1 * W1[1][1] + b1[1]);
                double out = sigmoid(h0 * W2[0] + h1 * W2[1] + b2);

                double err = out - Y[i];
                loss += err * err;
                double dOut = err * out * (1.0 - out);
                double dh0 = dOut * W2[0] * h0 * (1.0 - h0);
                double dh1 = dOut * W2[1] * h1 * (1.0 - h1);

                W2[0] -= lr * dOut * h0; W2[1] -= lr * dOut * h1; b2 -= lr * dOut;
                W1[0][0] -= lr * dh0 * x0; W1[1][0] -= lr * dh0 * x1; b1[0] -= lr * dh0;
                W1[0][1] -= lr * dh1 * x0; W1[1][1] -= lr * dh1 * x1; b1[1] -= lr * dh1;
            }
            loss /= X.length;
        }
        return loss;
    }

    public static void main(String[] args) {
        double mse = trainXorBpnn(5000, 0.6);
        if (mse > 0.01) throw new AssertionError("XOR BPNN did not converge");
        System.out.printf("[PASS] Java Backpropagation Math Library | XOR MSE=%.6f%n", mse);
    }
}
