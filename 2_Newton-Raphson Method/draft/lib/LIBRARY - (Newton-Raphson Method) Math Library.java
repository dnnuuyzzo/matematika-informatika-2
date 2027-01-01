import java.util.function.DoubleUnaryOperator;

public class NewtonRaphsonMathLibrary {
    public static double[] numericDerivative1D(DoubleUnaryOperator fn, double x, double h) {
        double fp = fn.applyAsDouble(x + h);
        double fm = fn.applyAsDouble(x);
        double fnm = fn.applyAsDouble(x - h);
        return new double[]{(fp - fnm) / (2.0 * h), (fp - 2.0 * fm + fnm) / (h * h)};
    }

    public static double newtonRaphsonRoot(DoubleUnaryOperator fn, DoubleUnaryOperator dfn, double x0, int maxIter, double tol) {
        double x = x0;
        for (int i = 0; i < maxIter; i++) {
            double fx = fn.applyAsDouble(x);
            double dfx = (dfn != null) ? dfn.applyAsDouble(x) : numericDerivative1D(fn, x, 1e-5)[0];
            if (Math.abs(dfx) < 1e-12) break;
            double xNew = x - fx / dfx;
            boolean done = Math.abs(xNew - x) < tol;
            x = xNew;
            if (done) break;
        }
        return x;
    }

    public static double annuityMonthlyRate(double principal, double payment, int months) {
        return newtonRaphsonRoot(
            r -> principal * r - payment * (1.0 - Math.pow(1.0 + r, -months)),
            r -> principal - payment * months * Math.pow(1.0 + r, -months - 1),
            0.01, 50, 1e-10
        );
    }

    public static void main(String[] args) {
        double sqrt2 = newtonRaphsonRoot(x -> x * x - 2.0, x -> 2.0 * x, 1.5, 50, 1e-10);
        if (Math.abs(sqrt2 - Math.sqrt(2.0)) > 1e-9) throw new AssertionError("sqrt(2) failed");
        double r = annuityMonthlyRate(10000.0, 900.0, 12);
        if (!(r > 0.01 && r < 0.02)) throw new AssertionError("Annuity rate out of range");
        System.out.printf("[PASS] Java Newton-Raphson Math Library | sqrt(2)=%.8f, rate=%.6f%n", sqrt2, r);
    }
}
