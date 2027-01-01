import java.util.function.DoubleBinaryOperator;

public class RungeKuttaMathLibrary {
    public static double rk3Step(DoubleBinaryOperator f, double x, double y, double h) {
        double k1 = h * f.applyAsDouble(x, y);
        double k2 = h * f.applyAsDouble(x + 0.5 * h, y + 0.5 * k1);
        double k3 = h * f.applyAsDouble(x + h, y - k1 + 2.0 * k2);
        return y + (k1 + 4.0 * k2 + k3) / 6.0;
    }

    public static double rk4Step(DoubleBinaryOperator f, double x, double y, double h) {
        double k1 = f.applyAsDouble(x, y);
        double k2 = f.applyAsDouble(x + 0.5 * h, y + 0.5 * h * k1);
        double k3 = f.applyAsDouble(x + 0.5 * h, y + 0.5 * h * k2);
        double k4 = f.applyAsDouble(x + h, y + h * k3);
        return y + (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
    }

    public static double solve(DoubleBinaryOperator f, double x0, double y0, double xEnd, double h, boolean useRk4) {
        int n = Math.max(1, (int) Math.ceil((xEnd - x0) / h - 1e-12));
        double x = x0, y = y0;
        for (int i = 0; i < n; i++) {
            double hc = Math.min(h, xEnd - x);
            y = useRk4 ? rk4Step(f, x, y, hc) : rk3Step(f, x, y, hc);
            x += hc;
        }
        return y;
    }

    public static void main(String[] args) {
        double yPoly = solve((x, y) -> -2 * x * x * x + 12 * x * x - 20 * x + 8.5, 0.0, 1.0, 1.0, 0.5, false);
        double exactPoly = -0.5 + 4.0 - 10.0 + 8.5 + 1.0;
        double yExp = solve((x, y) -> -1.5 * y, 0.0, 1.0, 2.0, 0.1, true);
        if (Math.abs(yPoly - exactPoly) > 1e-12 || Math.abs(yExp - Math.exp(-3.0)) > 1e-6) {
            throw new AssertionError("RK verification failed");
        }
        System.out.printf("[PASS] Java Runge-Kutta Math Library | RK3 PolyErr=%.2e, RK4 ExpErr=%.2e%n",
                Math.abs(yPoly - exactPoly), Math.abs(yExp - Math.exp(-3.0)));
    }
}
