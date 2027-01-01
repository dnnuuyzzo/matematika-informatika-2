import java.util.function.DoubleUnaryOperator;

public class DefiniteIntegralMathLibrary {
    public static double[] antiderivativePoly(double[] coeffs) {
        double[] res = new double[coeffs.length + 1];
        for (int i = 0; i < coeffs.length; i++) res[i + 1] = coeffs[i] / (i + 1.0);
        return res;
    }

    public static double evalPoly(double[] coeffs, double x) {
        double acc = 0.0;
        for (int i = coeffs.length - 1; i >= 0; i--) acc = acc * x + coeffs[i];
        return acc;
    }

    public static double definiteIntegralPoly(double[] coeffs, double a, double b) {
        double[] anti = antiderivativePoly(coeffs);
        return evalPoly(anti, b) - evalPoly(anti, a);
    }

    public static double simpson(DoubleUnaryOperator f, double a, double b, int n) {
        int p = Math.max(2, n % 2 == 1 ? n + 1 : n);
        double dx = (b - a) / p;
        double sum = f.applyAsDouble(a) + f.applyAsDouble(b);
        for (int i = 1; i < p; i++) sum += (i % 2 == 1 ? 4.0 : 2.0) * f.applyAsDouble(a + i * dx);
        return sum * dx / 3.0;
    }

    public static double diskVolume(DoubleUnaryOperator f, double a, double b, int n) {
        return Math.PI * simpson(x -> { double v = f.applyAsDouble(x); return v * v; }, a, b, n);
    }

    public static void main(String[] args) {
        double poly = definiteIntegralPoly(new double[]{0, 0, 3}, 0.0, 2.0);
        double vol = diskVolume(x -> x * x, 0.0, 2.0, 1000);
        double exactVol = (32.0 / 5.0) * Math.PI;
        if (Math.abs(poly - 8.0) > 1e-10 || Math.abs(vol - exactVol) > 1e-8) {
            throw new AssertionError("Integral check failed");
        }
        System.out.printf("[PASS] Java Integral Tentu Math Library | poly=%.1f, cakram=%.4f%n", poly, vol);
    }
}
