public class FiniteElementMathLibrary {
    public static double triangleArea(double[] p1, double[] p2, double[] p3) {
        return 0.5 * Math.abs((p2[0] - p1[0]) * (p3[1] - p1[1]) - (p3[0] - p1[0]) * (p2[1] - p1[1]));
    }

    public static double[][] elementStiffness2D(double[] p1, double[] p2, double[] p3, double k) {
        double area = triangleArea(p1, p2, p3);
        double inv2a = 1.0 / (2.0 * area);
        double[] b = {(p2[1] - p3[1]) * inv2a, (p3[1] - p1[1]) * inv2a, (p1[1] - p2[1]) * inv2a};
        double[] c = {(p3[0] - p2[0]) * inv2a, (p1[0] - p3[0]) * inv2a, (p2[0] - p1[0]) * inv2a};
        double[][] ke = new double[3][3];
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 3; j++) ke[i][j] = k * area * (b[i] * b[j] + c[i] * c[j]);
        return ke;
    }

    public static void main(String[] args) {
        double area = triangleArea(new double[]{0, 0}, new double[]{1, 0}, new double[]{0, 1});
        double[][] ke = elementStiffness2D(new double[]{0, 0}, new double[]{1, 0}, new double[]{0, 1}, 1.0);
        if (Math.abs(area - 0.5) > 1e-12 || Math.abs(ke[0][0] - 1.0) > 1e-12) {
            throw new AssertionError("FEM element stiffness mismatch");
        }
        System.out.printf("[PASS] Java Finite Element Method Math Library | area=%.2f, ke00=%.2f%n", area, ke[0][0]);
    }
}
