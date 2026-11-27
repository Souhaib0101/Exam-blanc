package ma.enset.neuralnetwork;

final class Numerics {
    private Numerics() { }

    static double finite(double value) {
        if (!Double.isFinite(value)) throw new ArithmeticException("Résultat numérique non fini.");
        return value;
    }

    static double[] copyVector(double[] values, int size, String label) {
        if (values == null || values.length != size) {
            throw new IllegalArgumentException(label + " : " + size + " valeurs attendues.");
        }
        double[] copy = values.clone();
        for (double value : copy) {
            if (!Double.isFinite(value)) throw new IllegalArgumentException(label + " : valeur non finie.");
        }
        return copy;
    }
}
