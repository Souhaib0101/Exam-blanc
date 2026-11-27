package ma.enset.neuralnetwork;

public final class LegacyTanh implements LegacyActivation {
    @Override
    public double evaluateAt(double x) {
        return Math.tanh(x);
    }

    @Override
    public double slopeAt(double x) {
        double value = evaluateAt(x);
        return 1.0 - value * value;
    }
}
