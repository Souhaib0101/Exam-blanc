package ma.enset.neuralnetwork;

import java.util.Objects;

public final class LegacyActivationAdapter implements ActivationFunction {
    private final LegacyActivation legacy;

    public LegacyActivationAdapter(LegacyActivation legacy) {
        this.legacy = Objects.requireNonNull(legacy);
    }

    @Override
    public double apply(double sum) {
        return legacy.evaluateAt(sum);
    }

    @Override
    public double derivative(double sum) {
        return legacy.slopeAt(sum);
    }
}
