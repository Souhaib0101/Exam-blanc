package ma.enset.neuralnetwork;

import java.util.List;
import java.util.Objects;

/** Wraps a layer without replacing its neurons, topology or backward transform. */
public abstract class LayerDecorator implements Layer {
    private final Layer delegate;

    protected LayerDecorator(Layer delegate) {
        this.delegate = Objects.requireNonNull(delegate);
    }

    public final Layer delegate() { return delegate; }

    @Override
    public final Kind kind() { return delegate.kind(); }

    @Override
    public final List<Neuron> neurons() { return delegate.neurons(); }

    @Override
    public LayerPass forward(double[] previous) { return delegate.forward(previous); }

    @Override
    public final double[] backwardTransform(LayerPass pass, double[] gradient) {
        return delegate.backwardTransform(pass, gradient);
    }
}
