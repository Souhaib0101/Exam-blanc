package ma.enset.neuralnetwork;

import java.util.List;
import java.util.Objects;
import java.util.Random;

public final class OutputLayer extends DenseLayer {
    private final OutputTransform transform;

    OutputLayer(List<Neuron> sources, int size, ActivationFunction activation,
                OutputTransform transform, Random random) {
        super(sources, size, activation, random);
        this.transform = Objects.requireNonNull(transform);
    }

    @Override
    public Kind kind() { return Kind.OUTPUT; }

    @Override
    public LayerPass forward(double[] previous) {
        LayerPass pass = super.forward(previous);
        return new LayerPass(pass.sums(), transform.apply(pass.outputs()));
    }

    @Override
    public double[] backwardTransform(LayerPass pass, double[] outputGradient) {
        return transform.backward(pass.outputs(), outputGradient);
    }
}
