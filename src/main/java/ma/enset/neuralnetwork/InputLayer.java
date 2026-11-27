package ma.enset.neuralnetwork;

import java.util.List;
import java.util.stream.IntStream;

public final class InputLayer implements Layer {
    private final List<Neuron> neurons;

    InputLayer(int size) {
        neurons = IntStream.range(0, size)
                .mapToObj(i -> new Neuron(i, Activations.IDENTITY)).toList();
    }

    @Override
    public Kind kind() { return Kind.INPUT; }

    @Override
    public List<Neuron> neurons() { return neurons; }

    @Override
    public LayerPass forward(double[] input) {
        double[] values = input.clone();
        return new LayerPass(values, values);
    }
}
