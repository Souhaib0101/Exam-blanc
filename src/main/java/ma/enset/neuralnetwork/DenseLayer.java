package ma.enset.neuralnetwork;

import java.util.ArrayList;
import java.util.List;
import java.util.Random;

abstract class DenseLayer implements Layer {
    private final List<Neuron> neurons;

    DenseLayer(List<Neuron> sources, int size, ActivationFunction activation, Random random) {
        List<Neuron> layer = new ArrayList<>(size);
        for (int i = 0; i < size; i++) {
            Neuron neuron = new Neuron(i, activation);
            for (Neuron source : sources) {
                neuron.connectFrom(source, random.nextDouble() / sources.size());
            }
            layer.add(neuron);
        }
        neurons = List.copyOf(layer);
    }

    @Override
    public List<Neuron> neurons() { return neurons; }

    @Override
    public LayerPass forward(double[] previous) {
        double[] sums = new double[neurons.size()];
        double[] values = new double[neurons.size()];
        for (Neuron neuron : neurons) {
            int i = neuron.index();
            sums[i] = Numerics.finite(neuron.weightedSum(previous));
            values[i] = Numerics.finite(neuron.activation().apply(sums[i]));
        }
        return new LayerPass(sums, values);
    }
}
