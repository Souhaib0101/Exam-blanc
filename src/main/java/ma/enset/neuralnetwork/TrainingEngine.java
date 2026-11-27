package ma.enset.neuralnetwork;

import java.util.ArrayList;
import java.util.List;

final class TrainingEngine {
    private TrainingEngine() { }

    static LayerPass[] forward(List<Layer> layers, double[] input) {
        LayerPass[] passes = new LayerPass[layers.size()];
        double[] current = input;
        for (int i = 0; i < passes.length; i++) {
            passes[i] = layers.get(i).forward(current);
            current = passes[i].outputs();
        }
        return passes;
    }

    static TrainingResult run(List<Layer> layers, TrainingSet set) {
        double initialLoss = loss(layers, set);
        for (int epoch = 0; epoch < set.epochs(); epoch++) {
            for (int row = 0; row < set.inputs().length; row++) {
                LayerPass[] passes = forward(layers, set.inputs()[row]);
                double[][] deltas = deltas(layers, passes, set.targets()[row]);
                update(layers, passes, deltas, set.rate());
            }
        }
        return new TrainingResult(set.epochs(), initialLoss, loss(layers, set));
    }

    private static double loss(List<Layer> layers, TrainingSet set) {
        double error = 0;
        for (int row = 0; row < set.inputs().length; row++) {
            double[] output = forward(layers, set.inputs()[row])[layers.size() - 1].outputs();
            for (int k = 0; k < output.length; k++) {
                double difference = output[k] - set.targets()[row][k];
                error += difference * difference / output.length / set.inputs().length;
            }
        }
        return Numerics.finite(error);
    }

    private static double[][] deltas(List<Layer> layers, LayerPass[] passes, double[] target) {
        int last = layers.size() - 1;
        double[][] deltas = new double[layers.size()][];
        double[] gradient = new double[target.length];
        for (int k = 0; k < gradient.length; k++) {
            gradient[k] = (2.0 / gradient.length) * (passes[last].outputs()[k] - target[k]);
        }
        // Compute all deltas with the same, pre-update weights.
        for (int i = last; i > 0; i--) {
            Layer layer = layers.get(i);
            double[] scalarGradient = layer.backwardTransform(passes[i], gradient);
            deltas[i] = new double[layer.neurons().size()];
            gradient = new double[layers.get(i - 1).neurons().size()];
            for (Neuron neuron : layer.neurons()) {
                int k = neuron.index();
                double slope = neuron.activation().derivative(passes[i].sums()[k]);
                double delta = Numerics.finite(scalarGradient[k] * slope);
                deltas[i][k] = delta;
                for (Connection in : neuron.incoming()) {
                    gradient[in.source().index()] += delta * in.weight();
                }
            }
        }
        return deltas;
    }

    private static void update(List<Layer> layers, LayerPass[] passes, double[][] deltas, double rate) {
        for (int i = 1; i < layers.size(); i++) {
            for (Neuron neuron : layers.get(i).neurons()) {
                double step = Numerics.finite(rate * deltas[i][neuron.index()]);
                neuron.setBias(Numerics.finite(neuron.bias() - step));
                for (Connection in : neuron.incoming()) {
                    double value = passes[i - 1].outputs()[in.source().index()];
                    double updated = Numerics.finite(in.weight() - step * value);
                    in.setWeight(Math.max(0.0, Math.min(1.0, updated)));
                }
            }
        }
    }

    static Runnable snapshot(List<Layer> layers) {
        List<Runnable> restores = new ArrayList<>();
        for (Layer layer : layers) {
            for (Neuron neuron : layer.neurons()) {
                double bias = neuron.bias();
                restores.add(() -> neuron.setBias(bias));
                for (Connection connection : neuron.incoming()) {
                    double weight = connection.weight();
                    restores.add(() -> connection.setWeight(weight));
                }
            }
        }
        return () -> restores.forEach(Runnable::run);
    }
}
