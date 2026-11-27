package ma.enset.neuralnetwork;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Random;

public final class NetworkBuilder {
    private record Spec(int size, ActivationFunction activation) {
        private Spec {
            requirePositive(size);
            Objects.requireNonNull(activation);
        }
    }

    private final int inputSize;
    private final List<Spec> hiddenLayers = new ArrayList<>();
    private Spec output;
    private OutputTransform outputTransform;
    private long seed;

    public NetworkBuilder(int inputSize) {
        requirePositive(inputSize);
        this.inputSize = inputSize;
    }

    public NetworkBuilder hidden(int size, ActivationFunction activation) {
        if (output != null) throw new IllegalStateException("La sortie doit être la dernière couche.");
        hiddenLayers.add(new Spec(size, activation));
        return this;
    }

    public NetworkBuilder output(int size, ActivationFunction activation) {
        return output(size, activation, OutputTransform.IDENTITY);
    }

    public NetworkBuilder output(int size, ActivationFunction activation, OutputTransform transform) {
        if (output != null) throw new IllegalStateException("Une seule couche de sortie est permise.");
        Objects.requireNonNull(transform);
        output = new Spec(size, activation);
        outputTransform = transform;
        return this;
    }

    public NetworkBuilder seed(long seed) {
        this.seed = seed;
        return this;
    }

    public NeuralNetwork build() {
        if (output == null) throw new IllegalStateException("Il manque la couche de sortie.");
        Random random = new Random(seed);
        List<Layer> layers = new ArrayList<>();
        Layer previous = new InputLayer(inputSize);
        layers.add(previous);
        for (Spec spec : hiddenLayers) {
            previous = new HiddenLayer(previous.neurons(), spec.size(), spec.activation(), random);
            layers.add(previous);
        }
        layers.add(new OutputLayer(previous.neurons(), output.size(), output.activation(), outputTransform, random));
        return new NeuralNetwork(layers);
    }

    private static void requirePositive(int size) {
        if (size <= 0) throw new IllegalArgumentException("Une couche doit avoir au moins un neurone.");
    }
}
