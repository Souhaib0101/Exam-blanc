package ma.enset.neuralnetwork;

import java.util.List;

public interface Layer {
    enum Kind { INPUT, HIDDEN, OUTPUT }

    Kind kind();
    List<Neuron> neurons();
    LayerPass forward(double[] previous);

    /** Converts the output gradient to a gradient on the scalar activations. */
    default double[] backwardTransform(LayerPass pass, double[] outputGradient) {
        return outputGradient;
    }
}
