package ma.enset.neuralnetwork;

import java.util.List;
import java.util.Random;

public final class HiddenLayer extends DenseLayer {
    HiddenLayer(List<Neuron> sources, int size, ActivationFunction activation, Random random) {
        super(sources, size, activation, random);
    }

    @Override
    public Kind kind() { return Kind.HIDDEN; }
}
