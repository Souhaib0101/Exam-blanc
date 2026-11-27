package ma.enset.neuralnetwork;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;

public final class Neuron {
    private final int index;
    private final List<Connection> incoming = new ArrayList<>();
    private final List<Connection> incomingView = java.util.Collections.unmodifiableList(incoming);
    private ActivationFunction activation;
    private double bias;

    Neuron(int index, ActivationFunction activation) {
        this.index = index;
        setActivation(activation);
    }

    public int index() { return index; }
    public List<Connection> incoming() { return incomingView; }
    public ActivationFunction activation() { return activation; }
    public double bias() { return bias; }

    void connectFrom(Neuron source, double weight) {
        incoming.add(new Connection(source, this, weight));
    }

    void setActivation(ActivationFunction activation) {
        this.activation = Objects.requireNonNull(activation);
    }

    void setBias(double bias) {
        if (!Double.isFinite(bias)) throw new IllegalArgumentException("Biais non fini.");
        this.bias = bias;
    }

    double weightedSum(double[] previous) {
        double sum = bias;
        for (Connection connection : incoming) {
            sum += previous[connection.source().index()] * connection.weight();
        }
        return sum;
    }
}
