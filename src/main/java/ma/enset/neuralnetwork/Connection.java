package ma.enset.neuralnetwork;

import java.util.Objects;

public final class Connection {
    private final Neuron source;
    private final Neuron destination;
    private double weight;

    Connection(Neuron source, Neuron destination, double weight) {
        this.source = Objects.requireNonNull(source);
        this.destination = Objects.requireNonNull(destination);
        setWeight(weight);
    }

    public Neuron source() { return source; }
    public Neuron destination() { return destination; }
    public double weight() { return weight; }

    void setWeight(double weight) {
        if (!Double.isFinite(weight) || weight < 0 || weight > 1) {
            throw new IllegalArgumentException("Le poids doit appartenir à [0, 1].");
        }
        this.weight = weight;
    }
}
