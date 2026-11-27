package ma.enset.neuralnetwork;

import ma.enset.neuralnetwork.security.RequiresRole;
import ma.enset.neuralnetwork.security.Role;

import java.util.ArrayList;
import java.util.List;
import java.util.Objects;
import java.util.Optional;
import java.util.function.Function;
import java.util.logging.Logger;

/** A synchronous feed-forward network intended for single-threaded use. */
public final class NeuralNetwork {
    private static final Logger LOGGER = Logger.getLogger(NeuralNetwork.class.getName());
    private final List<Layer> layers;
    private final List<NetworkObserver> observers = new ArrayList<>();
    private NetworkState state = Construction.INSTANCE;
    private boolean notifying;

    NeuralNetwork(List<Layer> layers) { this.layers = new ArrayList<>(layers); }

    public static NetworkBuilder builder(int inputSize) { return new NetworkBuilder(inputSize); }
    public NetworkStatus status() { return state.status(); }

    @RequiresRole(Role.TRAINER)
    public List<Layer> layers() { return List.copyOf(layers); }

    @RequiresRole(Role.TRAINER)
    public void addObserver(NetworkObserver observer) {
        Objects.requireNonNull(observer);
        if (!observers.contains(observer)) observers.add(observer);
    }

    @RequiresRole(Role.TRAINER)
    public void removeObserver(NetworkObserver observer) { observers.remove(observer); }

    @RequiresRole(Role.TRAINER)
    public void setActivation(int layerIndex, int neuronIndex, ActivationFunction activation) {
        ensureEditable();
        if (state != Construction.INSTANCE || layerIndex == 0) {
            throw new IllegalStateException("Les activations des couches denses se règlent en construction.");
        }
        layers.get(layerIndex).neurons().get(neuronIndex).setActivation(activation);
    }

    @RequiresRole(Role.TRAINER)
    public void decorateLayer(int index, Function<Layer, ? extends LayerDecorator> decorator) {
        ensureEditable();
        Layer original = layers.get(index);
        LayerDecorator wrapped = Objects.requireNonNull(decorator.apply(original));
        if (wrapped.delegate() != original) throw new IllegalArgumentException("Le décorateur doit envelopper la couche choisie.");
        layers.set(index, wrapped);
    }

    @RequiresRole(Role.TRAINER)
    public void undecorateLayer(int index) {
        ensureEditable();
        if (layers.get(index) instanceof LayerDecorator wrapper) layers.set(index, wrapper.delegate());
    }

    @RequiresRole(Role.TRAINER)
    public TrainingResult fit(double[][] inputs, double[][] targets, int epochs, double rate) {
        return requestTraining(inputs, targets, epochs, rate);
    }

    @RequiresRole(Role.TRAINER)
    public TrainingResult train(double[][] inputs, double[][] targets, int epochs, double rate) {
        return requestTraining(inputs, targets, epochs, rate);
    }

    @RequiresRole(Role.VIEWER)
    public double[] predict(double[] input) { return state.predict(this, input); }

    private TrainingResult requestTraining(double[][] inputs, double[][] targets, int epochs, double rate) {
        if (notifying) throw new IllegalStateException("Entraînement impossible pendant une notification.");
        return state.fit(this, inputs, targets, epochs, rate);
    }

    private TrainingResult runTraining(double[][] inputs, double[][] targets, int epochs, double rate) {
        TrainingSet dataset = TrainingSet.checked(inputs, targets, epochs, rate, size(0), size(layers.size() - 1));
        NetworkState previous = state;
        Runnable rollback = TrainingEngine.snapshot(layers);
        transition(Training.INSTANCE, Optional.empty());
        TrainingResult result;
        try {
            result = TrainingEngine.run(layers, dataset);
        } catch (RuntimeException failure) {
            rollback.run();
            transition(previous, Optional.empty());
            throw failure;
        }
        transition(Trained.INSTANCE, Optional.of(result));
        return result;
    }

    private void transition(NetworkState next, Optional<TrainingResult> result) {
        StateChange change = new StateChange(state.status(), next.status(), result);
        state = next;
        notifying = true;
        try {
            for (NetworkObserver observer : List.copyOf(observers)) {
                try {
                    observer.onStateChanged(change);
                } catch (RuntimeException failure) {
                    LOGGER.warning(() -> "Échec d'un observateur : " + failure.getClass().getSimpleName());
                }
            }
        } finally {
            notifying = false;
        }
    }

    private int size(int index) { return layers.get(index).neurons().size(); }

    private void ensureEditable() {
        if (notifying || state == Training.INSTANCE) {
            throw new IllegalStateException("Modification impossible pendant l'entraînement ou une notification.");
        }
    }

    private interface NetworkState {
        NetworkStatus status();

        default TrainingResult fit(NeuralNetwork network, double[][] inputs, double[][] targets, int epochs, double rate) {
            return network.runTraining(inputs, targets, epochs, rate);
        }

        default double[] predict(NeuralNetwork network, double[] input) {
            throw new IllegalStateException("La prédiction exige l'état Trained.");
        }
    }

    private enum Construction implements NetworkState {
        INSTANCE;
        public NetworkStatus status() { return NetworkStatus.CONSTRUCTION; }
    }

    private enum Training implements NetworkState {
        INSTANCE;
        public NetworkStatus status() { return NetworkStatus.TRAINING; }

        @Override
        public TrainingResult fit(NeuralNetwork network, double[][] inputs, double[][] targets, int epochs, double rate) {
            throw new IllegalStateException("Un entraînement est déjà en cours.");
        }
    }

    private enum Trained implements NetworkState {
        INSTANCE;
        public NetworkStatus status() { return NetworkStatus.TRAINED; }

        @Override
        public double[] predict(NeuralNetwork network, double[] input) {
            double[] checked = Numerics.copyVector(input, network.size(0), "Entrée");
            LayerPass[] passes = TrainingEngine.forward(network.layers, checked);
            return passes[passes.length - 1].outputs().clone();
        }
    }
}
