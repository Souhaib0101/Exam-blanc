package ma.enset.neuralnetwork;

import ma.enset.neuralnetwork.security.Role;
import ma.enset.neuralnetwork.security.SecurityContext;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.logging.Handler;
import java.util.logging.Level;
import java.util.logging.LogRecord;
import java.util.logging.Logger;

import static ma.enset.neuralnetwork.Activations.IDENTITY;
import static ma.enset.neuralnetwork.Activations.SIGMOID;

/** Vérifications du sujet, exécutées par Maven sans bibliothèque de test. */
public final class Verification {
    private Verification() { }

    public static void main(String[] args) {
        topology();
        activations();
        trainingAndStates();
        decorators();
        security();
        logging();
        System.out.println("6 scénarios de vérification réussis.");
    }

    private static void topology() {
        NeuralNetwork network = NeuralNetwork.builder(3).hidden(5, SIGMOID).output(2, IDENTITY).build();
        List<Layer> layers = SecurityContext.callAs(Role.TRAINER, network::layers);
        check(layers.stream().map(layer -> layer.neurons().size()).toList().equals(List.of(3, 5, 2)), "Topologie 3-5-2");
        int count = 0;
        for (int i = 1; i < layers.size(); i++) {
            List<Neuron> sources = layers.get(i - 1).neurons();
            for (Neuron neuron : layers.get(i).neurons()) {
                check(neuron.incoming().stream().map(Connection::source).toList().equals(sources), "Sources des connexions");
                for (Connection connection : neuron.incoming()) {
                    check(connection.destination() == neuron && connection.weight() >= 0 && connection.weight() <= 1,
                            "Destination et poids de la connexion");
                    count++;
                }
            }
        }
        check(count == 25, "Nombre de connexions");
    }

    private static void activations() {
        near(0.5, SIGMOID.apply(0), "Sigmoïde");
        double expected = Math.tanh(0.5);
        SecurityContext.runAs(Role.TRAINER, () -> {
            NeuralNetwork network = NeuralNetwork.builder(1).output(2, IDENTITY).build();
            network.setActivation(1, 0, new LegacyActivationAdapter(new LegacyTanh()));
            network.layers().get(1).neurons().forEach(n -> n.incoming().get(0).setWeight(0.5));
            network.fit(new double[][]{{1}}, new double[][]{{expected, 0.5}}, 1, 0.1);
            double[] output = network.predict(new double[]{1});
            near(expected, output[0], "Tanh adaptée");
            near(0.5, output[1], "Identité conservée sur le second neurone");
        });
        double[] probabilities = OutputTransform.SOFTMAX.apply(new double[]{1000, 1001, 999});
        near(1, Arrays.stream(probabilities).sum(), "Normalisation Softmax");
        check(probabilities[1] > probabilities[0] && probabilities[0] > probabilities[2], "Ordre Softmax");
    }

    private static void trainingAndStates() {
        SecurityContext.runAs(Role.TRAINER, () -> {
            NeuralNetwork network = NeuralNetwork.builder(1).output(1, IDENTITY).build();
            Dashboard dashboard = new Dashboard();
            Neuron neuron = network.layers().get(1).neurons().get(0);
            Connection link = neuron.incoming().get(0);
            link.setWeight(0.25);
            neuron.setBias(0.2);
            double[][] inputs = {{2}};
            double[][] targets = {{1}};
            check(network.status() == NetworkStatus.CONSTRUCTION, "État initial");
            expect(IllegalStateException.class, () -> network.predict(inputs[0]));
            network.addObserver(dashboard);
            network.addObserver(change -> {
                if (change.current() == NetworkStatus.TRAINING) {
                    expect(IllegalStateException.class, () -> network.predict(inputs[0]));
                }
            });
            expect(IllegalArgumentException.class, () -> network.fit(new double[][]{{2, 3}}, targets, 1, 0.1));
            check(dashboard.history().isEmpty(), "Aucune transition avec une entrée invalide");
            TrainingResult result = network.fit(inputs, targets, 1, 0.1);
            check(dashboard.history().stream().map(StateChange::current).toList()
                    .equals(List.of(NetworkStatus.TRAINING, NetworkStatus.TRAINED)), "Ordre des notifications");
            check(dashboard.latestTraining().orElseThrow().equals(result), "Statistiques du tableau de bord");
            near(0.09, result.initialLoss(), "MSE initiale");
            near(0.37, link.weight(), "Poids après un pas");
            near(0.26, neuron.bias(), "Biais après un pas");
            near(1, network.predict(inputs[0])[0], "Prédiction entraînée");

            expect(ArithmeticException.class, () -> network.train(inputs, new double[][]{{1.3}}, 1, Double.MAX_VALUE));
            check(network.status() == NetworkStatus.TRAINED, "État restauré après échec");
            near(0.37, link.weight(), "Poids restauré");
            near(0.26, neuron.bias(), "Biais restauré");
            network.train(inputs, new double[][]{{100}}, 1, 0.5);
            near(1, link.weight(), "Borne supérieure du poids");
        });
    }

    private static void decorators() {
        SecurityContext.runAs(Role.TRAINER, () -> {
            NeuralNetwork network = trainedNetwork();
            double[] input = {1};
            double expected = network.predict(input)[0];
            Layer original = network.layers().get(0);
            AtomicInteger calls = new AtomicInteger();
            network.decorateLayer(0, CheckedLayer::new);
            expect(ArithmeticException.class, () -> network.layers().get(0).forward(new double[]{Double.NaN}));
            network.decorateLayer(0, layer -> new TimedLayer(layer, duration -> calls.incrementAndGet()));
            near(expected, network.predict(input)[0], "Prédiction avec deux décorateurs");
            check(calls.get() == 1, "Passage chronométré");
            network.undecorateLayer(0);
            network.undecorateLayer(0);
            check(network.layers().get(0) == original, "Retrait des décorateurs");
        });
    }

    private static void security() {
        NeuralNetwork network = SecurityContext.callAs(Role.TRAINER, Verification::trainedNetwork);
        expect(SecurityException.class, () -> network.predict(new double[]{1}));
        SecurityContext.runAs(Role.VIEWER, () -> {
            check(network.predict(new double[]{1}).length == 1, "Prédiction autorisée au lecteur");
            expect(SecurityException.class, () -> network.fit(new double[][]{{1}}, new double[][]{{1}}, 1, 0.1));
        });
        check(SecurityContext.currentRole() == Role.ANONYMOUS, "Rôle d'origine restauré");
    }

    private static void logging() {
        Logger logger = Logger.getLogger("ma.enset.neuralnetwork.audit");
        Level previousLevel = logger.getLevel();
        boolean previousParents = logger.getUseParentHandlers();
        List<String> messages = new ArrayList<>();
        Handler handler = new Handler() {
            @Override public void publish(LogRecord record) { messages.add(record.getMessage()); }
            @Override public void flush() { }
            @Override public void close() { }
        };
        logger.addHandler(handler);
        logger.setLevel(Level.FINE);
        logger.setUseParentHandlers(false);
        try {
            NeuralNetwork network = NeuralNetwork.builder(1).output(1, IDENTITY).build();
            expect(SecurityException.class, () -> network.predict(new double[]{0.123456}));
            SecurityContext.runAs(Role.TRAINER, () -> network.decorateLayer(0, CheckedLayer::new));
            check(messages.stream().anyMatch(m -> m.startsWith("ECHEC NeuralNetwork.predict(")), "Refus journalisé");
            check(messages.stream().anyMatch(m -> m.startsWith("SORTIE NeuralNetwork.ensureEditable(")), "Méthode privée journalisée");
            check(messages.stream().noneMatch(m -> m.contains("0.123456")), "Arguments absents du journal");
        } finally {
            logger.removeHandler(handler);
            logger.setLevel(previousLevel);
            logger.setUseParentHandlers(previousParents);
        }
    }

    private static NeuralNetwork trainedNetwork() {
        NeuralNetwork network = NeuralNetwork.builder(1).output(1, IDENTITY).build();
        network.fit(new double[][]{{1}}, new double[][]{{1}}, 1, 0.1);
        return network;
    }

    private static void check(boolean condition, String label) {
        if (!condition) throw new AssertionError(label);
    }

    private static void near(double expected, double actual, String label) {
        check(Math.abs(expected - actual) <= 1e-12, label + " : attendu " + expected + ", obtenu " + actual);
    }

    private static void expect(Class<? extends RuntimeException> type, Runnable action) {
        try {
            action.run();
        } catch (RuntimeException failure) {
            if (type.isInstance(failure)) return;
            throw new AssertionError("Exception attendue : " + type.getSimpleName(), failure);
        }
        throw new AssertionError("Exception attendue : " + type.getSimpleName());
    }
}
