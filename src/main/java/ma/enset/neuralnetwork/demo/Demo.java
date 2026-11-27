package ma.enset.neuralnetwork.demo;

import ma.enset.neuralnetwork.Activations;
import ma.enset.neuralnetwork.CheckedLayer;
import ma.enset.neuralnetwork.Dashboard;
import ma.enset.neuralnetwork.LegacyActivationAdapter;
import ma.enset.neuralnetwork.LegacyTanh;
import ma.enset.neuralnetwork.NeuralNetwork;
import ma.enset.neuralnetwork.OutputTransform;
import ma.enset.neuralnetwork.TimedLayer;
import ma.enset.neuralnetwork.TrainingResult;
import ma.enset.neuralnetwork.security.Role;
import ma.enset.neuralnetwork.security.SecurityContext;

import java.util.Arrays;
import java.util.Locale;
import java.util.concurrent.atomic.LongAdder;

public final class Demo {
    private Demo() { }

    public static void main(String[] args) {
        NeuralNetwork network = NeuralNetwork.builder(3)
                .hidden(5, Activations.SIGMOID)
                .output(2, Activations.IDENTITY, OutputTransform.SOFTMAX)
                .seed(42)
                .build();

        Dashboard dashboard = new Dashboard();
        LongAdder measuredPasses = new LongAdder();
        double[][] inputs = {{2, 0, 0}, {0, 2, 0}, {1.5, -0.5, 1}, {-0.5, 1.5, 1}};
        double[][] targets = {{1, 0}, {0, 1}, {1, 0}, {0, 1}};
        System.out.println("État initial : " + network.status());

        TrainingResult result = SecurityContext.callAs(Role.TRAINER, () -> {
            network.addObserver(dashboard);
            network.setActivation(1, 0, new LegacyActivationAdapter(new LegacyTanh()));
            network.decorateLayer(1, CheckedLayer::new);
            network.decorateLayer(1, layer -> new TimedLayer(layer, elapsed -> measuredPasses.increment()));
            return network.fit(inputs, targets, 500, 0.35);
        });

        dashboard.history().forEach(event -> System.out.printf("%s → %s%n", event.previous(), event.current()));
        System.out.printf(Locale.ROOT, "MSE (%d époques) : %.6f → %.6f%n",
                result.epochs(), result.initialLoss(), result.finalLoss());

        SecurityContext.runAs(Role.VIEWER, () -> {
            for (double[] example : new double[][]{{1.7, 0.1, 0.3}, {0.1, 1.7, 0.3}}) {
                double[] scores = network.predict(example);
                System.out.printf(Locale.ROOT, "%s → [%.6f, %.6f], classe %d%n",
                        Arrays.toString(example), scores[0], scores[1], scores[0] >= scores[1] ? 0 : 1);
            }
        });
        System.out.println("Passages mesurés par le décorateur : " + measuredPasses.sum());
    }
}
