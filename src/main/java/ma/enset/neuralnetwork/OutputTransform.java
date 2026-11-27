package ma.enset.neuralnetwork;

import java.util.Arrays;

public enum OutputTransform {
    IDENTITY {
        @Override
        double[] apply(double[] scores) { return scores; }

        @Override
        double[] backward(double[] output, double[] gradient) { return gradient; }
    },
    SOFTMAX {
        @Override
        double[] apply(double[] scores) {
            double max = Arrays.stream(scores).max().orElseThrow();
            double[] probabilities = new double[scores.length];
            double sum = 0.0;
            for (int i = 0; i < scores.length; i++) {
                probabilities[i] = Math.exp(scores[i] - max);
                sum += probabilities[i];
            }
            for (int i = 0; i < probabilities.length; i++) probabilities[i] /= sum;
            return probabilities;
        }

        @Override
        double[] backward(double[] output, double[] gradient) {
            double dot = 0.0;
            for (int i = 0; i < output.length; i++) dot += gradient[i] * output[i];
            double[] result = new double[output.length];
            for (int i = 0; i < output.length; i++) result[i] = output[i] * (gradient[i] - dot);
            return result;
        }
    };

    abstract double[] apply(double[] scores);
    abstract double[] backward(double[] output, double[] gradient);
}
