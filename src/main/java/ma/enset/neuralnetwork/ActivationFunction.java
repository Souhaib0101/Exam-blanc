package ma.enset.neuralnetwork;

/** Strategy for the scalar activation of a neuron. */
public interface ActivationFunction {
    double apply(double sum);

    /** Derivative evaluated at the weighted sum before activation. */
    double derivative(double sum);
}
