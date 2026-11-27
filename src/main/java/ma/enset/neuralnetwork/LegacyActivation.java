package ma.enset.neuralnetwork;

/** Contract of an existing scalar activation library. */
public interface LegacyActivation {
    double evaluateAt(double x);
    double slopeAt(double x);
}
