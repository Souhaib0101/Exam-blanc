package ma.enset.neuralnetwork;

/** Temporary values of a single propagation, not stored on the network. */
public record LayerPass(double[] sums, double[] outputs) { }
