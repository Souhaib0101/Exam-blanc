package ma.enset.neuralnetwork;

/** Mean squared error over the same training dataset, before and after learning. */
public record TrainingResult(int epochs, double initialLoss, double finalLoss) { }
