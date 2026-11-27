package ma.enset.neuralnetwork;

record TrainingSet(double[][] inputs, double[][] targets, int epochs, double rate) {
    static TrainingSet checked(double[][] inputs, double[][] targets, int epochs, double rate,
                               int inputSize, int outputSize) {
        if (inputs == null || targets == null || inputs.length == 0 || inputs.length != targets.length) {
            throw new IllegalArgumentException("Il faut autant d'entrées que de cibles et au moins un exemple.");
        }
        if (epochs <= 0 || !Double.isFinite(rate) || rate <= 0) {
            throw new IllegalArgumentException("Le nombre d'époques et le taux doivent être positifs et finis.");
        }
        double[][] checkedInputs = new double[inputs.length][];
        double[][] checkedTargets = new double[targets.length][];
        for (int i = 0; i < inputs.length; i++) {
            checkedInputs[i] = Numerics.copyVector(inputs[i], inputSize, "Entrée " + i);
            checkedTargets[i] = Numerics.copyVector(targets[i], outputSize, "Cible " + i);
        }
        return new TrainingSet(checkedInputs, checkedTargets, epochs, rate);
    }
}
