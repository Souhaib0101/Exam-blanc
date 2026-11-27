package ma.enset.neuralnetwork;

public enum Activations implements ActivationFunction {
    IDENTITY {
        public double apply(double sum) { return sum; }
        public double derivative(double sum) { return 1.0; }
    },
    SIGMOID {
        public double apply(double sum) {
            // Equivalent forms keep the exponent nonpositive.
            if (sum >= 0) return 1.0 / (1.0 + Math.exp(-sum));
            double exp = Math.exp(sum);
            return exp / (1.0 + exp);
        }

        public double derivative(double sum) {
            double exp = Math.exp(-Math.abs(sum));
            double denom = 1.0 + exp;
            return exp / (denom * denom);
        }
    }
}
