package ma.enset.neuralnetwork;

public final class CheckedLayer extends LayerDecorator {
    public CheckedLayer(Layer delegate) {
        super(delegate);
    }

    @Override
    public LayerPass forward(double[] previous) {
        for (double value : previous) Numerics.finite(value);
        LayerPass pass = super.forward(previous);
        for (double value : pass.outputs()) Numerics.finite(value);
        return pass;
    }
}
