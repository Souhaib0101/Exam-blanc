package ma.enset.neuralnetwork;

import java.util.Objects;
import java.util.function.LongConsumer;

public final class TimedLayer extends LayerDecorator {
    private final LongConsumer nanoseconds;

    public TimedLayer(Layer delegate, LongConsumer nanoseconds) {
        super(delegate);
        this.nanoseconds = Objects.requireNonNull(nanoseconds);
    }

    @Override
    public LayerPass forward(double[] previous) {
        long start = System.nanoTime();
        LayerPass pass = super.forward(previous);
        nanoseconds.accept(System.nanoTime() - start);
        return pass;
    }
}
