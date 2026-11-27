package ma.enset.neuralnetwork;

@FunctionalInterface
public interface NetworkObserver {
    void onStateChanged(StateChange change);
}
