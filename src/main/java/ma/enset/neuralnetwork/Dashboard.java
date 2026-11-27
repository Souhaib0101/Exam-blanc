package ma.enset.neuralnetwork;

import java.util.ArrayList;
import java.util.List;
import java.util.Optional;

public final class Dashboard implements NetworkObserver {
    private final List<StateChange> history = new ArrayList<>();
    private TrainingResult latestTraining;

    @Override
    public void onStateChanged(StateChange change) {
        history.add(change);
        change.result().ifPresent(result -> latestTraining = result);
    }

    public List<StateChange> history() { return List.copyOf(history); }

    public Optional<TrainingResult> latestTraining() { return Optional.ofNullable(latestTraining); }
}
