package ma.enset.neuralnetwork;

import java.util.Optional;

public record StateChange(NetworkStatus previous, NetworkStatus current, Optional<TrainingResult> result) { }
