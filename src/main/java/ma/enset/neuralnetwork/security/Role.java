package ma.enset.neuralnetwork.security;

public enum Role {
    ANONYMOUS, VIEWER, TRAINER;

    public boolean permits(Role required) {
        return this == TRAINER || this == required || required == ANONYMOUS;
    }
}
