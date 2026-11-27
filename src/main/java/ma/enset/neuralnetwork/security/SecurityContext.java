package ma.enset.neuralnetwork.security;

import java.util.Objects;
import java.util.function.Supplier;

/** In-process role context. Callers at the integration boundary must establish the role. */
public final class SecurityContext {
    private static final ThreadLocal<Role> CURRENT = new ThreadLocal<>();

    private SecurityContext() { }

    public static Role currentRole() {
        Role current = CURRENT.get();
        return current == null ? Role.ANONYMOUS : current;
    }

    public static <T> T callAs(Role role, Supplier<T> action) {
        Role previous = CURRENT.get();
        CURRENT.set(Objects.requireNonNull(role));
        try {
            return action.get();
        } finally {
            if (previous == null) CURRENT.remove();
            else CURRENT.set(previous);
        }
    }

    public static void runAs(Role role, Runnable action) {
        callAs(role, () -> {
            action.run();
            return null;
        });
    }
}
