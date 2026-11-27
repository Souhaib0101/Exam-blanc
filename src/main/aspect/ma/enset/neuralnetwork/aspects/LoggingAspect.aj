package ma.enset.neuralnetwork.aspects;

import java.util.logging.Level;
import java.util.logging.Logger;

public aspect LoggingAspect {
    declare precedence: LoggingAspect, SecurityAspect;

    private static final Logger LOG = Logger.getLogger("ma.enset.neuralnetwork.audit");

    pointcut applicationMethod(): execution(* ma.enset.neuralnetwork..*(..))
            && !within(ma.enset.neuralnetwork.aspects..*);

    Object around(): applicationMethod() {
        if (!LOG.isLoggable(Level.FINE)) return proceed();
        String method = thisJoinPointStaticPart.getSignature().toShortString();
        long start = System.nanoTime();
        LOG.fine("ENTREE " + method);
        try {
            Object result = proceed();
            LOG.fine("SORTIE " + method + " (" + (System.nanoTime() - start) + " ns)");
            return result;
        } catch (RuntimeException | Error failure) {
            LOG.fine("ECHEC " + method + " (" + failure.getClass().getSimpleName() + ", "
                    + (System.nanoTime() - start) + " ns)");
            throw failure;
        }
    }
}
