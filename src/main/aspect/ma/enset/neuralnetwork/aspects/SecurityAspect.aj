package ma.enset.neuralnetwork.aspects;

import ma.enset.neuralnetwork.security.RequiresRole;
import ma.enset.neuralnetwork.security.SecurityContext;

public aspect SecurityAspect {
    before(RequiresRole permission): execution(* ma.enset.neuralnetwork..*(..)) && @annotation(permission) {
        if (!SecurityContext.currentRole().permits(permission.value())) {
            throw new SecurityException("Rôle requis : " + permission.value());
        }
    }
}
