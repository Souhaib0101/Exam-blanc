# Réseau de neurones en Java — Examen blanc Design Pattern

Implémentation d’un réseau entièrement connecté, avec apprentissage supervisé et prédiction. La démonstration reprend l’architecture **3 → 5 → 2** du sujet.

## Exécuter le projet

Prérequis : JDK 17 ou supérieur et Maven 3.9.

```sh
mvn clean test
mvn compile exec:java
```

Le build tisse les aspects avec **AspectJ**. `mvn clean test` lance la classe `Verification`, écrite en Java standard, pour vérifier la topologie, un calcul manuel de rétropropagation, les transitions, la restauration après échec, Softmax, les décorateurs et les aspects. La démonstration affiche les transitions, la perte (MSE) et deux prédictions.

## Choix de conception

| Consigne | Mise en œuvre |
| --- | --- |
| a. Activations interchangeables | **Strategy** : `ActivationFunction`, implémentations `IDENTITY` et `SIGMOID`. Softmax s’applique au vecteur de sortie. |
| b. Ancienne activation | **Adapter** : `LegacyActivationAdapter` encapsule l’ancien contrat `LegacyActivation`. |
| c. Cycle de vie | **State** : `Construction → Training → Trained`. `fit` et `train` lancent le même apprentissage, et `predict` exige `Trained`. |
| d. Tableau de bord | **Observer** : `Dashboard` reçoit les transitions et les statistiques d’apprentissage. |
| e. Enrichissement des couches | **Decorator** : `CheckedLayer` et `TimedLayer` s’empilent et se retirent sans recréer les neurones. |
| f. Journalisation | `LoggingAspect` tisse les méthodes Java de l’application, y compris privées. L’audit JUL au niveau `FINE` n’inclut pas les arguments. |
| g. Autorisation | `SecurityAspect` applique `@RequiresRole` : `TRAINER` pour entraîner/gérer, `VIEWER` ou `TRAINER` pour prédire. |
| Amélioration | **Builder** : `NetworkBuilder` valide l’ordre des couches et accepte une graine reproductible. La sauvegarde des paramètres permet de restaurer le modèle si un entraînement échoue. |

`SecurityContext` fournit le contexte de rôles de la démonstration. Dans une application intégrée, le rôle doit être établi par la frontière applicative à partir d’une identité authentifiée. L’exécution est synchrone et prévue pour un usage mono-thread.

## Diagramme de classes

- Diagramme de classes en deux vues : [modèle et couches](docs/uml/modele.svg), [cycle de vie et aspects](docs/uml/cycle-aspects.svg).
