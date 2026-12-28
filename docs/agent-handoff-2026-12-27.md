# Reprise par un agent · 27 décembre 2026

Cette note oriente le prochain agent. Elle ne modifie ni les résultats, ni les adapters, ni les statuts du projet.

## Priorité

Préserver la séparation entre mémoire récupérée, transfert vers une nouvelle tâche, persistance après intervention et qualité de génération. Toute nouvelle affirmation doit être liée aux artefacts versionnés du dépôt. La campagne P1bis de Hopfield ne constitue pas un résultat sur micro-kiki et ne doit pas être présentée comme tel.

## Validation

Pour le forgetting gate, lire `docs/training/forgetting-gate.md` et `docs/training/e2e-smoke-runbook.md`. Reproduire les mesures avec le gate existant, conserver les résultats JSON et inspecter la santé des adapters. Les essais d’intégration qui sollicitent un serveur restent distincts des tests unitaires. Ne pas modifier les seuils en fonction d’un résultat isolé.

## Reprise documentaire

La stratégie de recherche agentique et OPLoRA figure dans `.omc/brainstorm-oplora.md`. Les artefacts de forgetting antérieurs sont dans `results/`. Les notes de recherche sont des instantanés datés. Avant d’ajouter une expérience, vérifier la branche d’architecture active et les invariants de `AGENTS.md`.

## Where the joules come from · 2026-12-28

[NH-81](results/2026-12-26-nh81-recalculation.md) subtracts the idle GPU
reading taken at the start of each pair. The plot shows the difference
per 256-token generation (fused spiking minus dense). The same model
pair ran on both machines. The M1 Max interval crosses zero.

The counter covers the GPU rail. CPU work, loading the weights and
the rest of the machine are outside that measurement. For the 35B
conversion, see which numbers are operation counts in the
[errata](ERRATA.md).

## Reading guide · 2026-12-28

```mermaid
flowchart TD
    A["Identify the workload"] --> B["Operation counts"]
    A --> C["Metered windows"]
    B --> D["Report activity by model"]
    C --> E["Pair idle and active measurements"]
```

[Back to the README](../README.md) · [Logo (SVG)](assets/hypneum-logo.svg)
