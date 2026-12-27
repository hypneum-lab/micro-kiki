# NH-81 · comparaison énergétique recalculée des générations

**État.** Réanalyse descriptive du 26 décembre 2026, sans nouvelle mesure.
Les fichiers mesurés et l’analyse d’origine sont conservés. Le script
[nh81_break_even.py](../../../hypneum/verification/priorites-20261226/micro/nh81_break_even.py)
recalcule les différences à partir des deux journaux dans results/nh81/ et
results/nh81-m3pro/. Le contrôle des intervalles indépendant est
[verification/energie/intervals.py](../../../hypneum/verification/energie/intervals.py).

## Population et mesure

W1 génère 256 jetons par invite, à batch 1. Chaque fenêtre de mesure
enchaîne 27 générations de 256 jetons. Les 12 paires acceptées par
machine portent sur le même point de comparaison dense contre spiking,
répété sur les mêmes invites. Le repos GPU du début de chaque paire est
soustrait de chaque fenêtre de calcul. Le niveau instrumenté est le rail
GPU par IOReport. Ce calcul ne comprend ni rail CPU, ni énergie totale de
la machine, ni préparation ou chargement initial des poids, ni coût d’un
service de production.

La sélection des checkpoints apparie les pertes de validation. L’écart
sur test, spiking moins dense, vaut +0,0073449 nats/token sur M1 Max et
+0,0073254 sur M3 Pro, dans la marge absolue de 0,02 définie avant mesure.
Il s’agit du même couple d’entraînements et d’une réplication matérielle,
pas de 24 entraînements indépendants.

## Résultat principal et seuil d’égalité pour ces fenêtres

| GPU | Chemin | Dense, J par génération | Spiking, J par génération | Spiking − dense, J | Intervalle bootstrap descriptif 95 % | Réduction du coût spiking nécessaire pour égalité |
|---|---|---:|---:|---:|---:|---:|
| M1 Max | Fusionné | 10,560527 | 11,651157 | +1,090630 | −0,074 à +2,087 | 9,36 % |
| M3 Pro | Fusionné | 6,932862 | 10,349916 | +3,417054 | +3,333 à +3,502 | 33,02 % |
| M1 Max | Événementiel | 10,228510 | 21,501538 | +11,273028 | +11,196 à +11,349 | 52,43 % |
| M3 Pro | Événementiel | 6,862409 | 17,687808 | +10,825399 | +10,722 à +10,926 | 61,20 % |

Le dernier pourcentage vaut (moyenne spiking − moyenne dense) / moyenne
spiking. Il donne la baisse de la moyenne spiking nécessaire pour atteindre
la moyenne dense, à demande, nombre de jetons, ordonnancement et rail
inchangés. Le coût fusionné moyen dépasse le dense de 10,33 % sur M1 Max
et de 49,29 % sur M3 Pro. L’intervalle M1 recouvre zéro. Les trois paires
M1 Max où le spiking consomme moins ont toutes exécuté le chemin spiking
en premier. L’ordre ne permet pas de départager une dérive temporelle.
Sur M3 Pro, les 12 différences fusionnées sont positives. Les intervalles
rééchantillonnent les 12 paires observées. Ils ne couvrent pas les invites,
les modèles, les autres machines ou les scénarios de service.

Sous les moyennes observées, répéter le même travail n’annule pas le
surcoût par génération. Le résultat ne permet pas de calculer un nombre de
requêtes ou un nombre de jetons auquel le spiking passerait en dessous du
dense. L’étude n’a pas varié la longueur de sortie. Elle ne mesure pas non
plus un coût fixe de changement de modèle.

## Sensibilité d’échelle et hypothèses non établies

[Characterization of Request and Token Energy Costs for LLM Inference
Workloads on GPU Platforms](https://arxiv.org/abs/2608.28044v1), Prabhu
Vellaisamy, Vanessa Lam, Shawn Blanton et John Paul Shen, arXiv v1 du
28 août 2026, acceptée à IISWC 2026, formalise la différence entre
énergie d’une fenêtre de requête et moyenne en joules par jeton. L’article
utilise le compteur cumulatif d’énergie GPU NVML et sépare un terme fixe
de requête d’un terme marginal par pas de décodage. Il mesure des modèles
denses et MoE sur H100 et H200 avec plusieurs longueurs de contexte, de
sortie et de lots. Il observe qu’une sortie plus longue peut réduire
J/token tout en augmentant l’énergie totale de la fenêtre. La référence
primaire est contrôlée par [DataCite](https://api.datacite.org/dois/10.48550/arXiv.2608.28044),
DOI 10.48550/arXiv.2608.28044.

Ce résultat motive un protocole ultérieur qui trace l’énergie par requête
et par jeton pour plusieurs longueurs, avec la qualité et la latence. Il
ne fournit pas de prédiction pour le modèle SNN NH-81. Son GPU, le runtime,
le modèle et le niveau de charge sont différents. Le benchmark NH-81
conserve des mesures par génération fixes plutôt qu’une courbe
énergie–longueur. La conversion 35B du projet et le silicium neuromorphique
n’ont pas été mesurés.

## Provenance et reproductibilité

Les empreintes SHA-256 des deux journaux, les quatre différences et les
fractions d’égalité sont recalculées dans le dossier d’audit associé à
cette revue. Le même dossier contient le contrôle indépendant des
intervalles et les sorties complètes.
La relecture n’a ni entraîné de modèle, ni lancé de mesure matérielle, ni
touché aux préenregistrements.
