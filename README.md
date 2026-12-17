# Flow Matching sur données synthétiques

Implémentation pédagogique en **Python / PyTorch** du *Conditional Flow Matching* (CFM) avec un chemin de probabilité linéaire (*CondOT*). Le but est de comprendre comment entraîner un champ de vitesses, puis générer de nouveaux points en intégrant une équation différentielle ordinaire (ODE).

Ce travail s'inscrit dans ma contribution à un projet de recherche de Master 2 Data Science à l'Université d'Angers (groupe de trois), consacré aux modèles génératifs fondés sur les ODE et les SDE. Cette version privilégie un code court, lisible et modifiable plutôt que les performances.

**Référence théorique :** P. Holderrieth et E. Erives, *An Introduction to Flow Matching and Diffusion Models*, MIT 6.S184 — [site du cours](https://diffusion.csail.mit.edu/).

## Principe

On cherche à transporter une distribution gaussienne standard vers la distribution des données en apprenant un champ de vitesses dépendant de la position et du temps :

$$
\frac{dX_t}{dt}=u_t^\theta(X_t), \qquad X_0\sim\mathcal N(0,I_d).
$$

Pour l'entraînement, on tire indépendamment une donnée $z\sim p_{\mathrm{data}}$, un bruit $\varepsilon\sim\mathcal N(0,I_d)$ et un temps $t\sim\mathcal U[0,1]$. Le chemin conditionnel est :

$$
X_t=(1-t)\varepsilon+tz,
\qquad u_t^{\mathrm{target}}=z-\varepsilon.
$$

Le réseau apprend à prédire la vitesse cible avec une erreur quadratique moyenne :

$$
\mathcal L(\theta)=\mathbb E\left[\left\|u_t^\theta(X_t)-(z-\varepsilon)\right\|^2\right].
$$

Dans le programme, `.mean()` moyenne les erreurs sur **les échantillons et les coordonnées** : la loss codée correspond donc à la formule ci-dessus divisée par $d$. Cette normalisation ne change pas les minimiseurs de la loss.

La perte ne doit pas nécessairement tendre vers zéro : un même couple $(X_t,t)$ peut correspondre à différentes vitesses cibles selon le couple $(z,\varepsilon)$ tiré. Le réseau apprend leur moyenne conditionnelle.

Après l'entraînement, on part d'un nouveau bruit gaussien et on applique le schéma d'**Euler explicite** :

$$
X_{k+1}=X_k+\Delta t\,u_{t_k}^\theta(X_k),
\qquad \Delta t=\frac{1}{N},\quad t_k=k\Delta t.
$$

## Contenu du programme

Le projet est volontairement contenu dans un seul fichier, [`flow_matching.py`](flow_matching.py).

| Composant | Rôle |
|---|---|
| `creer_donnees` | Produit des données synthétiques de dimension $d\geq2$ : une gaussienne ou un mélange équilibré de deux gaussiennes. |
| `ChampVecteurs` | MLP recevant $(x,t)$ et renvoyant une vitesse dans $\mathbb R^d$. |
| `creer_batch_cfm` | Tire un mini-batch, les bruits et les temps ; calcule $X_t$ et $z-\varepsilon$. |
| `entrainer` | Calcule la loss CFM et entraîne le réseau avec Adam. |
| `generer` | Résout l'ODE par Euler et conserve les trajectoires. |
| `wasserstein_tranche` | Estime la distance de Wasserstein-2 tranchée (SW₂). |
| `visualiser_resultats` | Affiche quatre graphiques dans une seule figure et l'enregistre. |
| `main` | Regroupe les paramètres et exécute l'expérience. |

### Paramètres par défaut

| Paramètre | Valeur |
|---|---|
| Distribution cible | Mélange de deux gaussiennes |
| Dimension $d$ | 5 |
| Données d'entraînement | 1 000 |
| Réseau | 3 couches cachées de 128 neurones, activation SiLU |
| Optimisation | Adam, taux constant de $10^{-3}$, sans scheduler |
| Entraînement | 1 000 itérations, mini-batchs de 32 |
| Génération | 1 000 points, 100 pas d'Euler |
| Évaluation SW₂ | 100 directions de projection |
| Graine pseudo-aléatoire | 42 |

Tous les paramètres se modifient directement au début de la fonction `main()` ; le programme n'utilise pas d'arguments en ligne de commande.

## Installation et exécution

Prérequis : Python, PyTorch et Matplotlib.

```bash
python -m pip install torch matplotlib
python flow_matching.py
```

Dans Spyder, il est également possible d'installer les dépendances dans la console IPython avec `%pip install torch matplotlib`, puis de redémarrer le noyau.

Le script affiche les principales pertes et distances dans la console, puis produit une figure unique, enregistrée sous `resultats_flow_matching.png` dans le dossier de travail courant.

## Évaluation par Wasserstein-2 tranchée

La distance **Sliced Wasserstein-2** compare deux nuages de points en dimension $d$ en :

1. tirant des directions unitaires aléatoires ;
2. projetant les deux nuages sur chaque direction (problèmes en dimension 1) ;
3. triant les projections, puis en calculant leur erreur quadratique moyenne ;
4. moyennant sur les directions et en prenant la racine carrée.

Elle mesure des différences entre distributions dans toutes les coordonnées, contrairement au seul graphique des deux premières coordonnées.

Trois comparaisons sont affichées : points générés contre nouvelles données cibles, bruit standard contre données cibles, et **référence** entre deux échantillons indépendants de la vraie distribution. Cette référence représente la variabilité liée à l'échantillonnage ; **ce n'est pas une borne inférieure stricte** pour la distance modèle/données.

## Premiers résultats

Expérience sur un mélange de deux gaussiennes en dimension **5**, avec les paramètres ci-dessus et la graine 42. Valeurs obtenues lors d'une exécution :

| Comparaison SW₂ | Distance |
|---|---:|
| Modèle / données (génération principale) | 0,2136 |
| Deux échantillons de la vraie distribution (référence) | 0,1547 |
| Bruit initial / données | 0,8171 |

Variation selon le nombre de pas d'Euler :

| Pas d'Euler | 1 | 2 | 5 | 10 | 20 | 50 | 100 |
|---|---:|---:|---:|---:|---:|---:|---:|
| SW₂ | 0,7124 | 0,2888 | 0,1364 | 0,1195 | 0,1191 | 0,1197 | 0,1204 |

**Observations :**

- Les points générés reproduisent visuellement les deux modes du mélange de gaussiennes.
- La loss diminue globalement pendant l'entraînement, avec des fluctuations normales dues aux mini-batchs et aux tirages aléatoires.
- La distance SW₂ diminue fortement entre 1 et 10 pas d'Euler, puis varie peu entre 10 et 100 pas dans cette expérience.
- Les différences entre la mesure principale à 100 pas (0,2136) et celle du balayage à 100 pas (0,1204) viennent notamment de tirages de points initiaux différents. Cela rappelle qu'une mesure sur échantillons finis peut fluctuer : il ne faut pas interpréter une seule valeur comme une performance définitive.

La figure comporte, de gauche à droite : les distributions réelle et générée (deux premières coordonnées), les trajectoires des particules, la loss et sa moyenne glissante, puis SW₂ en fonction du nombre de pas d'Euler.

![Résultats Flow Matching](resultats_flow_matching.png)

> Pour que l'image s'affiche sur GitHub, exécuter le programme puis ajouter aussi `resultats_flow_matching.png` au dépôt.

## Limites et pistes d'amélioration

- Les données sont synthétiques : les expériences valident d'abord le mécanisme sur des distributions simples.
- La visualisation 2D ne montre que les deux premières coordonnées des vecteurs.
- SW₂ est une estimation par projections aléatoires ; les résultats dépendent du nombre de projections et du nombre de points comparés.
- Pour stabiliser l'évaluation : effectuer plusieurs tirages indépendants et comparer systématiquement les modèles avec des mêmes points initiaux, données tests et directions.
- Extensions envisageables : mélanges plus complexes ou deux lunes, taux d'apprentissage décroissant, intégration de Heun, puis étude des modèles de diffusion / SDE.
