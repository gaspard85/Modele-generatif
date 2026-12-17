import torch
from torch import nn
import matplotlib.pyplot as plt


def creer_donnees(n, d, type_donnees):
    """Crée n vecteurs de dimension d selon la distribution choisie."""
    if d < 2:
        raise ValueError("La dimension doit être au moins égale à 2.")

    if type_donnees == "une_gaussienne":
        centre = torch.zeros(d)
        centre[0], centre[1] = 2.0, 1.0
        if d > 2:
            centre[2:] = 0.7
        return centre + 0.5 * torch.randn(n, d)

    if type_donnees == "deux_gaussiennes":
        centre_a = torch.zeros(d)
        centre_b = torch.zeros(d)
        centre_a[0], centre_a[1] = -2.0, -1.5
        centre_b[0], centre_b[1] = 2.0, 1.5
        if d > 2:
            centre_a[2:] = -0.7
            centre_b[2:] = 0.7

        centres = torch.stack([centre_a, centre_b])
        choix = torch.randint(0, 2, (n,))
        return centres[choix] + 0.3 * torch.randn(n, d)

    raise ValueError("Choisir 'une_gaussienne' ou 'deux_gaussiennes'.")


class ChampVecteurs(nn.Module):
    """MLP qui prédit une vitesse à partir d'une position x et d'un temps t."""

    def __init__(self, d, nb_couches, nb_neurones):
        super().__init__()
        couches = []
        taille_entree = d + 1

        for i in range(nb_couches):
            couches.append(nn.Linear(taille_entree, nb_neurones))
            couches.append(nn.SiLU())
            taille_entree = nb_neurones

        couches.append(nn.Linear(taille_entree, d))
        self.reseau = nn.Sequential(*couches)

    def forward(self, x, t):
        entree = torch.cat([x, t], dim=1)
        return self.reseau(entree)


def creer_batch_cfm(donnees, taille_batch):
    n, d = donnees.shape

    indices = torch.randint(0, n, (taille_batch,))
    z = donnees[indices]
    epsilon = torch.randn(taille_batch, d)
    t = torch.rand(taille_batch, 1)

    x_t = (1 - t) * epsilon + t * z
    vitesse_cible = z - epsilon
    return x_t, t, vitesse_cible


def entrainer(modele, donnees, nb_etapes, taille_batch, taux):
    optimiseur = torch.optim.Adam(modele.parameters(), lr=taux)
    pertes = []

    for etape in range(1, nb_etapes + 1):
        x_t, t, vitesse_cible = creer_batch_cfm(donnees, taille_batch)
        vitesse_predite = modele(x_t, t)
        loss = ((vitesse_predite - vitesse_cible) ** 2).mean()

        optimiseur.zero_grad()
        loss.backward()
        optimiseur.step()

        pertes.append(loss.item())
        if etape == 1 or etape % max(1, nb_etapes // 10) == 0:
            print(f"Étape {etape}/{nb_etapes} : loss = {loss.item():.4f}")

    return pertes


def generer(modele, nb_points, d, nb_pas):
    """Génère des points par Euler explicite et conserve leurs trajectoires."""
    x = torch.randn(nb_points, d)
    trajectoires = [x.clone()]
    dt = 1.0 / nb_pas

    with torch.no_grad():
        for k in range(nb_pas):
            t = torch.full((nb_points, 1), k * dt)
            vitesse = modele(x, t)
            x = x + dt * vitesse
            trajectoires.append(x.clone())

    return x, torch.stack(trajectoires)


def wasserstein_tranche(a, b, nb_directions=100):
    """Estimation Monte-Carlo de SW2 pour deux échantillons de même taille."""
    d = a.shape[1]
    directions = torch.randn(d, nb_directions)
    directions = directions / directions.norm(dim=0, keepdim=True)

    proj_a = a @ directions
    proj_b = b @ directions
    proj_a, _ = torch.sort(proj_a, dim=0)
    proj_b, _ = torch.sort(proj_b, dim=0)

    distance = ((proj_a - proj_b) ** 2).mean().sqrt()
    return distance.item()


def visualiser_resultats(donnees, generes, trajectoires,
                         pertes, pas_testes, distances, reference):
    fig, axes = plt.subplots(1, 4, figsize=(19, 4.5))

    # 1. Données réelles / générées
    axes[0].scatter(donnees[:, 0], donnees[:, 1],
                    s=5, alpha=0.4, label="Données réelles")
    axes[0].scatter(generes[:, 0], generes[:, 1],
                    s=5, alpha=0.4, label="Données générées")
    axes[0].set_title("Comparaison des distributions")
    axes[0].legend()

    # 2. Trajectoires
    nb_trajectoires = min(100, trajectoires.shape[1])
    for i in range(nb_trajectoires):
        axes[1].plot(trajectoires[:, i, 0], trajectoires[:, i, 1],
                     color="gray", alpha=0.3, linewidth=0.5)

    axes[1].scatter(trajectoires[0, :nb_trajectoires, 0],
                    trajectoires[0, :nb_trajectoires, 1],
                    s=8, label="Départ (t=0)")
    axes[1].scatter(trajectoires[-1, :nb_trajectoires, 0],
                    trajectoires[-1, :nb_trajectoires, 1],
                    s=8, label="Arrivée (t=1)")
    axes[1].set_title("Trajectoires des particules")
    axes[1].legend()

    for ax in axes[:2]:
        ax.set_xlabel("Coordonnée 1")
        ax.set_ylabel("Coordonnée 2")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.3)

    # 3. Loss et moyenne glissante
    axes[2].plot(pertes, alpha=0.25, label="Loss par itération")
    fenetre = min(50, len(pertes))
    pertes_tenseur = torch.tensor(pertes)
    loss_lissee = pertes_tenseur.unfold(0, fenetre, 1).mean(dim=1)
    axes[2].plot(range(fenetre - 1, len(pertes)), loss_lissee,
                 label="Moyenne glissante")
    axes[2].set_title("Évolution de la loss")
    axes[2].set_xlabel("Itération")
    axes[2].set_ylabel("Loss CFM")
    axes[2].grid(alpha=0.3)
    axes[2].legend()

    # 4. SW2 selon les pas d'Euler
    axes[3].plot(pas_testes, distances, marker="o", label="Modèle / données")
    axes[3].axhline(reference, linestyle="--", color="gray", label="Référence")
    axes[3].set_xscale("log")
    axes[3].set_title("Distance SW2 selon les pas d'Euler")
    axes[3].set_xlabel("Nombre de pas d'Euler")
    axes[3].set_ylabel("SW2")
    axes[3].grid(alpha=0.3)
    axes[3].legend()

    fig.tight_layout()
    fig.savefig("resultats_flow_matching.png", dpi=150)
    plt.show()


def main():
    # Paramètres des données
    d = 5
    n_donnees = 1000
    type_donnees = "deux_gaussiennes"
    graine = 42

    # Paramètres du réseau
    nb_couches = 3
    nb_neurones = 128

    # Paramètres d'entraînement
    nb_etapes = 1000
    taille_batch = 32
    taux = 1e-3

    # Paramètres de génération et d'évaluation
    nb_generes = 1000
    nb_pas_euler = 100
    nb_directions = 100

    torch.manual_seed(graine)

    donnees = creer_donnees(n_donnees, d, type_donnees)
    print("Dimensions des données :", donnees.shape)

    modele = ChampVecteurs(d, nb_couches, nb_neurones)
    print("Nombre de paramètres :", sum(p.numel() for p in modele.parameters()))

    pertes = entrainer(modele, donnees, nb_etapes, taille_batch, taux)

    generes, trajectoires = generer(modele, nb_generes, d, nb_pas_euler)
    print("Dimensions des points générés :", generes.shape)
    print("Dimensions des trajectoires :", trajectoires.shape)

    # Évaluation sur des échantillons neufs
    test = creer_donnees(nb_generes, d, type_donnees)
    reference = creer_donnees(nb_generes, d, type_donnees)
    bruit = torch.randn(nb_generes, d)

    distance_modele = wasserstein_tranche(generes, test, nb_directions)
    distance_reference = wasserstein_tranche(test, reference, nb_directions)
    distance_bruit = wasserstein_tranche(bruit, test, nb_directions)

    print("\n--- Distances SW2 ---")
    print(f"Modèle / données : {distance_modele:.4f}")
    print(f"Référence / données : {distance_reference:.4f}")
    print(f"Bruit / données : {distance_bruit:.4f}")

    pas_testes = [1, 2, 5, 10, 20, 50, 100]
    distances = []

    for nb_pas in pas_testes:
        # Même bruit initial pour tous les nombres de pas
        torch.manual_seed(graine + 1)
        points, _ = generer(modele, nb_generes, d, nb_pas)
        distance = wasserstein_tranche(points, test, nb_directions)
        distances.append(distance)
        print(f"{nb_pas:3d} pas : SW2 = {distance:.4f}")

    visualiser_resultats(donnees, generes, trajectoires,
                         pertes, pas_testes, distances, distance_reference)


if __name__ == "__main__":
    main()
