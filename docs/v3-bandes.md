# v3 Bandes — liaisons fortes du graphène et du MoS₂, densité d'états

Code : `core/bands.py` ; tests : `tests/test_bands.py` ; panneau : `ui/panels/band_panel.py`.
Références : C. Kittel, *Introduction to Solid State Physics*, 8ᵉ éd., ch. 7 (théorème de Bloch, p. 167) et ch. 9 (liaisons fortes, p. 232–235) ; N. W. Ashcroft et N. D. Mermin, *Solid State Physics*, ch. 10 ; A. H. Castro Neto et al., *Rev. Mod. Phys.* 81, 109 (2009) ; D. Xiao et al., *Phys. Rev. Lett.* 108, 196802 (2012) ; G.-B. Liu et al., *Phys. Rev. B* 88, 085433 (2013).

## 1. Graphène : bandes π, liaisons fortes aux premiers voisins

**Base.** Sommes de Bloch des orbitales $p_z$ des sites A et B (Kittel éq. (9.5) ; Ashcroft-Mermin p. 181 pour plusieurs orbitales par maille). Base supposée orthogonale (pas d'intégrale de recouvrement).

**Hamiltonien** (énergie de site nulle) :

$$H(\mathbf{k}) = \begin{pmatrix} \Delta/2 & -t\,f(\mathbf{k}) \\ -t\,f^*(\mathbf{k}) & -\Delta/2 \end{pmatrix}, \qquad f(\mathbf{k}) = \sum_{j=1}^{3} e^{i\mathbf{k}\cdot\boldsymbol\delta_j},$$

avec les vecteurs $\boldsymbol\delta_j$ vers les trois premiers voisins (v1). D'où $E_\pm = \pm\sqrt{\Delta^2/4 + t^2|f|^2}$.

- **Graphène : $\Delta = 0$**, car A et B sont équivalents (symétrie d'inversion). On retrouve $E_\pm = \pm t|f|$, l'éq. (5)–(6) de Castro Neto et al. avec $t' = 0$.
- **$\Delta \ne 0$** sert seulement d'illustration dans l'interface : quand A ≠ B, un gap $\Delta$ s'ouvre en K. C'est la structure du modèle de Dirac massif de Xiao et al. (2012) pour le MoS₂, dont les auteurs notent qu'il décrit aussi « le graphène avec un potentiel différent sur les deux sous-réseaux ».

**Paramètre.** $t = 2{,}8$ eV (Castro Neto et al. 2009, section II.A).

**Vitesse de Fermi.** Pente de la bande en K divisée par $\hbar$, calculée numériquement ; résultat analytique $v_F = 3ta_{CC}/(2\hbar)$ (Castro Neto et al., éq. (7)), avec $a_{CC} = a/\sqrt3$.

## 2. MoS₂ : modèle à trois bandes de Liu et al. (2013)

**Base.** Orbitales $d_{z^2}$, $d_{xy}$, $d_{x^2-y^2}$ du Mo, sur le réseau triangulaire des Mo (un site par maille). Les orbitales du soufre ne sont pas explicites : elles agissent à travers les sauts effectifs (« approximation à trois bandes » des auteurs).

**Hamiltonien aux premiers voisins** (Liu et al., éq. (4)–(11)), avec $(\alpha, \beta) = (k_xa/2, \sqrt3k_ya/2)$ :

- $h_0 = 2t_0(\cos2\alpha + 2\cos\alpha\cos\beta) + \epsilon_1$
- $h_1 = -2\sqrt3\,t_2\sin\alpha\sin\beta + 2i\,t_1(\sin2\alpha + \sin\alpha\cos\beta)$
- $h_2 = 2t_2(\cos2\alpha - \cos\alpha\cos\beta) + 2\sqrt3\,i\,t_1\cos\alpha\sin\beta$
- $h_{11} = 2t_{11}\cos2\alpha + (t_{11}+3t_{22})\cos\alpha\cos\beta + \epsilon_2$
- $h_{22} = 2t_{22}\cos2\alpha + (3t_{11}+t_{22})\cos\alpha\cos\beta + \epsilon_2$
- $h_{12} = \sqrt3(t_{22}-t_{11})\sin\alpha\sin\beta + 4i\,t_{12}\sin\alpha(\cos\alpha - \cos\beta)$

**Couplage spin-orbite** (Liu et al., éq. (25)–(27)) : terme sur le Mo $\lambda\,\mathbf{L}\cdot\mathbf{S}$ ; dans cette base, seul $L_z$ intervient, avec $L_z = \begin{pmatrix}0&0&0\\0&0&2i\\0&-2i&0\end{pmatrix}$. Le spin n'est pas mélangé : un bloc $H_0 + \frac\lambda2L_z$ pour le spin ↑ et $H_0 - \frac\lambda2L_z$ pour le spin ↓.

**Paramètres** (Liu et al., tableau II, MoS₂, modèle NN ajusté sur un calcul GGA ; tableau IV pour $\lambda$), en eV :

| $a$ | $\epsilon_1$ | $\epsilon_2$ | $t_0$ | $t_1$ | $t_2$ | $t_{11}$ | $t_{12}$ | $t_{22}$ | $\lambda$ |
|---|---|---|---|---|---|---|---|---|---|
| 3,190 Å | 1,046 | 2,104 | −0,184 | 0,401 | 0,507 | 0,218 | 0,338 | 0,057 | 0,073 |

Le paramètre de maille est celui de la v1 (`core/materials.py`). Le point K de Liu et al., $(4\pi/3a, 0)$, est celui de `core/lattice.py`.

**Remplissage.** Deux électrons par Mo dans ces bandes (Mo⁴⁺, configuration $d^2$) : la bande la plus basse (bande de valence) est pleine, la suivante (bande de conduction) est vide.

## 3. Densité d'états

Méthode de l'histogramme sur la grille régulière de la v1 (`uniform_k_grid`) : chaque point $\mathbf{k}$ porte un état par bande et par spin, et $N_k$ points représentent une maille d'aire $A_c$ (Kittel p. 180) :

$$g(E) = g_s\,\frac{\text{nombre d'énergies dans } [E, E+dE]}{N_k\,A_c\,dE},$$

avec $g_s = 2$ si les deux spins ont la même énergie (graphène, MoS₂ sans spin-orbite) et $g_s = 1$ si chaque spin est listé à part (MoS₂ avec spin-orbite). Unité : états par J et par m² (affichage en états eV⁻¹ cm⁻²).

## 4. Validation

Tests : `python -m pytest tests/test_bands.py` (19 tests, tous réussis le 28/11/2026).

**Critère de la v3** :

| Grandeur | Calcul | Référence | Écart |
|---|---|---|---|
| Vitesse de Fermi du graphène ($t$ = 2,8 eV) | $9{,}06\times10^5$ m/s | $c^* \approx 1\times10^6$ m/s (Novoselov et al., *Nature* 438, 197, 2005) | −9,4 % (critère : 10 %) |
| Gap du MoS₂ en K, sans spin-orbite | 1,663 eV | formule du tableau I de Liu et al. : $(\epsilon_1 - 3t_0) - [\epsilon_2 - \frac32(t_{11}+t_{22}) - 3\sqrt3\,t_{12}]$ = 1,663 eV ; $\Delta$ = 1,66 eV (Xiao et al. 2012, tableau I) | < 0,2 % |
| Gap du MoS₂ avec spin-orbite | 1,590 eV, **direct en K** | 1,663 − λ | exact |

**Autres tests** :
- graphène : hamiltonien hermitien ; $E = \pm3t$ en Γ, $\pm t$ en M, 0 en K et K′ ; accord avec la formule fermée de Castro Neto ; $v_F$ numérique = $3ta_{CC}/2\hbar$ dans toutes les directions (cône isotrope) ; avec $\Delta$ : gap $\Delta$ en K et masse effective $m^* = \Delta/(2v^2)$ ; densité d'états normalisée (4 états par maille : 2 bandes × 2 spins) ; nombre d'états des cônes entre 0 et 0,3 eV égal à $E^2/(\pi\hbar^2v_F^2)$ à 5 % près ;
- MoS₂ : hamiltonien hermitien (avec et sans spin-orbite) ; les trois énergies du tableau I de Liu et al. en Γ, K et M ; écart de spin de la bande de valence en K égal à $2\lambda$ = 0,146 eV (Liu et al., tableau IV : 0,148 eV) ; bande de conduction non séparée en K (premier ordre) ; ordre des spins inversé en K′ (couplage spin-vallée) ; densité d'états normalisée (6 états par maille) ; masses effectives isotropes en K.

**Autres résultats du modèle** (masses effectives en K, dérivée seconde numérique) : sans spin-orbite, $m_c = 0{,}45\,m_e$ et $m_v = -0{,}65\,m_e$ ; avec spin-orbite (spin ↑), $m_c = 0{,}43\,m_e$ et $m_v = -0{,}60\,m_e$. À comparer à $0{,}51\,m_e$ dans le modèle de Dirac massif de Xiao et al. (même masse pour les électrons et les trous).

## 5. Hypothèses et limites

- **Valeur de $t$ et critère.** Avec $t = 2{,}8$ eV, le critère est atteint de justesse (−9,4 %). Castro Neto et al. indiquent qu'un ajustement des mesures de masse cyclotron donne $v_F \approx 10^6$ m/s et $t \approx 3$ eV ; le Kittel (problème 18.1) utilise $v_F = 8\times10^5$ m/s. Le choix de $t$ devra être justifié dans le rapport.
- **Graphène** : premiers voisins seulement ($t' = 0$, donc symétrie électrons-trous exacte), base orthogonale. Castro Neto et al. donnent $0{,}02t \lesssim t' \lesssim 0{,}2t$.
- **MoS₂, modèle NN** : fiable près de K, moins bon ailleurs (Liu et al. ; leur modèle jusqu'aux troisièmes voisins reproduit toute la zone). **Sans spin-orbite, le maximum de la bande de valence est en Γ**, 6,8 meV au-dessus de K ; Liu et al. signalent un écart du même ordre (4 meV) dans leur calcul GGA et le relient au paramètre de maille GGA. Avec le spin-orbite, le maximum est en K et le gap est direct, comme observé (Mak et al. 2010).
- **Gap du modèle ≠ gap optique ≠ gap électronique.** Le modèle reproduit un calcul GGA (1,66 eV). Le pic de photoluminescence de la monocouche est à 1,90 eV (Mak et al., *PRL* 105, 136805, 2010) : c'est un exciton, sous le gap électronique (Kittel ch. 15, p. 441). Le critère compare le code aux paramètres publiés, pas à la mesure optique.
- **Spin-orbite de la bande de conduction** : nul au premier ordre dans ce modèle (3 meV dans le calcul complet, Liu et al., tableau IV).
- **Densité d'états** : histogramme de largeur finie (bruit statistique de l'échantillonnage), suffisant pour l'affichage ; les singularités de van Hove (graphène en $\pm t$) sont arrondies par la largeur des intervalles.
