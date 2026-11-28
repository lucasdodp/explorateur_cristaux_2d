# v2 Phonons — dispersion, modes, chaleur spécifique

Code : `core/phonons.py` ; tests : `tests/test_phonons.py` ; panneau : `ui/panels/phonon_panel.py`.
Références : C. Kittel, *Introduction to Solid State Physics*, 8ᵉ éd., ch. 4 (vibrations) et ch. 5 (propriétés thermiques) ; N. W. Ashcroft et N. D. Mermin, *Solid State Physics*, ch. 22 (éq. (22.54)–(22.68)) ; L. Wirtz et A. Rubio, *Solid State Commun.* 131, 141 (2004).

## 1. Modèle de constantes de force

**Approximation harmonique.** L'énergie potentielle est développée à l'ordre 2 dans les déplacements : les forces sont linéaires, comme celles de ressorts (Ashcroft-Mermin éq. (22.46)–(22.48)).

**Ressort entre deux atomes.** Deux atomes voisins interagissent par une matrice de force $K$ (3 × 3). Dans le repère de la liaison ($\mathbf{n}$ le long de la liaison, $\mathbf{t}$ dans le plan et perpendiculaire à la liaison, $\mathbf{z}$ normal au plan), elle est diagonale :

$$K = \phi_r\,\mathbf{n}\mathbf{n}^T + \phi_{ti}\,\mathbf{t}\mathbf{t}^T + \phi_{to}\,\mathbf{z}\mathbf{z}^T .$$

- $\phi_r$ : constante radiale (étirement) ; $\phi_{ti}$ : tangentielle dans le plan ; $\phi_{to}$ : tangentielle hors du plan.
- Un jeu de trois constantes par couche de voisins, pour quatre couches : 12 paramètres.

**Couches de voisins du graphène** (calculées par force brute dans `neighbor_shells`) :

| Couche | Nombre | Distance | Sous-réseau |
|---|---|---|---|
| 1 | 3 | $a_{CC}$ = 1,42 Å | autre |
| 2 | 6 | $\sqrt3\,a_{CC}$ = 2,46 Å | même |
| 3 | 3 | $2a_{CC}$ = 2,84 Å | autre |
| 4 | 6 | $\sqrt7\,a_{CC}$ = 3,76 Å | autre |

**Équation du mouvement et matrice dynamique.** $M_i\,\ddot{\mathbf{u}}_i = \sum_j K_{ij}(\mathbf{u}_j - \mathbf{u}_i)$. Avec $\mathbf{u}_i = \mathbf{e}_i/\sqrt{M_i}\,e^{i(\mathbf{k}\cdot\mathbf{r}_i - \omega t)}$, on obtient $\omega^2\mathbf{e} = D(\mathbf{k})\,\mathbf{e}$ (Ashcroft-Mermin éq. (22.57)–(22.58)) avec

$$D_{ii} \mathrel{+}= \frac{K_{ij}}{M_i}, \qquad D_{ij} \mathrel{-}= \frac{K_{ij}\,e^{i\mathbf{k}\cdot\mathbf{d}_{ij}}}{\sqrt{M_iM_j}} \qquad (\mathbf{d}_{ij} = \mathbf{r}_j - \mathbf{r}_i).$$

- Le terme $D_{ii}$ (un terme par liaison) garantit la règle de somme (Ashcroft-Mermin éq. (22.51)) : une translation rigide ne coûte aucune énergie, donc trois fréquences sont nulles en Γ.
- La phase utilise la position réelle des atomes. Une autre convention (position de la maille) donne les mêmes fréquences ; seuls les vecteurs propres changent d'une phase.
- Matrice 6 × 6 hermitienne, diagonalisée par `numpy.linalg.eigh`.
- **Découplage.** Le graphène est plan et symétrique par $z \to -z$ : aucun élément de $D$ ne couple les déplacements dans le plan et hors du plan. Le code diagonalise séparément le bloc hors du plan (2 × 2 : branches ZA et ZO) et le bloc dans le plan (4 × 4), et vérifie que le couplage est nul.

**Masse.** $M_C$ = 12,011 u (masse atomique conventionnelle, IUPAC 2021), dans `core/materials.py`.

## 2. Paramètres

Constantes en $10^4$ dyn/cm (1 dyn/cm = $10^{-3}$ N/m, donc $10^4$ dyn/cm = 10 N/m) :

| | $\phi_r^{(1)}$ | $\phi_r^{(2)}$ | $\phi_r^{(3)}$ | $\phi_r^{(4)}$ | $\phi_{ti}^{(1)}$ | $\phi_{ti}^{(2)}$ | $\phi_{ti}^{(3)}$ | $\phi_{ti}^{(4)}$ | $\phi_{to}^{(1)}$ | $\phi_{to}^{(2)}$ | $\phi_{to}^{(3)}$ | $\phi_{to}^{(4)}$ |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **Wirtz et Rubio 2004** (défaut) | 39,87 | 7,29 | −2,64 | 0,10 | 17,28 | −4,61 | 3,31 | 0,79 | 9,89 | −0,82 | 0,58 | −0,52 |
| Jishi et al. 1993 (comparaison) | 36,50 | 8,80 | 3,00 | −1,92 | 24,50 | −3,23 | −5,25 | 2,29 | 9,82 | −0,40 | 0,15 | −0,58 |

- **Wirtz et Rubio (2004), tableau 3**, colonne « 4NNFC diagonal, fit to GGA » : ajustement des 12 constantes sur leur dispersion ab initio (GGA) du graphène. Les auteurs donnent un écart moyen de 1 % et un écart maximal de 4 % à la dispersion GGA. Ils précisent que « pour un ajustement de très haute précision, une approche aux quatrièmes voisins ne suffit pas ».
- **Jishi et al., *Chem. Phys. Lett.* 209, 77 (1993)** : paramètres classiques, ajustés sur des mesures du graphite. Mêmes valeurs dans le tableau 3 de Wirtz et Rubio (colonne « Ref. [5] ») et dans R. Saito, G. Dresselhaus, M. S. Dresselhaus, *Physical Properties of Carbon Nanotubes* (1998).
- **Pourquoi Wirtz et Rubio par défaut.** Ajustement plus proche du calcul de référence (écart-type de 15,4 cm⁻¹ contre 51,5 cm⁻¹ pour Jishi, tableau 3). De plus, avec les constantes de Jishi, la branche ZA a une fréquence imaginaire près de Γ (section 4).

## 3. Validation

Tests : `python -m pytest tests/test_phonons.py` (19 tests, tous réussis le 28/11/2026).

**Critère de la v2** (fréquence optique en Γ à moins de 10 % de la valeur Raman ; limite de Dulong-Petit) :

| Grandeur | Calcul | Référence | Écart |
|---|---|---|---|
| Mode G (optique dans le plan, Γ), Wirtz-Rubio | 1589,5 cm⁻¹ | pic G ≈ 1580 cm⁻¹ (Ferrari et al., *PRL* 97, 187401, 2006) | +0,6 % |
| Mode G, Jishi | 1588,1 cm⁻¹ | idem | +0,5 % |
| $C_V$ à $10^5$ K | 24,94 J mol⁻¹ K⁻¹ | $3R$ = 24,94 (Dulong et Petit, Kittel p. 117) | < 0,1 % |

**Formules analytiques** (calcul à la main, `guides/v2-phonons.md` section 5.3) : le code les retrouve à $10^{-9}$ près.
- En Γ : $\omega_G^2 = [3(\phi_r^{(1)}+\phi_{ti}^{(1)}) + 3(\phi_r^{(3)}+\phi_{ti}^{(3)}) + 6(\phi_r^{(4)}+\phi_{ti}^{(4)})]/M$ (seules les couches de l'autre sous-réseau sont étirées) et $\omega_{ZO}^2 = 2[3\phi_{to}^{(1)} + 3\phi_{to}^{(3)} + 6\phi_{to}^{(4)}]/M$.
- En K, les couplages A–B hors du plan s'annulent, ZA et ZO sont dégénérés : $\omega^2 = [3\phi_{to}^{(1)} + 9\phi_{to}^{(2)} + 3\phi_{to}^{(3)} + 6\phi_{to}^{(4)}]/M$.

**Comparaison au calcul ab initio** qui a servi à l'ajustement (Wirtz et Rubio, tableau 1, colonne GGA des auteurs, en cm⁻¹) :

| Point | Branche | Modèle | GGA | Écart |
|---|---|---|---|---|
| Γ | ZO | 894,2 | 884 | +1,2 % |
| Γ | LO/TO | 1589,5 | 1569 | +1,3 % |
| M | trois branches hautes dans le plan | 1290,5 ; 1340,5 ; 1355,3 | 1338 ; 1346 ; 1396 (LA, LO, TO) | −3,6 % ; −0,4 % ; −2,9 % |
| M | ZA ; ZO ; TA | 454,5 ; 638,4 ; 599,9 | ≈ 476 ; ≈ 640 ; ≈ 634 (colonnes ambiguës dans l'extraction) | ≈ −5 % ; 0 % ; ≈ −5 % |
| K | ZA = ZO | 543,6 | 535–539 (valeurs DFT du tableau) | ≈ +1 % |
| K | TA ; LO = LA ; TO | 1026,6 ; 1197,4 ; 1346,7 | 994–1004 ; 1220–1246 ; 1289–1371 | ≈ +2,5 % ; ≈ −3 % ; dans l'intervalle |

Le test exige 5 % sur les valeurs non ambiguës. Les écarts de 4 à 5 % viennent du modèle à quatre couches de voisins lui-même, pas du code (contrôle ci-dessous).

**Contrôle indépendant de l'implémentation** (28/11/2026, script hors dépôt) : la matrice de forces dans l'espace réel d'une supermaille périodique 6 × 6, construite avec les mêmes ressorts et diagonalisée directement (sans matrice dynamique ni phase de Bloch), redonne les 216 fréquences du code aux 36 vecteurs d'onde commensurables (dont Γ, M et K), à $4\times10^{-5}$ cm⁻¹ près.

**Autres tests** : matrice hermitienne ; trois fréquences nulles en Γ ; découplage plan/hors plan ; symétries $\omega(\mathbf{k}) = \omega(-\mathbf{k}) = \omega(R_{60°}\mathbf{k})$ ; aucune fréquence négative sur une grille de la zone (Wirtz-Rubio) ; mode G : atomes A et B en opposition ; mode acoustique à grande longueur d'onde : atomes en phase ; déplacements périodiques dans le temps.

**Autres résultats du modèle** (non comparés à une mesure dans ce document) :
- vitesses du son le long de Γ–K (pente des branches acoustiques dans le plan) : 13,7 km/s (TA) et 20,4 km/s (LA) ;
- chaleur spécifique : 1,81 ; 8,78 et 21,18 J mol⁻¹ K⁻¹ à 100, 300 et 1000 K. À 300 K, 35 % de la valeur de Dulong et Petit : beaucoup de modes sont gelés (lien avec le diamant, Kittel fig. 5.11). Une comparaison avec une mesure publiée reste à sourcer.

## 4. Hypothèses et limites

- **Harmonique** : pas de dilatation thermique, pas de collisions entre phonons (conductivité thermique hors du modèle). $C_V$ à volume constant.
- **Quatre couches, tenseurs diagonaux** : pas de termes croisés radial/tangentiel. Wirtz et Rubio montrent qu'un terme non diagonal en 2ᵉ voisin améliore un peu l'accord, et que le croisement LO/TO le long de Γ–M n'est pas reproduit.
- **Branche ZA près de Γ.** Pour une membrane, on attend $\omega_{ZA} \propto k^2$. Le développement du modèle donne $\omega_{ZA}^2 \approx \frac{k^2}{4M}\sum_n N_n\phi_{to}^{(n)}r_n^2$ : la branche n'est quadratique que si cette somme est nulle (invariance par rotation, non imposée par le modèle). Wirtz-Rubio : +0,30 N/m (en unités de $a_{CC}^2$), petite et positive, donc un faible terme linéaire, visible seulement très près de Γ. Jishi : −3,0 N/m, négative, donc fréquences ZA imaginaires près de Γ (test `test_older_parametrisation_has_a_slightly_unstable_za_branch_near_gamma`). La chaleur spécifique compte $|\omega|$ pour ces modes.
- **Chaleur spécifique** : grille régulière de 48 × 48 points $\mathbf{k}$ décalée d'un demi-pas (Γ exclu). La limite de Dulong et Petit ne dépend pas de la grille.
- **Animation** : amplitude arbitraire (normalisée à 1, puis exagérée à l'écran) et temps ralenti (une période dure 2 s). La forme du mode (directions et phases) est exacte.
- **MoS₂ : modèle de phonons non implémenté** (le critère de la v2 porte sur le graphène). Il faudra un modèle publié, avec sa source, pour la monocouche (trois atomes par maille, neuf branches). Fréquences Raman de référence : $E^1_{2g}$ ≈ 384 cm⁻¹ et $A_{1g}$ ≈ 403 cm⁻¹ (Lee et al., *ACS Nano* 4, 2695, 2010).
