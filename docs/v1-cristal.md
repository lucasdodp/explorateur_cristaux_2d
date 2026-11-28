# v1 Cristal — réseau, réseau réciproque, zone de Brillouin, diffraction

Code : `core/lattice.py`, `core/materials.py` ; tests : `tests/test_lattice.py` ; panneau : `ui/panels/crystal_panel.py`.
Références : C. Kittel, *Introduction to Solid State Physics*, ch. 1 (structure cristalline) et ch. 2 (réseau réciproque, diffraction).

## 1. Réseau en nid d'abeilles = réseau hexagonal + base de deux atomes

Un cristal est un **réseau de Bravais** (points R = n₁a₁ + n₂a₂, n₁ et n₂ entiers) auquel on attache une **base** d'atomes (Kittel, ch. 1).

Le nid d'abeilles n'est pas un réseau de Bravais : les sites A et B n'ont pas le même environnement (sur un site A, les trois voisins pointent dans un sens ; sur un site B, dans le sens opposé). On le décrit comme le **réseau hexagonal** (|a₁| = |a₂| = a, angle de 60°) avec une **base de deux sites**.

Convention choisie (a = paramètre de maille) :

| Grandeur | Expression |
|---|---|
| a₁ | a (1, 0) |
| a₂ | a (1/2, √3/2) |
| τ_A | (0, 0) |
| τ_B | (a₁ + a₂)/3 = a (1/2, √3/6) |
| premiers voisins de A | δ₁ = τ_B, δ₂ = τ_B − a₁, δ₃ = τ_B − a₂, de longueur a/√3 |

**Choix de convention.** On prend comme longueur de référence le **paramètre de maille a**, et non la distance entre atomes voisins a_CC = a/√3 utilisée par Castro Neto et al. (2009). Raisons : c'est la grandeur mesurée par la diffraction, et c'est la convention de Liu et al. (2013) pour le MoS₂. En v3, les formules de Castro Neto devront être converties (a_CC = a/√3).

**Graphène et MoS₂.** Vu de dessus, le MoS₂ a la même géométrie : Mo sur le site A, deux atomes S (l'un au-dessus, l'autre au-dessous du plan de Mo) sur le site B. La différence essentielle :
- graphène : A = B = C, le cristal a une symétrie d'inversion ;
- MoS₂ : A ≠ B, la symétrie d'inversion est brisée. C'est l'origine du gap au point K (v3 ; Xiao et al., 2012).

## 2. Réseau réciproque

Le réseau réciproque est l'ensemble des vecteurs G tels que e^{iG·R} = 1 pour tout vecteur R du réseau (Kittel, ch. 2). Ses vecteurs primitifs vérifient

  aᵢ · bⱼ = 2π δᵢⱼ.

Kittel donne b₁ = 2π (a₂ × a₃)/(a₁ · a₂ × a₃) ; en 2D on prend a₃ = ẑ. Le code utilise la forme matricielle équivalente : si A a pour lignes a₁ et a₂, et B a pour lignes b₁ et b₂, la condition s'écrit A Bᵀ = 2π I, donc

  B = 2π (A⁻¹)ᵀ.

Avec notre convention : b₁ = (2π/a)(1, −1/√3), b₂ = (2π/a)(0, 2/√3), |b| = 4π/(√3 a). Le réseau réciproque est hexagonal, tourné de 30° par rapport au réseau direct (angle de 120° entre b₁ et b₂).

## 3. Zone de Brillouin

La première zone de Brillouin est la cellule de Wigner-Seitz du réseau réciproque : les points plus proches de Γ que de tout autre G. Pour le réseau hexagonal, c'est un hexagone régulier.

| Point | Expression | Distance à Γ |
|---|---|---|
| Γ | (0, 0) | 0 |
| K (sommet) | (2b₁ + b₂)/3 | 4π/(3a) |
| K′ | −K | 4π/(3a) |
| M (milieu d'un côté) | b₁/2 | 2π/(√3 a) |

Les six sommets s'obtiennent par rotations de 60° de K ; ils sont alternativement de type K et K′ (non équivalents, car ils ne diffèrent pas d'un vecteur G).

## 4. Diffraction

**Condition de Laue.** Il y a un faisceau diffracté quand la variation du vecteur d'onde est un vecteur du réseau réciproque : k′ − k = G (Kittel, ch. 2).

**Cristal 2D en incidence normale.** Le cristal n'est périodique que dans le plan : seule la composante de k′ − k dans le plan doit être égale à G (en 3D, le réseau réciproque d'une monocouche est fait de « tiges » perpendiculaires au plan). La figure de diffraction observée sur l'écran (par exemple en microscopie électronique) est donc l'image du réseau réciproque. Les taches forment des anneaux hexagonaux de distance interréticulaire d = 2π/|G| :
- premier anneau, {10} : d₁₀ = √3 a/2 ;
- deuxième anneau, {11} : d₁₁ = a/2.

**Intensités (approximation cinématique : une seule diffusion).** I(G) ∝ |S(G)|², avec le facteur de structure

  S(G) = Σⱼ fⱼ e^{−iG·τⱼ}.

Avec G = h b₁ + k b₂, on a G·τ_B = 2π(h + k)/3, donc :
- si h + k est multiple de 3, les deux sites diffusent en phase : |S|² = (f_A + f_B)² ;
- sinon : |S|² = f_A² + f_B² − f_A f_B.

**Hypothèse et limite.** On prend fⱼ = Zⱼ (nombre d'électrons sur le site ; pour le MoS₂, f_B = 2 × 16). C'est la valeur du facteur de forme atomique des rayons X à angle nul. Le vrai facteur de forme décroît avec |G|, et n'est pas inclus. Conséquence : avec f constant, le modèle donne pour le graphène un anneau {11} quatre fois plus intense que l'anneau {10}, alors qu'en réalité les facteurs de forme rapprochent ces intensités. **Les positions des taches sont exactes ; les intensités relatives ne sont pas quantitatives.** Une amélioration possible (hors critère) : facteurs de forme tabulés (International Tables for Crystallography, vol. C), avec leur source.

## 5. Paramètres

| Matériau | a | Source |
|---|---|---|
| Graphène | 2,46 Å (= √3 × 1,42 Å) | Castro Neto et al., *Rev. Mod. Phys.* 81, 109 (2009), section II.A |
| MoS₂ | 3,190 Å (GGA, monocouche relaxée) | Liu et al., *Phys. Rev. B* 88, 085433 (2013), tableau II |

Pour le MoS₂, la valeur expérimentale couramment citée est d'environ 3,16 Å (écart d'environ 1 %). Sa source primaire reste à retrouver. On garde 3,190 Å pour rester cohérent avec le modèle de liaisons fortes de Liu et al. utilisé en v3.

## 6. Validation

Critère de la v1 : les taches de diffraction sont conformes aux paramètres de maille publiés. Tests : `python -m pytest tests/test_lattice.py` (18 tests, tous réussis le 28/11/2026).

| Grandeur | Valeur calculée | Valeur attendue | Écart |
|---|---|---|---|
| Graphène, distance C–C a/√3 | 1,420 Å | 1,42 Å (Castro Neto 2009) | < 0,1 % |
| Graphène, \|b\| | 2,949 Å⁻¹ | 4π/(√3 a) | exact |
| Graphène, \|ΓK\| | 1,703 Å⁻¹ | 4π/(3a) | exact |
| Graphène, \|ΓM\| | 1,475 Å⁻¹ | 2π/(√3 a) | exact |
| Graphène, d₁₀ et d₁₁ | 2,130 Å et 1,230 Å | √3 a/2 et a/2 | exact |
| MoS₂, d₁₀ et d₁₁ | 2,763 Å et 1,595 Å | √3 a/2 et a/2 | exact |
| a retrouvé à partir des taches (2 d₁₀/√3 et 2 d₁₁) | 2,460 Å ; 3,190 Å | a publié | exact |

Autres vérifications : aᵢ·bⱼ = 2πδᵢⱼ ; réseau carré (calcul à la main) ; angle de 30° entre réseaux direct et réciproque ; K à égale distance de Γ, b₁ et b₁ + b₂ (sommet de la cellule de Wigner-Seitz) ; formule du facteur de structure pour six réflexions.

**Contrôles indépendants** (28/11/2026) : les mêmes grandeurs, calculées par une autre méthode.
- Zone de Brillouin par force brute : 5000 vecteurs k tirés au hasard ; un point est dans l'hexagone du code exactement quand Γ est le point du réseau réciproque le plus proche (test `test_brillouin_zone_by_brute_force`).
- Diffraction par somme directe des ondes diffusées par chaque atome d'un cristal de 12 × 12 mailles (Kittel éq. (2.18)) : en Δk = G, l'amplitude divisée par le nombre de mailles est égale au facteur de structure S(G) ; loin de tout G, elle s'annule presque (test `test_diffraction_by_direct_sum_over_a_finite_crystal`).
- Hors des tests (script de vérification) : premiers et seconds voisins par force brute ; écart entre lignes atomiques mesuré dans l'espace réel égal à 2π/|G| (Kittel problème 2.1) pour six vecteurs G.

**Outils pour les versions suivantes** (dans `core/lattice.py`) : `k_path` (chemin Γ–M–K–Γ des courbes de dispersion), `uniform_k_grid` (grille régulière de la zone de Brillouin, pour les sommes sur k : chaleur spécifique en v2, densité d'états en v3), `cell_area` (aire de la maille).

**Ce que ces tests ne vérifient pas :** la comparaison avec une figure de diffraction **mesurée**. Les anneaux du graphite (d₁₀₀ ≈ 2,13 Å, d₁₁₀ ≈ 1,23 Å) sont souvent cités, mais il reste à trouver une source primaire avant de les écrire dans le rapport.
