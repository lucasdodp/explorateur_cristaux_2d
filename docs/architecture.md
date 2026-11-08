# Architecture du logiciel

Ce document décrit comment le code de l'Explorateur des cristaux 2D est organisé, et pourquoi.

## 1. Trois couches, des dépendances dans un seul sens

```
   ui/  (PyQt6, pyqtgraph)       tests/  (pytest)
        │ affiche                     │ vérifie
        ▼                             ▼
   core/  (NumPy, SciPy : physique pure)
```

- **`core/`** contient toute la physique. Il ne dépend jamais de l'interface (aucun import de Qt, aucun tracé). Chaque modèle peut ainsi être testé et expliqué sans ouvrir de fenêtre.
- **`ui/`** affiche les résultats de `core/` et transmet les choix de l'utilisateur (matériau, température, tension de grille…). Il ne contient **aucune formule** : si un panneau a besoin d'un calcul, ce calcul va dans `core/`, avec un test.
- **`tests/`** vérifie les modèles de `core/` sur des valeurs de référence publiées (les critères de validation de chaque version).

## 2. Organisation des fichiers

```
core/
  units.py        conversions pour l'affichage (J ↔ eV, rad/s ↔ cm⁻¹, m ↔ Å)
  materials.py    données de structure : paramètre de maille, base, masses atomiques (avec sources)
  lattice.py      v1  réseau, réseau réciproque, zone de Brillouin, diffraction
  phonons.py      v2  utilise lattice
  bands.py        v3  utilise lattice
  carriers.py     v4  utilise bands (densité d'états)
  transport.py    v5  utilise carriers (et bands : masse effective)
  device.py       v6  utilise carriers et transport
ui/
  main_window.py  fenêtre principale, onglets, choix du matériau
  state.py        état partagé (matériau, température…), diffusé par des signaux Qt
  panels/         un panneau par version (crystal_panel.py, phonon_panel.py…)
tests/            un fichier de tests par module de core (test_lattice.py…)
docs/             équations, hypothèses et validations de chaque modèle (v1-cristal.md…)
main.py           point d'entrée de l'application
```

L'application est construite par versions successives (v1 Cristal → v6 Transistor). **L'ordre des versions est aussi l'ordre des imports** : un module n'importe que les modules des versions précédentes (`bands.py` importe `lattice.py`, jamais l'inverse).

## 3. Règles de la couche physique (`core/`)

1. **Fonctions pures.** Des tableaux NumPy en entrée, des tableaux en sortie ; pas de variable globale, pas d'effet de bord. Le même appel donne toujours le même résultat.
2. **Résultats regroupés dans de petites `dataclass` figées** (`frozen=True`), par exemple `Lattice(a1, a2, basis, b1, b2)`. Un résultat ne peut pas être modifié par erreur après son calcul.
3. **Unités SI dans tous les calculs.** Les conversions (eV, cm⁻¹, Å) se font seulement à l'affichage, avec `units.py`. Six modèles s'enchaînent : mélanger les unités serait la source d'erreur la plus probable.
4. **Chaque paramètre numérique avec sa source** en commentaire (article, tableau ou équation).
5. **Les paramètres d'un modèle restent dans son module.** `materials.py` ne contient que la structure cristalline ; les constantes de force sont dans `phonons.py`, les paramètres de liaisons fortes dans `bands.py`. Chaque paramètre est ainsi à côté de l'équation qui l'utilise.
6. **Animations.** `core/` calcule la grandeur physique en fonction du temps (par exemple le déplacement des atomes pour un mode de phonon) ; `ui/` fait seulement avancer le temps (`QTimer`).

## 4. Règles de l'interface (`ui/`)

- Chaque panneau lit l'état partagé (`state.py`) et appelle les fonctions de `core/`. Quand l'utilisateur change de matériau, un signal Qt prévient tous les panneaux, qui se mettent à jour.
- Le panneau d'une version n'est construit qu'**après** la validation de son modèle (tests au vert).

## 5. Validation

- Chaque critère de validation d'une version correspond à au moins un test dans `tests/`. La docstring du test cite la valeur de référence et sa source.
- Les tests se lancent avec `python -m pytest`, avant chaque commit.
- Les résultats des validations (valeur calculée, valeur de référence, écart) sont notés dans le document `docs/` de la version.

## 6. Choix volontairement écartés

- Pas de classes abstraites ni de système de modules « pour plus tard » : l'application a six panneaux connus à l'avance.
- Pas de fichiers de configuration ni de base de données : les paramètres sont dans le code, à côté de leurs sources.
- Pas de dossier de composants d'interface réutilisables tant qu'un même composant n'apparaît pas au moins deux fois.

Ces choix gardent le code court et facile à expliquer, et laissent le temps de travail à la physique.
