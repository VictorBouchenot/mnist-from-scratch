# MNIST à la main : le même chiffre, quatre pixels plus loin

Un réseau dense écrit en NumPy reconnaît 97,74 % des chiffres du test MNIST dans leur position d'origine. Déplacez chaque image de quatre pixels vers la droite : il n'en reconnaît plus que 34,66 %. Effacer ces quatre dernières colonnes sans déplacer le chiffre change peu le résultat : 97,68 %. Le problème vient-il seulement de ce qui sort du cadre ?

![Précision selon le déplacement horizontal : trois modèles, moyenne et min–max de trois entraînements](figures/decalages.png)

## Trois modèles, le même test

| Test | Linéaire | Réseau standard | Réseau entraîné avec décalages |
|---|---:|---:|---:|
| Images d'origine | 92,25 % | 97,74 % | 96,76 % |
| Quatre colonnes de droite effacées, sans déplacement | 92,03 % | 97,68 % | 96,80 % |
| Déplacement de 4 pixels à droite | 23,91 % | 34,66 % | 95,80 % |

Sur **8 351 images** déjà noires dans les quatre colonnes de droite, déplacer le chiffre ne supprime aucun pixel non nul. Le réseau standard passe tout de même de **97,72 % à 33,12 %**. Une couche dense applique un poids différent à chaque position de l'image : la même forme décalée n'arrive plus aux mêmes poids. L'entraînement sur des chiffres décalés récupère **61,14 points** sur le test à +4 px et coûte **0,98 point** sur les originaux (écarts calculés avant arrondi).

![Le chiffre 1 de l'exemple index 2 : prédit 1 avant déplacement et 7 après](figures/exemple.png)

L'illustration est le premier exemple du sous-ensemble sans perte classé correctement avant déplacement et incorrectement après, pour la graine 2026. Ce choix montre une erreur, pas sa fréquence.

## Protocole

- Les 60 000 images d'entraînement officielles sont divisées une fois en 55 000 pour l'entraînement et 5 000 pour la validation (graine 511). L'ensemble officiel de 10 000 images sert aux mesures finales. La validation est lue à chaque époque, sans arrêt anticipé ni sélection de modèle.
- Le modèle linéaire a une couche affine 784 → 10. Les deux réseaux denses ont 784 → 128 → 64 → 10 avec ReLU dans les couches cachées. Entropie croisée calculée via des logits stabilisés, rétropropagation explicite, descente de gradient par lots de 128 avec momentum 0,85, 12 époques, taux initial 0,045 multiplié par 0,86 à chaque époque.
- Pour les graines 2026, 2027 et 2028, les deux réseaux denses partent des mêmes poids et voient les mêmes lots dans le même ordre. Seul le réseau augmenté voit une translation aléatoire entière entre −4 et +4 px sur chaque axe pour chaque image et chaque époque, avec remplissage noir et sans bouclage. À l'évaluation, chaque déplacement part de l'image originale.
- Le graphique montre la moyenne et la plage min–max des trois répétitions, pas un intervalle de confiance. Le contrôle de rognage efface exactement les pixels que le déplacement à droite ferait sortir du cadre, sans déplacer le reste. Les axes sont mesurés séparément. Le sous-ensemble sans perte est sélectionné sur la présence de pixels, pas sur les prédictions.
- Il s'agit d'un test de robustesse au sein de MNIST, dans une plage de déplacements connue et vue par le réseau augmenté. Les trois graines mesurent la variation d'entraînement, pas celle entre jeux de données. Cela ne valide ni d'autres écritures ni des transformations hors plage.

## Reproduire

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python experience.py
python figures.py
python -m unittest discover -s tests -v
```

Les quatre fichiers IDX sont téléchargés au premier usage, puis vérifiés par SHA-256, taille et en-tête. `results/entrainement.csv` contient les pertes et les comptes de validation par époque. `results/decalages.csv` donne 153 comptes de test (17 déplacements × 3 modèles × 3 graines). `results/rognage.json` contient le contrôle et le sous-ensemble sans perte. `results/exemple.json` identifie le chiffre illustré. Les résultats du dépôt sont ceux de l'environnement épinglé dans `requirements.txt` ; une autre implémentation BLAS peut faire varier les arrondis lors du calcul.

## Sources

- [MNIST : description et format IDX (CVDF)](https://github.com/cvdfoundation/mnist), fichiers via le [miroir OSSCI](https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz).
- LeCun, Bottou, Bengio et Haffner (1998), [Gradient-Based Learning Applied to Document Recognition](https://proceedingsoftheieee.ieee.org/gradient-based-learning-applied-to-document-recognition/). Les scores ci-dessus viennent des expériences de ce dépôt, pas de l'article.
