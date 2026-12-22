# Rapport final

- `rapport_final.pdf` : version française au format ICASSP, quatre pages références comprises.
- `rapport_final.tex` : document principal à sélectionner sur Overleaf.
- `preambule.tex`, `tableau_*.tex`, `references.bib` : fichiers nécessaires à la compilation.
- `spconf.sty`, `IEEEbib.bst` : gabarit officiel ICASSP 2024, tel que distribué sur le site de la conférence ; le préambule traduit seulement les intitulés (résumé, mots-clés, références).
- `figures/examples.pdf` : source des spectrogrammes affichés en haut de la page 4. Le document recadre l'exemple du moteur parmi trois exemples ; les prédictions et les spectrogrammes ne sont pas modifiés.
- `figures/gains.pdf`, `figures/shifts.pdf`, `figures/tuning.pdf` : illustrations complémentaires issues des résultats conservés, non incluses dans les quatre pages du rapport.

Pour Overleaf, charger ce dossier en conservant `figures/`, choisir `rapport_final.tex` et le compilateur XeLaTeX. Pour une compilation locale, voir le README à la racine du dépôt. Les valeurs des tableaux sont recopiées depuis `results/` : une nouvelle expérience demande de les mettre à jour, ainsi que le texte.
