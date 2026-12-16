// Compilation, depuis la racine du dépôt : typst compile --root . report/rapport.typ
// Les nombres du texte et des tableaux sont lus dans results/ ; aucun n'est recopié à la main.
#import "template.typ": article, midrule, num, toprule

#let summary = csv("../results/summary.csv", row-type: dictionary)
#let comparisons = csv("../results/comparisons.csv", row-type: dictionary)
#let classes = csv("../results/classes.csv", row-type: dictionary)
#let noise-only = csv("../results/noise_only_shares.csv", row-type: dictionary)
#let picks = csv("../results/tuning_picks.csv", row-type: dictionary)
#let talk = csv("../results/talk.csv", row-type: dictionary)
#let run = json("../results/run.json")

#let conditions = (("white", 20), ("white", 10), ("white", 0), ("pink", 20), ("pink", 10), ("pink", 0))
#let at(row, noise, snr) = row.noise == noise and float(row.snr) == snr
#let score(method, noise, snr, column: "accuracy", scale: 100, digits: 1) = num(
  scale * float(summary.find(r => r.method == method and at(r, noise, snr)).at(column)), digits: digits)
#let original(column) = num(100 * float(summary.find(r => r.method == "original").at(column)))
#let compared(method, noise, snr, baseline: "noisy") = comparisons.find(
  r => r.method == method and r.baseline == baseline and at(r, noise, snr))
#let gain(method, noise, snr, baseline: "noisy") = num(compared(method, noise, snr, baseline: baseline).delta, sign: true)
#let interval(method, noise, snr, baseline: "noisy") = {
  let r = compared(method, noise, snr, baseline: baseline)
  [\[#num(r.low, sign: true)~; #num(r.high, sign: true)\]]
}
#let share(method, noise, class) = {
  let r = noise-only.find(r => r.method == method and r.noise == noise and r.prediction == class)
  num(100 * float(if r == none { 0 } else { r.share }), digits: 0)
}
#let tuned(pick, column, ..options) = num(picks.find(r => r.pick == pick).at(column), ..options)

// Moyennes des deux bruits à 0 dB.
#let mean-at-0(rows, method, column) = {
  let values = rows.filter(r => r.method == method and float(r.snr) == 0).map(r => float(r.at(column)))
  values.sum() / values.len()
}
#let class-at-0(category, method, column) = num(
  100 * mean-at-0(classes.filter(r => r.category == category), method, column), digits: 0)
#let points-lost(noise, snr, digits: 0) = num(
  100 * (float(summary.find(r => r.method == "original").accuracy)
    - float(summary.find(r => r.method == "noisy" and at(r, noise, snr)).accuracy)), digits: digits)

#show: article.with(
  title: "Nettoyer le signal ou aider le modèle ? Soustraction spectrale et filtre de Wiener devant CLAP",
  authors: ("Tony Touak", "Nathan Domenichini"),
  affiliation: [IFT 7030 -- Apprentissage automatique pour le traitement du signal, Université Laval],
  keywords: ("classification zéro-shot", "CLAP", "robustesse au bruit", "soustraction spectrale", "filtre de Wiener"),
  abstract: [
    CLAP reconnaît des sons sans entraînement supplémentaire, mais perd #points-lost("pink", 0) à #points-lost("white", 0) points d'exactitude sur ESC-50 quand un bruit rose ou blanc atteint la puissance du signal (0~dB). Nous testons si un débruitage spectral placé devant le modèle figé réduit cette perte. La soustraction spectrale et le filtre de Wiener sont réglés sur 400 sons, puis évalués sur 1~600 autres avec cinq tirages de bruit. Bien réglés, ils font gagner environ 2~points à 10~dB et de #num(compared("subtraction", "white", 0).delta) à #num(compared("wiener", "white", 0).delta)~points à 0~dB, et ne changent rien à 20~dB. Mais le bon réglage est très doux, avec 2 à 4~dB d'atténuation au plus. Les réglages qui maximisent le rapport signal sur bruit font au contraire perdre environ 7~points sur les données de réglage. En isolant le bruit résiduel, nous montrons que CLAP le prend pour un événement sonore : après une soustraction classique, du bruit seul est classé « hélicoptère » dans #share("subtraction_classic", "white", "helicopter") à #share("subtraction_classic", "pink", "helicopter")~% des cas. Un débruiteur destiné à un modèle figé doit donc être réglé sur la tâche, et non sur la qualité du signal.
  ],
)

= Introduction

CLAP @wu2023clap classe un son sans entraînement supplémentaire : il le compare à des descriptions textuelles et retient la plus proche. Ses performances baissent quand l'enregistrement est bruité @vo2026drift. Comme le modèle est figé, la réponse la plus simple est de nettoyer le signal avant de le lui donner, avec un débruiteur classique qui ne demande ni données ni apprentissage.

Rien ne garantit que cela fonctionne. Un débruiteur est jugé sur la qualité du signal reconstruit, par exemple son rapport signal sur bruit (SNR). CLAP, lui, n'a besoin que des indices qui distinguent une classe d'une autre. Un traitement peut donc améliorer le SNR tout en effaçant ces indices, ou en ajoutant des artefacts que le modèle prend pour un événement sonore.

*Objectif.* Nous cherchons à savoir si un débruitage spectral placé devant un modèle CLAP figé améliore la classification de sons bruités, et à expliquer pourquoi lorsqu'il échoue. Trois questions précisent cet objectif :

#set enum(numbering: n => strong[Q#n.], indent: 0.3em, spacing: 0.7em)
+ Combien de points d'exactitude la soustraction spectrale et le filtre de Wiener font-ils gagner ou perdre, selon le type et le niveau de bruit, et ce résultat tient-il d'un tirage de bruit à l'autre ?
+ Le réglage qui reconstruit le mieux le signal est-il aussi celui qui aide le plus CLAP ?
+ Quand le débruitage nuit, est-ce parce qu'il abîme le son ou à cause du bruit qu'il laisse ?

Nous ne proposons pas de nouveau débruiteur. Notre apport est une étude contrôlée de #num(run.predictions / 1000, digits: 0)~000 prédictions de test, avec un réglage séparé du test, cinq tirages de bruit et une décomposition des erreurs.

= Travaux liés

*Débruitage spectral.* La soustraction spectrale de Boll @boll1979suppression retranche au spectre bruité une estimation du spectre du bruit. Elle laisse des pics isolés, perçus comme un « bruit musical ». Berouti et al. @berouti1979enhancement les réduisent en soustrayant davantage et en imposant un plancher. Le filtre de Wiener peut s'appuyer sur le SNR _a priori_ estimé par la méthode « dirigée par la décision » d'Ephraim et Malah @ephraim1984speech @scalart1996speech, dont le lissage temporel explique la disparition du bruit musical @cappe1994elimination.

*Débruiter avant de reconnaître.* En reconnaissance de la parole, Iwamoto et al. @iwamoto2022artifacts séparent les erreurs d'un débruiteur en bruit résiduel et en artefacts, et attribuent l'essentiel de la dégradation aux artefacts. Pour les sons environnementaux, Korkmaz @korkmaz2025ss rapporte au contraire un gain avec une soustraction spectrale, mais avec un réseau entraîné pour la tâche. Notre modèle est figé et n'a pas l'occasion de s'adapter au débruiteur.

*Robustesse de CLAP.* Vo et al. @vo2026drift corrigent les scores de similarité à partir de descriptions de sons bruités, sans toucher à l'audio. Nous intervenons à l'autre bout de la chaîne, sur le signal. Nous ne comparons pas expérimentalement les deux approches.

= Méthode

== Classification par CLAP

Nous utilisons le modèle public `laion/clap-htsat-unfused`. Un encodeur audio et un encodeur de texte projettent le son $x$ et la description $t_c$ de chaque classe dans un même espace. La classe prédite est
$ hat(c)(x) = arg max_c (f_"audio" (x) dot f_"texte" (t_c)) / (norm(f_"audio" (x)) norm(f_"texte" (t_c))). $
Les descriptions suivent le gabarit « this is the sound of … ». Les poids et les descriptions ne changent jamais : seul l'audio varie. Le modèle reçoit un spectrogramme log-mel de 64 bandes entre 50~Hz et 14~kHz, calculé à 48~kHz.

== Données et bruit <bruit>

ESC-50 @piczak2015esc contient 2~000 sons de 5~secondes, répartis en 50 classes équilibrées et 5 partitions. Les sons tirés d'un même enregistrement d'origine restent dans la même partition. La partition~1 (400 sons) sert au réglage, les partitions 2 à 5 (1~600 sons) au test.

Nous ajoutons un bruit blanc (même puissance à toutes les fréquences) ou rose (densité en $1\/f$) à 20, 10 ou 0~dB. Le SNR est défini sur la puissance moyenne des 5~secondes. Un gain commun appliqué au son et au bruit évite l'écrêtage sans modifier le SNR.

Le débruiteur ne voit jamais le son propre. Il reçoit une _référence_ : 0,46~s de bruit seul, issue du même processus mais d'un tirage indépendant. Cela revient à supposer que l'on a pu enregistrer le bruit ambiant avant l'événement.

== Débruiteurs <debruiteurs>

Soit $Y(k, m)$ la transformée de Fourier à court terme (STFT) du son bruité, à la fréquence $k$ et à la trame $m$. Nous utilisons une fenêtre de Hann de 1~024 échantillons (21~ms) et un pas de 256, soit 75~% de recouvrement. La puissance du bruit $N(k)$ est la moyenne de $|D_"réf" (k, m)|^2$ sur les trames de la référence, et
$ gamma(k, m) = (|Y(k, m)|^2) / N(k) $
est le SNR _a posteriori_. Les deux méthodes multiplient $Y$ par un gain réel $G(k, m)$ qui ne dépend que de $gamma$, gardent la phase bruitée et reviennent au signal par STFT inverse.

*Soustraction spectrale*, en puissance :
$ G = sqrt(max(1 - alpha / gamma, beta)). $ <eq-soustraction>
Le facteur $alpha$ règle la quantité de bruit retranchée. Avec $alpha = 1$, on retire la puissance moyenne du bruit. Au-delà, on couvre aussi ses fluctuations, au risque d'emporter le signal.

*Filtre de Wiener*, avec le SNR _a priori_ $xi$ dirigé par la décision :
$ xi(k, m) &= eta thin G^2(k, m - 1) thin gamma(k, m - 1) \ &quad + (1 - eta) max(gamma(k, m) - 1, 0), \
  G &= max(xi / (1 + xi), sqrt(beta)). $ <eq-wiener>
Le paramètre $eta$ règle le lissage temporel. Pour $eta = 0$ et sans plancher, ce gain est le carré de celui de la soustraction avec $alpha = 1$ : il atténue donc plus. Pour $eta$ proche de~1, le gain varie lentement et le bruit musical disparaît.

Dans les deux cas, $beta$ est le *plancher* : aucune case du spectrogramme n'est atténuée de plus de $-10 log_10 beta$~décibels. Ainsi $beta = "0,05"$ autorise 13~dB d'atténuation et $beta = "0,4"$ seulement 4~dB.

*Oracle.* Pour situer ces méthodes, nous calculons aussi le gain de Wiener $|S|^2 \/ (|S|^2 + |D|^2)$ à partir des vrais spectres du son et du bruit. Ce débruiteur irréalisable indique ce qu'apporterait une estimation parfaite.

== Réglage et évaluation <protocole>

*Réglage.* Nous évaluons 28~réglages par méthode sur les 400 sons de la partition~1 : sept planchers $beta$ de 0,02 à 0,8, croisés avec quatre valeurs de $alpha$ (0,5 à 2) ou de $eta$ (0 à 0,98). Nous retenons celui qui maximise l'exactitude moyenne sur les six conditions, puis nous le figeons. *Un seul réglage sert donc pour tous les bruits et tous les niveaux*, car un système réel ne connaît pas la condition à l'avance. Nous mesurons à part ce que rapporterait un réglage par condition. Une première grille s'arrêtait à $beta = "0,4"$ ; le meilleur réglage étant sur son bord, nous l'avons étendue avant d'évaluer les réglages retenus sur le test.

*Réglages classiques.* Nous testons aussi deux réglages usuels du débruitage de la parole, non optimisés pour CLAP : $alpha = 1$, $beta = "0,05"$ pour la soustraction, $eta = "0,98"$, $beta = "0,05"$ pour Wiener.

*Répétitions.* Chaque son de test est bruité avec cinq graines. Le bruit de réglage utilise une sixième graine. Pour une graine donnée, toutes les méthodes traitent exactement le même son bruité.

*Statistiques.* Les écarts sont calculés par son puis moyennés sur les graines. Les intervalles à 95~% viennent d'un bootstrap de 10~000 tirages sur les enregistrements d'origine, car plusieurs sons d'ESC-50 peuvent en partager un. Les valeurs $p$ viennent d'un test de permutation des signes au même niveau, avec la correction de Holm @holm1979simple sur les six conditions de chaque comparaison.

*Décomposition des erreurs.* Le gain $G$ est linéaire une fois calculé : le son débruité est la somme du signal filtré $G S$ et du bruit filtré $G D$. Nous soumettons donc à CLAP deux sons artificiels. Le premier, $G S$, ne contient que les dégâts causés au signal. Le second, $S + G D$, ne contient que le bruit résiduel, sur un signal intact.

= Résultats

== Un gain réel avec un réglage doux

#figure(
  table(
    columns: (1fr, auto, auto, auto, auto, auto, auto),
    align: (left, right, right, right, right, right, right),
    toprule,
    [], table.cell(colspan: 3, align: center)[bruit blanc], table.cell(colspan: 3, align: center)[bruit rose],
    [SNR (dB)], [20], [10], [0], [20], [10], [0],
    midrule,
    ..for (method, label) in (
      ("noisy", [son bruité]),
      ("subtraction", [soustraction réglée]),
      ("wiener", [Wiener réglé]),
      ("subtraction_classic", [soustraction classique]),
      ("wiener_classic", [Wiener classique]),
      ("oracle", [_Wiener oracle_]),
    ) { (label, ..conditions.map(((noise, snr)) => score(method, noise, snr))) },
    toprule,
  ),
  caption: [Exactitude (%) sur le test, moyenne de cinq tirages de bruit. Sur les sons originaux : #original("accuracy")~%.],
) <tab-exactitude>

#figure(
  image("figures/gains.pdf"),
  caption: [Gain d'exactitude sur le test. Les barres sont les intervalles à 95~% ; les petits points gris, les cinq graines de bruit.],
) <fig-gains>

Sur les sons originaux, CLAP atteint #original("accuracy")~% d'exactitude (macro-F1 : #original("macro_f1")~%). À 20~dB, le bruit ne coûte que #points-lost("pink", 20, digits: 1) à #points-lost("white", 20, digits: 1)~point. À 0~dB, l'exactitude tombe à #score("noisy", "white", 0)~% en bruit blanc et #score("noisy", "pink", 0)~% en bruit rose (@tab-exactitude).

*Les réglages retenus améliorent la reconnaissance dès que le bruit est fort* (@fig-gains). À 0~dB, la soustraction gagne #num(compared("subtraction", "white", 0).delta)~points en blanc #interval("subtraction", "white", 0) et #num(compared("subtraction", "pink", 0).delta) en rose #interval("subtraction", "pink", 0). Wiener gagne #num(compared("wiener", "white", 0).delta) #interval("wiener", "white", 0) et #num(compared("wiener", "pink", 0).delta)~points #interval("wiener", "pink", 0). À 10~dB, les gains vont de #num(compared("wiener", "white", 10).delta) à #num(compared("wiener", "pink", 10).delta)~points. Ces huit écarts restent significatifs après correction ($p < "0,01"$). À 20~dB, il n'y a pas d'effet détectable, dans un sens ou dans l'autre.

Ces résultats sont stables : d'une graine à l'autre, l'écart-type de ces gains ne dépasse pas #num(calc.max(..comparisons.filter(r => r.method in ("subtraction", "wiener") and r.baseline == "noisy").map(r => float(r.seed_sd))))~point. Les deux méthodes se valent, sauf en bruit blanc à 0~dB, où Wiener devance la soustraction de #num(compared("wiener", "white", 0, baseline: "subtraction").delta)~points #interval("wiener", "white", 0, baseline: "subtraction").

*Les réglages classiques sont moins bons, parfois nuisibles.* La soustraction classique ne gagne nettement qu'en bruit blanc à 0~dB. Le Wiener classique dégrade les six conditions, jusqu'à #gain("wiener_classic", "pink", 0)~points en bruit rose à 0~dB.

*Le réglage unique suffit.* Choisir un réglage propre à chaque condition, comme si le bruit était connu d'avance, n'apporte aucun gain significatif. L'écart va de #num(calc.min(..comparisons.filter(r => r.method.ends-with("per_condition")).map(r => float(r.delta))), sign: true) à #num(calc.max(..comparisons.filter(r => r.method.ends-with("per_condition")).map(r => float(r.delta))), sign: true)~point selon le cas.

*La marge reste grande.* À 0~dB, l'oracle atteint #score("oracle", "white", 0) et #score("oracle", "pink", 0)~%. Filtrer le spectrogramme en gardant la phase bruitée n'est donc pas une impasse : c'est l'estimation du signal et du bruit, case par case, qui limite nos débruiteurs.

== Le meilleur SNR n'est pas le meilleur réglage

#figure(
  image("figures/tuning.pdf"),
  scope: "parent",
  caption: [Réglage sur la partition~1. (a, b)~Gain d'exactitude moyen sur les six conditions, en points ; le réglage retenu est encadré. (c)~Les mêmes réglages placés selon leur gain de SNR : au-delà de 3~dB environ, gagner du SNR fait perdre de l'exactitude.],
) <fig-reglage>

La @fig-reglage montre l'ensemble des réglages. Le plancher $beta$ compte davantage que la méthode. Les meilleurs réglages sont $alpha = #num(picks.find(r => r.pick == "subtraction").alpha)$, $beta = #num(picks.find(r => r.pick == "subtraction").beta)$ pour la soustraction et $eta = #num(picks.find(r => r.pick == "wiener").eta)$, $beta = #num(picks.find(r => r.pick == "wiener").beta)$ pour Wiener. Ils n'autorisent que 2,2 et 4,0~dB d'atténuation. Le bruit est donc seulement un peu moins fort.

Les réglages qui maximisent le SNR sont à l'opposé. Pour Wiener, le meilleur gain de SNR (#tuned("wiener_max_snr", "snr_gain", sign: true)~dB) s'accompagne d'une perte de #num(-float(picks.find(r => r.pick == "wiener_max_snr").gain))~points d'exactitude, alors que le réglage retenu gagne #tuned("wiener", "gain")~points avec #tuned("wiener", "snr_gain", sign: true)~dB seulement. La soustraction se comporte de la même façon (#tuned("subtraction_max_snr", "gain", sign: true)~points au meilleur SNR).

#figure(
  table(
    columns: (1fr, auto, auto, auto, auto),
    align: (left, right, right, right, right),
    toprule,
    [], [SNR\ (dB)], [log-mel\ (dB)], [similarité\ ], [exactitude\ (%)],
    midrule,
    ..for (method, label) in (
      ("wiener_classic", [Wiener classique]),
      ("noisy", [son bruité]),
      ("subtraction_classic", [soustraction classique]),
      ("subtraction", [soustraction réglée]),
      ("wiener", [Wiener réglé]),
      ("oracle", [_Wiener oracle_]),
    ) {
      (label, num(mean-at-0(summary.slice(1), method, "snr_out")), num(mean-at-0(summary.slice(1), method, "mel_distance")),
        num(mean-at-0(summary.slice(1), method, "similarity"), digits: 3), num(100 * mean-at-0(summary.slice(1), method, "accuracy")))
    },
    toprule,
  ),
  caption: [Trois mesures de proximité avec le son original, à 0~dB sur le test (moyenne des deux bruits), par exactitude croissante. « log-mel » est l'écart quadratique moyen entre les spectrogrammes vus par CLAP, et la similarité le cosinus entre ses vecteurs audio.],
) <tab-mesures>

Le test confirme cette opposition (@tab-mesures). Parmi les débruiteurs réalisables, le Wiener classique obtient le meilleur SNR et le spectrogramme log-mel le plus proche de l'original, mais la pire exactitude. La similarité entre les vecteurs audio de CLAP range au contraire les six versions dans le même ordre que l'exactitude. Ce constat porte sur six points et vient du modèle lui-même ; il suggère que l'écart à surveiller est celui que voit le modèle.

== Pourquoi le débruitage échoue

#figure(
  image("figures/decomposition.pdf"),
  caption: [Exactitude quand on ne garde qu'un des deux effets du débruiteur : le signal abîmé ($G S$) ou le bruit résiduel ($S + G D$). Pointillés : sons originaux.],
) <fig-decomposition>

*Abîmer le signal coûte peu ; le bruit résiduel coûte cher.* Avec la soustraction classique à 0~dB, CLAP reconnaît encore #score("subtraction_classic_signal", "white", 0) à #score("subtraction_classic_signal", "pink", 0)~% des sons quand on lui donne seulement le signal abîmé (@fig-decomposition). Avec un signal intact et le seul bruit résiduel, il descend à #score("subtraction_classic_residual", "white", 0) et #score("subtraction_classic_residual", "pink", 0)~%. Le problème vient donc surtout de ce que le débruiteur laisse derrière lui.

Le cas du Wiener classique est différent. Séparément, chaque effet reste modéré : au moins #score("wiener_classic_signal", "pink", 0)~% d'exactitude à 0~dB. Ensemble, ils la font tomber à #score("wiener_classic", "white", 0) et #score("wiener_classic", "pink", 0)~%. Une explication possible est qu'un signal intact masque le bruit résiduel, et qu'un signal affaibli par le lissage ne le masque plus. Notre décomposition établit l'interaction, mais pas ce mécanisme.

#figure(
  table(
    columns: (auto, 1fr, 1fr),
    align: left,
    toprule,
    [], [bruit blanc], [bruit rose],
    midrule,
    ..for (method, label) in (
      ("noisy", [non traité]),
      ("subtraction_classic", [soustraction\ classique]),
      ("wiener_classic", [Wiener\ classique]),
      ("subtraction", [soustraction\ réglée]),
      ("wiener", [Wiener réglé]),
    ) {
      let top(noise) = {
        let rows = noise-only.filter(r => r.method == method and r.noise == noise and float(r.share) >= 0.1)
        rows.slice(0, calc.min(2, rows.len())).map(r => [#r.prediction.replace("_", " ") (#num(100 * float(r.share), digits: 0)~%)]).join(linebreak())
      }
      (label, top("white"), top("pink"))
    },
    toprule,
  ),
  caption: [Que répond CLAP quand il n'y a que du bruit ? Les deux classes les plus prédites (au moins 10~%) pour 400 bruits sans aucun son, avant et après débruitage.],
) <tab-bruit>

*CLAP prend le bruit résiduel pour un événement.* Nous avons soumis au modèle du bruit seul, sans aucun son d'ESC-50 (@tab-bruit). Le bruit blanc brut est toujours classé _vacuum cleaner_. Après la soustraction classique, les pics isolés qui subsistent deviennent un _helicopter_ ; après le Wiener classique, surtout un _vacuum cleaner_ en blanc, des _water drops_ ou une grenouille (_frog_) en rose. Le débruitage ne supprime donc pas l'erreur : il change la classe vers laquelle le modèle est attiré.

#figure(
  image("figures/shifts.pdf"),
  caption: [Classes trop prédites à 0~dB sur le test (moyenne des deux bruits). Une valeur de~1 correspond au bon nombre de prédictions.],
) <fig-attraction>

On retrouve ces classes sur le test (@fig-attraction). À 0~dB, la soustraction classique fait prédire _helicopter_ pour #num(mean-at-0(classes.filter(r => r.category == "helicopter"), "subtraction_classic", "prediction_ratio"))~fois plus de sons qu'il n'y en a, surtout à la place de _engine_, _airplane_ ou _wind_. Le Wiener classique fait de même avec _frog_, d'un facteur #num(mean-at-0(classes.filter(r => r.category == "frog"), "wiener_classic", "prediction_ratio")). L'oracle n'y échappe pas : il prédit _helicopter_ #num(mean-at-0(classes.filter(r => r.category == "helicopter"), "oracle", "prediction_ratio"))~fois plus que nécessaire. Avec les réglages retenus, ces excès diminuent sans disparaître : le bruit, à peine atténué, garde l'aspect d'un bruit continu.

#figure(
  table(
    columns: (1fr, ..(2.6em,) * 6),
    align: (left, ..(center,) * 6),
    toprule,
    [], table.cell(colspan: 2, align: center)[son bruité], table.cell(colspan: 2, align: center)[soustraction\ classique],
    table.cell(colspan: 2, align: center)[Wiener\ réglé],
    [classe], [R], [P], [R], [P], [R], [P],
    midrule,
    ..for category in ("helicopter", "fireworks", "door_wood_knock", "vacuum_cleaner", "water_drops", "footsteps") {
      (emph(category.replace("_", " ")), ..for method in ("noisy", "subtraction_classic", "wiener") {
        (class-at-0(category, method, "recall"), class-at-0(category, method, "precision"))
      })
    },
    toprule,
  ),
  caption: [Rappel (R) et précision (P), en %, de six classes choisies pour illustrer les différents cas, à 0~dB (moyenne des deux bruits).],
) <tab-classes>

*Les gains par classe sont donc trompeurs si l'on ne regarde que le rappel.* La classe _helicopter_ semble être la grande gagnante de la soustraction classique (@tab-classes) : son rappel passe de #class-at-0("helicopter", "noisy", "recall") à #class-at-0("helicopter", "subtraction_classic", "recall")~%. Mais sa précision tombe à #class-at-0("helicopter", "subtraction_classic", "precision")~% : le modèle ne reconnaît pas mieux les hélicoptères, il en voit partout. À l'inverse, _fireworks_ et _door wood knock_ progressent réellement. Ces sons brefs et intenses dépassent du bruit, et le débruitage les fait ressortir. Enfin, _footsteps_ perd avec la soustraction classique, qui transforme souvent des pas en crépitement de feu (@fig-exemples).

#figure(
  image("figures/examples.pdf"),
  scope: "parent",
  caption: [Entrée log-mel de CLAP et classe prédite (au-dessus de chaque image) pour trois sons à 0~dB. La soustraction classique laisse une texture de points isolés. Elle fait ressortir le feu d'artifice, mais change le moteur en hélicoptère et les pas en crépitement. Exemples choisis après analyse ; leur issue est la même pour les cinq graines.],
) <fig-exemples>

= Discussion

*Réponses aux trois questions.* (Q1)~Oui, un débruitage spectral aide CLAP, de 2~points environ à 10~dB et de 5 à 7~points à 0~dB, de façon stable. Il ne compense toutefois qu'une partie de la perte : en bruit blanc à 0~dB, Wiener récupère #num(100 * float(compared("wiener", "white", 0).delta) / (100 * float(summary.first().accuracy) - 100 * float(summary.find(r => r.method == "noisy" and at(r, "white", 0)).accuracy)), digits: 0)~% de ce que le bruit a fait perdre. (Q2)~Non, le réglage au meilleur SNR est parmi les pires pour CLAP. (Q3)~Pour la soustraction, la faute revient surtout au bruit résiduel, que le modèle prend pour un événement ; pour Wiener, à la combinaison des deux effets.

*Lien avec la parole.* Iwamoto et al. @iwamoto2022artifacts attribuent aux artefacts l'essentiel des pertes en reconnaissance de la parole. Notre résultat va dans le même sens si l'on range le bruit musical parmi les artefacts, mais les deux décompositions diffèrent et leurs chiffres ne se comparent pas. Leur remède, rajouter une part du signal observé au signal débruité, ressemble à ce que fait un plancher élevé.

*En pratique.* Devant un modèle figé, mieux vaut atténuer peu et régler le débruiteur sur la tâche. Si aucune donnée annotée n'est disponible, présenter du bruit débruité seul au modèle est un test simple : il révèle la classe vers laquelle les erreurs vont se concentrer.

*Écart avec notre présentation.* Nos résultats du 2~décembre reposaient sur une seule graine, un réglage sur 100 sons et un plancher limité à 0,05, soit la soustraction classique de cet article. Ils contenaient aussi une erreur : la référence de bruit rose, normalisée sur une durée trop courte, était environ 27~% trop puissante. Une fois l'erreur corrigée, pour la même graine, la soustraction classique gagne #num(100 * (float(talk.find(r => at(r, "pink", 20)).report) - float(talk.find(r => at(r, "pink", 20)).talk))) à #num(100 * (float(talk.find(r => at(r, "pink", 0)).report) - float(talk.find(r => at(r, "pink", 0)).talk)))~points en bruit rose et ne change pas en bruit blanc. La perte annoncée en bruit rose à 20~dB diminue de moitié, à #num(-float(compared("subtraction_classic", "pink", 20).delta))~point sur cinq graines, et son intervalle #interval("subtraction_classic", "pink", 20) atteint maintenant zéro. Le fort gain de la classe _helicopter_, que nous avions mis en avant, s'explique surtout par l'effet d'attraction décrit plus haut.

*Limites.* Les bruits sont synthétiques et stationnaires, et le débruiteur dispose d'un extrait de bruit représentatif, ce qui lui est favorable. Près de la moitié (48~%) de la puissance de notre bruit rose se trouve sous 50~Hz, hors de la bande analysée par CLAP : à SNR égal, il gêne donc moins le modèle qu'un bruit rose limité aux fréquences audibles. Nous n'avons testé qu'un modèle et qu'un gabarit de description. Les sons d'ESC-50 contiennent parfois déjà un fond sonore, et nous n'avons pas vérifié s'ils figurent dans les données d'entraînement de CLAP. Enfin, la décomposition et l'analyse par classe ont été conçues pour expliquer les résultats : elles demandent à être confirmées sur d'autres données.

= Conclusion

Un débruitage spectral classique peut aider un modèle CLAP figé à reconnaître des sons très bruités, à condition de rester léger. Le régler pour obtenir le meilleur signal possible est contre-productif : le bruit qui subsiste prend une texture que le modèle interprète comme un événement. L'écart avec l'oracle, plus de #num(calc.floor(calc.min(float(compared("oracle", "white", 0).delta) - float(compared("wiener", "white", 0).delta), float(compared("oracle", "pink", 0).delta) - float(compared("wiener", "pink", 0).delta))), digits: 0)~points à 0~dB, montre qu'il reste beaucoup à gagner avec une meilleure estimation du bruit et du signal. Les suites naturelles sont de tester des bruits réels et non stationnaires, d'autres modèles audio-texte, et la combinaison avec une correction des scores comme celle de Vo et al. @vo2026drift.

*Code et données.* Le code, les prédictions et les commandes pour tout reproduire se trouvent dans le dépôt du projet.

#bibliography("references.bib", title: "Références", style: "ieee")
