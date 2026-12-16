// Mise en page d'article sur deux colonnes.
#let article(title: none, authors: (), affiliation: none, abstract: none, keywords: (), body) = {
  set document(title: title, author: authors)
  set page(paper: "us-letter", margin: (x: 0.75in, top: 0.8in, bottom: 0.9in), columns: 2, numbering: "1")
  set columns(gutter: 0.25in)
  set text(font: "New Computer Modern", size: 10pt, lang: "fr", region: "ca")
  set par(justify: true, first-line-indent: 1em, spacing: 0.62em, leading: 0.55em)
  set heading(numbering: "1.1")
  show heading: set text(size: 10pt)
  show heading.where(level: 1): set text(size: 11.5pt)
  show heading.where(level: 1): set block(above: 1.3em, below: 0.7em)
  show heading.where(level: 2): set block(above: 1.1em, below: 0.6em)
  set math.equation(numbering: "(1)")
  show math.equation.where(block: true): set block(above: 0.9em, below: 0.9em)
  set figure(placement: auto)
  show figure.caption: set text(size: 8.5pt)
  show figure.caption: set par(first-line-indent: 0em)
  show figure.caption: set align(left)
  show figure.where(kind: table): set figure.caption(position: top)
  show table: set text(size: 8.5pt)
  show table: set par(justify: false)
  set table(stroke: none, inset: (x: 4pt, y: 2.6pt))
  show link: set text(fill: rgb("#1f4e8c"))

  place(top + center, scope: "parent", float: true, clearance: 1.6em, {
    block(text(size: 17pt, weight: "bold", hyphenate: false, title))
    v(0.5em)
    text(size: 11pt, authors.join([ #h(1.5em) ]))
    linebreak()
    text(size: 9.5pt, style: "italic", affiliation)
  })

  {
    set par(first-line-indent: 0em)
    set text(size: 9.3pt)
    [*Résumé.* #abstract]
    v(0.4em)
    [*Mots-clés :* #keywords.join(", ").]
    v(0.4em)
  }
  body
}

// Filets horizontaux des tableaux.
#let toprule = table.hline(stroke: 0.8pt)
#let midrule = table.hline(stroke: 0.4pt)

// Nombres à la française.
#let num(value, digits: 1, sign: false) = {
  // Le décalage fait arrondir 2,75 à 2,8 comme dans les figures, malgré l'écriture binaire.
  let nudge = if float(value) < 0 { -1e-9 } else { 1e-9 }
  let rounded = calc.round(float(value) + nudge, digits: digits)
  let parts = str(calc.abs(rounded)).split(".")
  let decimals = if parts.len() > 1 { parts.at(1) } else { "" }
  let text = parts.at(0)
  if digits > 0 { text += "," + decimals + "0" * (digits - decimals.len()) }
  if rounded < 0 { "−" + text } else if sign and rounded > 0 { "+" + text } else { text }
}
