# Foffano et al. (2023) — Translation Notes

This document records cross-format verification (PDF text vs. PNG screenshots), discrepancies that needed reconciliation, errors carried over from the original paper, and areas of the translation that benefit from a manual review.

## 1. Source materials used

- **Foffano_et_al__-_2023_-_Conformal_Off-Policy_Evaluation_in_Markov_Decision_Processes.pdf** — the IEEE Xplore version (with Dartmouth Library access banner and IEEE conference page numbering 3087–3094).
- **Foffano-1 through Foffano-9 PNG screenshots** — page-by-page renders of the ArXiv preprint version (arXiv:2304.02574v2, 19 Sep 2023), covering the same paper content. The body text matches the IEEE version essentially line-for-line; only sidebar metadata differs.

The two formats agree on substance throughout. Wherever the PDF text extractor produced a slightly different word order, garbled subscripts, or run-together math symbols, the PNG screenshot was treated as the ground truth — at higher zoom levels, the PNG renders are much more readable than the PDF text stream for math-heavy passages.

## 2. Equation numbering — final reconciled mapping

After a careful page-by-page screenshot pass at full resolution, the authoritative numbering is:

| # | Equation content | Page |
|---|------------------|------|
| (1) | Standard CP coverage bound $1-\alpha \leq \mathbb{P}(Y \in \hat{C}_n(X)) \leq 1-\alpha + \tfrac{1}{n+1}$ | p. 2 |
| (2) | Normalized weights $p_i^w(x,y)$ (piecewise) | p. 3 |
| (3) | Conformalized set $\hat{C}_n(x) := \{y : s(x,y) \leq \text{Quantile}_{1-\alpha}(\hat{F}_n^{x,y})\}$ | p. 3 |
| (4) | Coverage of (3) under Assumption 1 | p. 3 |
| (5) | Coverage with estimated weights, lower bound $1-\alpha-\Delta_w$ | p. 3 |
| (6) | Symmetric (pinball) score function | p. 3 |
| (7) | Double-quantile confidence set | p. 4 |
| (8) | Coverage of (7) under Assumption 1 | p. 4 |
| (9) | In-proof identity for $\{V_{n+1,j} = v_{i,j} \mid E_z\}$ inside the proof of Prop. 3 | p. 4 |
| (10) | Shifted-values + double-quantile confidence set $\hat{C}_n = \hat{C}_{n,0} \cap \hat{C}_{n,1}$ | p. 5 |
| (11) | Monte-Carlo estimator of $\hat{w}(x,y)$ | p. 5 |
| (12) | Expectation form $w(x,y) = \mathbb{E}_{\tau \sim \pi^b}[\prod \pi/\prod \pi^b]$ | p. 5 |
| (13) | Empirical estimator of $\hat{w}(x,y)$ from training data | p. 6 |
| (14) | Gradient-method MSE objective | p. 6 |
| (15) | QIS-Bootstrap baseline confidence set $[\bar{q}_{\alpha_{lo}}, \bar{q}_{\alpha_{hi}}]$ | p. 7 |

Algorithm 1 references "(3) or (7) or (10)" — i.e., the three confidence-set constructions for the three score-function variants. These references are correct as printed.

The translation `Foffano.md` now uses these numbers throughout. An earlier draft mistakenly believed (11) was duplicated and pushed all numbers from (12) onward down by one; that has been corrected.

## 3. Errors and inconsistencies in the original paper (preserved verbatim)

These are *not* OCR artifacts — they exist in the published paper itself.

### 3.1. Notation drift between $\pi_b$ and $\pi^b$

Both forms ("$\pi_b$" with subscript and "$\pi^b$" with superscript) appear in the paper, sometimes in adjacent paragraphs. The superscript form $\pi^b$ dominates and is the canonical form in equations; the subscript $\pi_b$ shows up mostly in inline prose. The translation faithfully reflects this drift rather than normalizing it. They mean the same thing.

### 3.2. Minor typos in the original prose (preserved as written)

- "we use of the weighted exchangeability property" (Section II-B) — should read "make use of".
- "policy than is different" (Section I) — should read "policy that is different".
- "weighted exchengeability" (Section I) — should read "weighted exchangeability". The correct spelling appears elsewhere in the paper.
- "Assume that the conformalized sets (3) are defined using estimated the weights" (Prop. 2) — extraneous "the".
- "in important sampling methods" (Sections IV-B.2 and V) — should read "in importance sampling methods".
- "yields a set $\hat{C}_n(x)$ centered $\bar{q}_{\pi^b}(x) = \ldots$" (Section IV-B) — missing "at" or "on" before $\bar{q}_{\pi^b}$.
- "estimate the $(\alpha_{lo}, \alpha_{hi})$-quantiles" (Section VI-C) — singular/plural mismatch with the surrounding sentence.
- "the term $\mathbf{1}_{\{y = \sum_{t=1}^H r_t\}}$ is going to be 0 most of the times" (Section V-A) — should read "most of the time".
- "there is no coverage guarantees" (Section VI-C) — should read "there are no coverage guarantees".
- "one may try conformalize the QIS-Bootstrap method" (Section VI-D.3) — should read "try to conformalize".

These are left as-is in `Foffano.md` to preserve fidelity. None affect comprehension.

### 3.3. Forward-jumping equation reference

Algorithm 1's step 2 refers to "(3) or (7) or (10)" — i.e., it points back to equation (10) on the prior page. This is correct as printed; just noting it because skim-readers may miss that (10) is the shifted-values formula on page 5 and not something nearby on page 6.

### 3.4. The "$\sqrt{\pi}$" in Proposition 5

The bound $\Delta_w \leq \frac{(M-m)|\mathcal{X}||\mathcal{Y}|\sqrt{\pi}}{2\sqrt{2 \min_{x,y} N(x,y)}}$ uses the mathematical constant $\pi \approx 3.14159$, not the policy $\pi$. Easy to misread given the surrounding context. Faithful to the paper.

### 3.5. Multiply-by-1 step in derivation chain

In Section V-B, the derivation of equation (12) contains the fraction $\frac{P^{\pi^b}_{\tau|X,Y}(\tau|x,y)}{P^{\pi^b}_{\tau|X,Y}(\tau|x,y)}$ — same expression in numerator and denominator. This is intentional; it's an algebraic multiply-by-one step that lets the authors group terms into a joint distribution before recognizing the result as an expectation under $\pi^b$. Preserved verbatim.

## 4. Items reconciled during transcription

These are issues caught and fixed against the screenshot ground truth.

### 4.1. Equation numbering corrections (final pass)

- **Expectation form of $w(x,y)$:** drafted as "(11)" → corrected to **(12)**.
- **Empirical estimator $\hat{w}(x,y)$:** drafted as "(12)" → corrected to **(13)**.
- **Gradient-method MSE:** drafted as "(13)" → corrected to **(14)**.
- **QIS-Bootstrap confidence set:** drafted as "(14)" → corrected to **(15)**.

The previous draft mistakenly thought equation number (11) was used twice on page 5; close inspection of the high-resolution screenshot shows the second instance is actually labeled (12). All downstream references were shifted accordingly.

### 4.2. Section VI-A "two instances" passage

The Environment subsection contains two parameter sets, not one. The introductory sentence "We considered two instances of the inventory environment when evaluating our algorithm" was missing in an early draft; it's now included, matching Figure 4's "Problem Instance 1" / "Problem Instance 2" labels.

### 4.3. Figure captions added

Captions for Fig. 1 (CP pipeline diagram), Fig. 2 (symmetry illustration), Fig. 3 ($M-m$ scaling plot), and Fig. 4 (results) are now included as italicized blocks in the body of `Foffano.md`, faithful to the original captions.

## 5. PDF-extraction artifacts (silently fixed against PNG ground truth)

- **Symbol mangling of $\epsilon$:** PDF extraction sometimes rendered ε as a generic bullet or space, especially in the inventory experiment passage. All instances normalized.
- **Subscript/superscript flattening:** PDF extraction occasionally collapsed $\pi^b$ to "πb" or "π b". All such cases verified against screenshots.
- **Missing math operators:** The PDF stream dropped some $\leq$, $\geq$, $\in$ glyphs (rendering as plain spaces). All restored.
- **Quantile subscripts:** $q_{\alpha_{lo}}$ and $q_{\alpha_{hi}}$ sometimes came through as $q_{\alpha lo}$ or $q\alpha_{hi}$. All normalized.
- **Bibliographic author diacritics:** "Quiñonero-Candela", "Candès", "Karlén", "Szepesvári" — all checked against screenshots and preserved with correct accents.
- **Mathematical decorations in the proof of Prop. 4:** $\check{C}_n$, $\check{F}_n^{x,y}$, $\tilde{P}_{X,Y}^\pi$ (check, check, tilde) preserved as in the original.

## 6. ArXiv vs IEEE version

The two source formats correspond to different versions of the paper:

- **PDF**: IEEE Xplore version (CDC 2023 published proceedings). Page numbers 3087–3094. Includes IEEE banner, copyright stamp, Dartmouth Library access banner.
- **PNGs**: ArXiv preprint v2 (arXiv:2304.02574v2). Includes the arXiv sidebar.

For the body content, the two versions are essentially identical — same equations with same numbers, same propositions, same proofs, same references. The translation uses the body text that is consistent across both formats. Sidebar metadata, page numbers, and the IEEE Xplore footer were dropped as reader-side artifacts.

## 7. Items not transcribed

- **Figure 1, 2, 3, 4 visual content** — the diagrams/plots themselves are figures, not text. The captions are transcribed; the figure bodies are not (this is standard for paper-to-markdown conversion).
- **IEEE sidebar metadata** — the per-page library-access footer and the IEEE conference sidebar were dropped.
- **Page numbers 3087–3094** were dropped.
- **The "Equal contribution" footnote and author affiliations** were retained as a single block at the top.

## 8. Areas worth a manual eye

If `Foffano.md` will be used for a critical purpose (e.g., re-implementation submitted for review, or as the basis of a derived publication), these spots warrant a second look:

1. **Equation (2) — normalized weights.** The piecewise has $w(X_i, Y_i)$ in the numerator for $i \le n$ and $w(x,y)$ for $i = n+1$, with the same denominator $\sum_{j=1}^n w(X_j, Y_j) + w(x,y)$ in both branches. Verified against screenshot.

2. **Equations (7) and (10).** These are the two paper-contribution confidence-set formulas (double-quantile and shifted-values). Both use $1 - \alpha/2$ as the per-side quantile level (not $1 - \alpha$), since the union bound across the two score families allocates $\alpha/2$ to each. Verified.

3. **Proof of Proposition 3** (page 4, top-right). Internal equation labeled (9). The $\delta_{V_{i,j}}$ subscript means the value of the score $V_{i,j}$, not the index. Verified.

4. **Proposition 5's concentration constant.** See item 3.4 above for the $\sqrt{\pi}$ caveat.

5. **The $M^{1/H}, m^{1/H}$ formulas** for convex-mixture policies. Same numerator/denominator structure but `max` vs `min`. Verified via screenshot.

6. **Algorithm 1, step 2 mapping.**
   - pinball (Section VI-B.1) → eq. (3)
   - double-quantile DQ (Section VI-B.2) → eq. (7)
   - shifted-values + DQ, "SV" (Section VI-B.3) → eq. (10)

7. **Pinball score function in Section VI-B.1**: written as $s(x,y) = \max(y - \hat{q}_{\alpha_{hi}}, \hat{q}_{\alpha_{lo}} - y)$ in the experiments section, vs. $s(x,y) = \max(q_{\alpha_{lo}}(x) - y, y - q_{\alpha_{hi}}(x))$ in equation (6) of Section IV-B. These are the same function (max is symmetric in its arguments), just with arguments swapped and circumflexes added in the experiments section to indicate the *estimated* quantiles.

## 9. Summary file scope

`Foffano-summary.md` is implementation-oriented. It includes:

- All equations needed to implement the three CP variants (pinball, DQ, SV).
- All weight-estimation formulas (Monte-Carlo, empirical, gradient).
- The exact Algorithm 1 pseudocode.
- Concentration bound for Proposition 5 (since it informs sample-size design).

It excludes:

- Proofs of Propositions 1, 2, 3, 4, 5.
- The $\Delta_w$ upper-bound *derivation* (only the bound itself is kept).
- The QIS-Bootstrap baseline derivation (kept only as a reference name in the experiments tip-list, since it is the comparison baseline, not part of the proposed algorithms).
- Most of the related-work and discussion prose.

Note on the user's "ISOM-2 / Nehi" filtering instruction: **neither term appears anywhere in this Foffano paper** — the filter therefore had no effect on this summary. Those terms are presumably from one of the other two papers in the user's processing queue, and the summary scope here was determined by general "what does an implementer need" criteria.

## 10. Confidence statement

After this perfection pass:

- All 15 numbered equations match the original paper (verified from screenshots).
- All 5 propositions match (statements verbatim, proofs preserved).
- All 33 references match.
- All 4 figure captions are present.
- Both inventory-problem instances are described.
- Original-paper typos are preserved (Section 3.2) rather than silently corrected.

The transcription is faithful to the paper as published; a reader of `Foffano.md` will encounter the same equations, propositions, and prose as a reader of the original, with the original's quirks intact.
