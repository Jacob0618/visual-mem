# Image-generation prompt for the overview figure (Figure 2)

The figure in the paper is drawn in TikZ (`paper_acl/sections_polished/fig_overview.tex`). `overview_reference.png` in
this folder is that figure at 420 dpi. Re-export it after every edit of the TikZ source.

The prompt below asks an image model to redraw the figure with a friendlier finish. It needs the reference image: the
figure is too dense for a text-only description, and without the reference a model changes the layout and misspells the
labels.

How to use it:

- Attach `overview_reference.png` and paste the prompt.
- Check every label and formula of the result against the reference. Image models still misspell small text, the cell
  labels ($\ell_{12}$, $r_{58}$) and the formulas ($v(r)$, $g(r)=\Phi((\tau-v(r))/\sigma)$, $L(r)$). If they come out
  wrong, ask for the same image without any text and type the labels on top in PowerPoint, Figma or Illustrator.
- The plot of the soft gate is data: the curve is $\Phi((0.8-v)/0.1)$ and the three dots sit at $v$ = 0.41, 0.80, 1.00.
  If a model redraws it by hand, paste the plot back from the reference.
- Final size in the paper is 16 cm wide. Export at 3,000 px or wider.

## Prompt

```
Redraw the attached diagram for an NLP conference paper (ACL style) with a friendlier, slightly cartoon finish.

KEEP EXACTLY: the layout, every panel and box, every arrow, and every label (same words, same symbols, same spelling,
same positions). Keep what each colour means: blue cells are user text, gold cells are image descriptions, teal boxes
are model calls (Retrieval LLM, Answer LLM), purple marks the retrieved lines and the rounds that are opened, orange marks what a
base line hides (hatched cells), what the gate adds (cells with an orange outline), the curve of the soft gate with its
bell, and the ranks beyond 40. Keep the white background. Keep the plot of the soft gate exactly as drawn: same axes,
same curve, same bell, same three dots.

CHANGE ONLY THE DRAWING STYLE: softer rounded corners, slightly thicker and friendlier outlines, flat pastel fills, and
cuter versions of the small icons (the receipts with a zigzag bottom edge, the chat bubbles, the round member icons).
The rows of cells in the Global Memory Index and in the Index Visibility Gate stay rows of small squares; the two dashed
vertical lines in the index (L0 and Lmax) stay where they are. The evidence set stays one dark square linked by straight lines to its four member rounds.

DO NOT add text, panels, icons, characters, logos or decorations that are not in the reference. No gradients, no 3D,
no drop shadows, no photorealism. Text stays in one clean sans-serif, dark grey, horizontal, and readable when the
image is printed 16 cm wide.

OUTPUT: 3600 x 2000 px PNG with crisp edges.
```
