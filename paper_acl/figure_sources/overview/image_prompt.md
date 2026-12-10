# Image-generation prompt for the overview figure (Figure 2)

The figure in the paper is drawn in TikZ (`paper_acl/sections_polished/fig_overview.tex`). The prompts below ask an image
model for the same figure in a friendlier, slightly cartoon look. They follow the layout, labels and colours of the TikZ
version, so either version fits the caption in `01_intro.tex`.

How to use them:

- Most reliable: give the model `overview_reference.png` (the TikZ figure, in this folder) together with Prompt R. A
  reference image fixes the layout and the wording, and the model only changes the drawing style.
- Image models still misspell small text. Prompt A (no reference image) is worth trying with a model that renders text
  well; check every label against the list in the prompt. If labels come out wrong, use Prompt B (no text) and type the
  labels on top in PowerPoint, Figma or Illustrator.
- Prompt C gives only the two robot icons. They can replace the TikZ robots with `\includegraphics` and leave the rest
  of the figure as vector graphics.
- Final size in the paper is 16 cm wide. Export at 3,000 px or wider and keep the smallest text at 6.5 pt or more at
  that size.
- The colours are the ones of the data figures: blue = similarity retrieval, vermillion and orange = the two modules,
  green = found, grey = what every method shares.

## Prompt R: restyle the reference image

Attach `overview_reference.png`.

```
Redraw the attached diagram for an NLP conference paper (ACL style) in a friendlier, slightly cartoon flat-vector look.

KEEP EXACTLY: the layout, every panel, every arrow, and every label (same words, same spelling, same positions, same
reading order from left to right). Keep the colour of each part: vermillion #D55E00 for the Global Memory Index and the
selector, orange #E69F00 for the Index Visibility Gate, blue #0072B2 for similarity retrieval, green #009E73 for check
marks, grey for raw memory and the reader. Keep the white background.

CHANGE ONLY THE DRAWING STYLE: softer rounded panels with pastel fills, slightly thicker and friendlier outlines, and
cuter versions of the same small icons (the two robots with round eyes and a smile, the receipts with a zigzag bottom
edge, the chat bubbles, the sticky note, the magnifying glass, the round glasses of the reader robot). The selector
robot and the reader robot may be a little larger. All icons share one line weight and look like one family.

DO NOT add text, panels, icons, logos or decorations that are not in the reference. No gradients, no 3D, no drop
shadows, no photorealism. Text stays in one clean sans-serif, dark grey, horizontal, and readable when the image is
printed 16 cm wide.

OUTPUT: 3600 x 1600 px PNG with crisp edges.
```

## Prompt A: full figure with labels

```
Create a clean, friendly overview diagram for an NLP conference paper (ACL style). Wide landscape canvas,
aspect ratio 12:5, pure white background.

STYLE
- Flat vector illustration, like a polished Figma or Keynote diagram: rounded rectangles, thin dark-grey outlines,
  soft pastel fills. No gradients, no 3D, no drop shadows, no photorealism, no textures.
- Slightly cartoon and cute, kept at the level of small icons: two small friendly robots with round eyes and a little
  smile, paper receipts with a zigzag bottom edge, chat bubbles, small index cards. All icons share one line weight
  and look like one family.
- Generous white space, everything aligned to a grid, one reading direction: left to right.
- Typography: one clean sans-serif (Helvetica or Inter), dark grey #222222, horizontal only, panel titles in bold.
  Render every label exactly as written in quotes below. Add no other words, numbers, logos or watermarks.

PALETTE (use only these colours)
- Vermillion #D55E00 with light fill #FBEDE4: the Global Memory Index and the selector.
- Orange #E69F00 with light fill #FDF4DD: the Index Visibility Gate.
- Blue #0072B2 with light fill #DCEBF5: similarity retrieval only.
- Green #009E73: check marks.
- Grey #666666 outlines with fill #F5F5F5: raw memory and the reader.

LAYOUT: three columns, left to right. A thin grey line with the small label "WRITE TIME" runs above column 1, and one
with "QUESTION TIME" above columns 2 and 3.

COLUMN 1 (about 25% of the width), two stacked panels
1a. Grey panel, title "Raw memory", subtitle "rounds and images, stored unchanged". Inside, a row of six small white
    cards labelled "R12", "R20", "R37", "R44", "R58", "R61". Every card holds a small chat bubble. Cards R12, R37, R58
    and R61 also hold a small receipt icon. Cards R20 and R44 hold no receipt.
1b. Vermillion panel with a round badge "1", title "Global Memory Index", subtitle "one short line per round". Inside,
    one white card with a list of short monospace lines:
      "R12 booked the hotel, Alfama"
      "    img: hotel invoice, 3 nights"
      "R20 museums open on Monday?"
      "R37 dinner at the market hall"
      "    img: restaurant bill"
      "R44 tram 28 or a walking tour?"
      "R58 the D9 summary card"
      "    img: day summary, receipt"
      "R61 taxi to the airport"
      "    img: taxi receipt"
    The "img:" lines are indented and vermillion. A short vermillion arrow points from panel 1a down to panel 1b.

COLUMN 2 (about 47% of the width), two stacked panels
2a. Vermillion panel, title "Locate: a selector reads the whole index".
    Left: a grey user avatar with a speech bubble: "How much did I spend on all receipts from my Lisbon trip?"
    Centre: a small cute vermillion robot holding a magnifying glass, labelled "Selector". An arrow runs from the speech
    bubble to the robot. A vermillion arrow runs from the Global Memory Index panel to the robot, labelled
    "reads every index line, never the images".
    Right: an arrow from the robot to four vermillion chips "R12" "R37" "R58" "R61", the word "opens" above them, and a
    green check mark with "all 4 receipts".
    Bottom row, visually quieter: blue text "Similarity top-4 instead:" followed by four chips "R12" (blue), "R20"
    (faded grey), "R44" (faded grey), "R37" (blue), then a grey cross and "only 2 of the 4".
2b. Orange panel with a round badge "2", title "Index Visibility Gate".
    Left: a horizontal gauge bar from "0" to "1", filled a little more than halfway in orange, with a vertical tick
    marked "τ". Under it the label "index visibility H(h)" and the small grey note
    "share of a round's words that its index line keeps".
    Right: the gauge forks into two lanes. The upper lane, labelled "≥ τ", leads to a white card with a green outline
    and a green check: "Standard path", second line "open the selected rounds". The lower lane, labelled "< τ", leads
    to a white card with an orange outline, title "Widened path", with two rows: a small yellow sticky-note icon next to
    "lightweight reader: longer index lines and notes", and a small blue chip "+40" next to
    "strong reader: also the 40 most similar rounds".
    A short grey arrow labelled "selected rounds" points from panel 2a down to panel 2b.

COLUMN 3 (about 25% of the width), one tall grey panel, title "Read: original rounds", subtitle
"the reader sees the images".
    Top: four white cards with vermillion outlines labelled "R12", "R37", "R58", "R61", each with a chat bubble and a
    receipt icon.
    Middle: an arrow down to a small cute grey robot with round glasses, labelled "Reader", with a speech bubble:
    "Answer: the total of the four receipts: hotel, restaurant, D9 card and taxi."
    Bottom, small grey text: "Descriptions only help to locate evidence. Answers come from the original text and images."
    Two grey arrows run from the "Standard path" card and the "Widened path" card into this panel.

EMPHASIS: panels 1b, 2a and 2b are the contribution of the paper. They have slightly thicker outlines and the only
saturated colours. Everything else stays grey.

OUTPUT: 3600 x 1500 px PNG with crisp edges. Text must stay readable when the image is printed 16 cm wide.
```

## Prompt B: the same figure without text

Use Prompt A and replace its last STYLE item (Typography) and its OUTPUT line with:

```
- Render no text at all. Leave every title, subtitle, label, chip, list line and speech bubble as an empty shape with
  enough room for the text described, so that labels can be typed on top later. Keep the badges "1" and "2" as plain
  filled circles.

OUTPUT: 3600 x 1500 px PNG with crisp edges and a pure white background.
```

## Prompt C: the two robots only

```
Two small mascot icons for a scientific diagram, side by side on a transparent background, flat vector style, thin
dark outline, no gradients, no shadows, no text.
Left: a cute square-headed robot in vermillion #D55E00 with a light fill #FBEDE4, round eyes, a small smile, one
antenna, holding a magnifying glass. It searches a list.
Right: the same robot in neutral grey #666666 with a light fill #F5F5F5, wearing round glasses. It reads documents.
Both robots share proportions and line weight. Each fits a square. 2048 x 1024 px PNG.
```
