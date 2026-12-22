# Network generation guide

How to turn the pathway tables of a YARP network search (`pathways.txt` and `pathways_all_ts.txt`) into the interactive reaction-network page, and the rules that page follows. Written 2026-12-21 from the SulfurousAcid network (DMSO, MSIA + OH, H2O, O2 → H2SO3). The same day it was used for a second network, HBL, whose tables have another format: section 12 lists what differed.

Use this guide in two ways: run the existing builder on new tables (sections 1 to 3), or rebuild the page from scratch following the rules (sections 4 to 9).

## 1. What you need

| Item | Where |
|---|---|
| Builder | `helper/network_graph/build_graph.py` |
| Page template | `template.html` in the same folder |
| Input | a folder holding `pathways.txt` and `pathways_all_ts.txt`, as written by the project's `scripts/export_pathways.py` |
| Python | RDKit (YARP's conda env has it). No Graphviz, no JavaScript library. |
| Preview | `firefox --headless --screenshot out.png --window-size=1600,1000 file:///path/reaction_network.html` (CRC has no Playwright) |

The builder writes two files into the output folder: `network_data.json` (species, reactions, routes, layout) and `reaction_network.html` (the template with the data put in; one self-contained file that opens from disk). The output folder is `<folder with pathways.txt>/network_graph` unless a second argument names another one; nothing is written into the package.

The builder and template were first written in `agentic-yarp/SulfurousAcid/results/261221/network_graph/`; that copy writes next to itself and is otherwise the same.

## 2. Run it

```bash
python helper/network_graph/build_graph.py <folder with pathways.txt> [output folder]
# both optional: the tables default to the current folder, the output to <tables folder>/network_graph
```

The package copy is set up for the SulfurousAcid network. For another network, copy the `network_graph` folder into the project, edit the copy as in section 3, and run that copy the same way. If the tables of that project are not in the format of section 4, the parsing has to change too: section 12 is a worked case.

Checked on 2026-12-21 with both sets of SulfurousAcid tables:

| Tables | Rows | Species | Reactions | Routes |
|---|---|---|---|---|
| `results/261221/` (final) | 208 | 94 (79 with S) | 170 | 13 |
| `results/` (interim, 2026-12-11) | 167 | 77 (65 with S) | 132 | 4 |

The build is reproducible: the same tables give the same layout.

## 3. What to change for another network

In `build_graph.py`:

| Name | Meaning | SulfurousAcid value |
|---|---|---|
| `START` | start species, SMILES → name | `CS(C)=O` DMSO, `CS(=O)O` MSIA |
| `PARTNERS` | co-reactants, SMILES → name | `[OH]`, `O`, `[O][O]` |
| `TARGET` | target, SMILES → name | `O=S(O)O` H2SO3 |
| `NAMES` | names shown above the SMILES. Only names that are not in doubt; anything else is shown by formula | SO2, MSA, CH4, … |
| `ALIAS` | one species written two ways in the tables | `O=O` → `[O][O]` |
| `DRAW_AS` | structure drawings only, see section 7 | 11 entries |
| `slot` | where the centre species sit, as fractions of a turn | MSIA 0.5, DMSO 0, H2O 0.25, O2 0.75, OH 0.875 |
| `has_S` test | the "backbone" element. Species with it go on the rings, species without it are the small products on the outer ring | `S` (the search's `seed_element`) |
| `MOVE_COST` | see section 6 | 0.6 |
| `RADII` | ring radii in px | 130, 420, 650, 880, 1110, 1340, +220 for the outer ring |

SMILES for the first three come from the project's `inputs/network.yaml` (`start_species`, `partners`, `targets`). Write them exactly as the tables write them.

In `template.html` the project's names are written out in the text. Search for the start and target names and replace them: `<title>`, the `claude:search` description, `<h1>`, the SVG `aria-label`, the "Only reactions on a route to …" label, the "Routes to …" heading, the legend lines, the "forms H2SO3" pill, the "How to read" list and the "Reference steps of Berndt et al. 2024" heading.

## 4. Input format the builder reads

`pathways.txt`

- Lines 1 to 8 are the header. Line 2 (written date), line 4 (level of theory) and line 6 (counts) are copied into the page.
- One table row per reaction: `#  d  m  type  reactant ---> product  dG_act  dG_rxn  gxtb  n_TS`. A state is one or more SMILES joined by dots.
- A block of `Route N:` lines, each followed by indented steps `reactant --[ barrier ]--> product`.
- A block starting `Reference steps`, with columns separated by two or more spaces.

`pathways_all_ts.txt`

- For each reaction a heading `N  reactant  --[ dG_act = … ]-->  product      dG_rxn = …`, then one line per transition state: `barrier  kind  imag  freq  run / reaction hash / TS n`.

Rows are matched between the two files by their reactant and product strings. Column widths do not matter.

## 5. Rules that turn rows into a graph

1. **One node per species.** A species is identified by its canonical SMILES written with explicit hydrogen counts. The hydrogen counts are required: without them `OO`, `[O]O` and `[O][O]` (H2O2, HO2, O2) collapse into one node. The build prints a line for every pair of spellings it treats as one species; check that list.
2. **Aliases.** Triplet O2 is `[O][O]` on the reactant side and `O=O` on the product side of the tables: one species, through `ALIAS`.
3. **Helpers.** A molecule that is on both sides of a row (H2O or O2 that only assists) is a helper, not a reactant or product. It is drawn as a dotted line with no arrowhead.
4. **One reaction per net change.** Rows with the same consumed and formed molecules, after removing helpers, are one reaction. Its barrier is the lowest `dG_act` of those rows and its `dG_rxn` is that row's. The other rows stay as variants with their own numbers and transition states.
5. **A reaction is a hyperedge.** It is one dot with a line from every reactant and an arrow to every product, so A + B → C lights A→C and B→C together, and A → B + C lights both products.
6. **Routes.** The routes of the file are rewritten in merged reactions; routes that become identical collapse. Sorted by the highest barrier on the route.
7. **Generation.** The fewest validated steps from a start species, counting only backbone (sulfur) reactants.
8. **Species with no validated formation step.** A backbone species that is used as a reactant but that no listed reaction forms from a start species is kept and flagged (dotted amber outline). Its ring comes from the search depth of its reactions. Do not hide these: they show where the low-level search went further than the DFT validation.
9. **Energies.** `dG_act` and `dG_rxn` are measured from the optimized reactant complex, not from separated molecules. The page says so.

## 6. Layout: rings outward from the reactants

- **Centre (ring 0):** the start species and the co-reactants.
- **Rings 1 to n:** backbone species. A species starts on the ring of its generation. It is moved to another ring only when that lowers the cost `inward links + 0.5 × same-ring links + MOVE_COST × rings moved`. Raise `MOVE_COST` to keep more species on their generation ring, lower it to remove more inward arrows. With 0.6, SulfurousAcid moved 13 of 79 species and inward links fell from 42 to 15 of 170.
- **Outer ring:** every product without the backbone element. A co-reactant that is also formed (H2O here) gets a second copy on this ring, and product arrows go to the copy, so no arrow runs back to the centre. This is the only exception to "one node per species". A co-reactant that is never formed gets no copy.
- **Order round a ring:** even slots. Start from the average direction of each species' neighbours on other rings, then swap species between slots and turn whole rings while that shortens the links (sum of squared distances between linked species).
- **Reaction dots:** between the ring of the latest reactant and the ring of the nearest product, at the average direction of the backbone species involved. Dots on one circle are pushed apart to 15 px.
- **Structure labels:** all radii are multiplied by 1.45, because the boxes are larger.
- The start angle of a species uses `zlib.crc32`, not Python's `hash`, so the layout does not change from run to run.

## 7. Structure drawings

Nodes show SMILES by default. The "Structure" switch draws 2D structures from RDKit coordinates stored in the data (`depiction`: atoms with element, position, H count, charge, radical; bonds with order). The page draws them itself, so they follow the theme. Another picture can be added through `NODE_RENDERERS` in the template.

YARP's Lewis structures sometimes put the unpaired electron or the charges in an unconventional place. `DRAW_AS` maps such a SMILES to a conventional one **for the drawing only**. The SMILES label is never changed, and the details panel says what the structure was drawn as. The build refuses a replacement that does not have the same heavy atoms, bonds and H counts.

Patterns to look for in a new network (list every species with a radical, a charge or an unusual valence and read through it):

| Pattern | Example | Draw as |
|---|---|---|
| triplet O2 as a diradical | `[O][O]` | `O=O` |
| radical on S next to C=S | `C=[S](=O)O` | `[CH2]S(=O)O` |
| radical on S next to C#S | `C#[S]` | `[CH]=S` |
| charge separation that a neutral form avoids | `[O-]C=[SH+]` | `O=CS` |

Leave as written when no conventional form has the same bonds, for example the S⁺–O–O⁻ zwitterions `C[SH+]O[O-]` and `O=[S+]O[O-]`.

## 8. Visual style

**Nodes**

- Rounded box, SMILES in a monospace face, with the name in small capitals above it when one is given.
- Start species: thick green outline. Target: thick red-orange outline. Backbone intermediate: thin grey outline. Co-reactant or small product: dashed outline. No validated formation step: dotted amber outline.

**Reactions**

- A small dot, larger when the reaction forms the target. The barrier is **not** shown at rest. It appears as a pill above the dot when the dot or any of its lines is hovered, and stays for a selected reaction or route.
- Line colour and width show the barrier in five bins of one blue ramp: ≤ 30, 30–50, 50–70, 70–90, > 90 kcal/mol. Low barriers are the strongest colour. In the dark theme the ramp is reversed so low barriers are still the most visible.
- Lines to co-reactants and to small products are dotted and drawn only on hover or selection, because a few small molecules take part in most reactions (H2O is a reactant in 92 of 170). A checkbox draws them always.
- **Variant used on the HBL page: small-molecule links drawn at rest.** Asked for on 2026-12-21, because with the links hidden a reaction A → B + C showed only its line to B, and a reaction that gives only fragments showed a dot with one line in and nothing out. There the links are dashed (`6 4`, opacity 0.42) and sit in an SVG layer of their own (`<g id="smallarms">`) under every other line, dot and node, so they never cover a species. They can be hovered like solid lines. A checkbox "Hide links to fragments until hovered" gives the behaviour of the bullet above. Lines between backbone species, including those to a product that is not on the next ring, were never hidden and stay solid. The price is a much denser overview when a few small molecules are products of many reactions (on HBL: H2 of 53, CH2O of 27, CO of 24, H2O of 23). The package template still hides the links at rest.

**Where lines meet a node**

- A line meets its node where the straight line to its reaction dot crosses the border. Lines that would land on the same spot are spread along the border, 9 px apart or less on a crowded node, keeping their order.
- A line is straight where it meets a node and bends at the reaction dot, which it passes along the radius: a reactant further in than the dot arrives from the inside, a product further out leaves outward. The line stops at the base of the arrowhead, so the head sits square on it.
- **Reactant and product on the same side of the dot.** When a reactant and a product are both further in than the dot, or both further out, the radial rule would bring the line in and send it back the way it came: a cusp at the dot. This is the case for every reaction between two species of one ring, whose dot sits just outside that ring. Such a line passes the dot along the direction from reactant to product instead (a reactant line: from itself towards the products on its side; a product line: from the reactants on its side towards itself), so reactant → dot → product is one curve. Small-molecule lines, hidden at rest, do not count when the direction is chosen. The rule is worked out from the positions on screen, so it still holds after a node or a dot is dragged.

**Interaction**

- Hover a line, a dot or a species: everything of that reaction (or every reaction of that species) lights up and the rest fades.
- Click keeps the selection and fills the details panel: for a reaction its rows, barriers and every transition state with run / reaction hash / TS number; for a species its structure and the reactions that form, use or are assisted by it.
- Drag the background to pan, scroll to zoom, drag a node or a dot to move it. "Fit all" and "Fit routes" buttons.
- Panel controls: barrier cutoff slider, only reactions on a route, always draw small-molecule links (HBL page: hide them), SMILES or structure labels, light or dark theme (remembered in the browser), species search.
- Route list: each route with its steps and highest barrier; clicking one highlights it in orange and zooms to it.

**Colours**

| Role | Light | Dark |
|---|---|---|
| page / panel | `#f4f6f8` / `#ffffff` | `#11161c` / `#1a212a` |
| text / muted | `#16202b` / `#5d6b7a` | `#e6ebf0` / `#94a2b1` |
| start species | `#0f6e5c` | `#4fc3aa` |
| target | `#b3401e` | `#ff8a66` |
| selected route | `#d9730d` | `#ffab4a` |
| no validated formation step | `#8a6100` | `#d9a93a` |
| barrier bins, low to high | `#0e3d7e` `#1b64be` `#338ced` `#6aabf1` `#84b9f3` | `#b6d5f8` `#84b9f3` `#338ced` `#2370cd` `#1757ac` |

Type: IBM Plex Sans for text, IBM Plex Mono for SMILES and numbers, with system fallbacks.

**Words:** "co-reactants" for OH, H2O and O2 (not "partners"); "sulfur-free products" for the outer ring.

## 9. Checks before handing the page over

1. The build's last lines: rows, species, reactions, routes. Rows minus reactions is the number of merged rows.
2. The build's list of species "written differently, treated as one". Only true aliases should be there.
3. The build's list of backbone species not reachable from a start species. Report it; it is a finding, not an error.
4. The lowest route of the page against the first route of `pathways.txt`.
5. Screenshots in headless Firefox: the overview, one selected route, one selected species with structure labels, and the dark theme. To reach a state without clicking, append a small `<script>` to a copy of the page, for example `DATA.routes[0].btn.click()` or `setTheme("dark")`.
6. Hovering and dragging cannot be checked headless. Say so, or try them by hand.
7. No line turns back at its dot. `yarp-htcondor/debug/261221_network_graph/checks/01_line_turn_at_dot/measure_turns.py <page> <tag>` prints, on a screenshot of the page, how many reactions have a reactant line and a product line that meet at the dot at more than 90°. It should be 0.

## 10. Mistakes already made once

- **Species key without hydrogens.** The first version merged H2O2 and HO2 into O2. Rule 1 of section 5 exists because of it.
- **Python `hash` for the start angles.** It is seeded per run, so two builds gave different layouts.
- **Rows by generation, drawn with Graphviz `dot`.** Too wide and flat to read for 170 reactions; replaced by the rings.
- **Lines arriving along the radius at the node.** All lines of a node met at one point and arrowheads sat crooked on curved line ends; replaced by the border spreading and straight line ends of section 8.
- **Every line passing its dot along the radius.** Seen on the HBL page on 2026-12-21 for `O=C=CCC(O)O → OC1=CCC(O)O1` (45.4 kcal/mol), both on ring 3: the line ran from the reactant out to the dot, reversed there and ran back to the product. All 21 same-ring reactions of that page had it, and 30 of the 170 reactions of the SulfurousAcid page. Fixed in `template.html` (`through()` and `drawArm()`, section 8), in the package copy and in the HBL copy; measured afterwards: 0 on the HBL page and 0 on a SulfurousAcid page rebuilt with the package template into a scratch folder. The SulfurousAcid page in `SulfurousAcid/results/261221/network_graph/` and its artifact were not rebuilt and still show the old lines. A first version of the fix took one direction per reaction and counted the hidden small-molecule lines, which left 12 of the 30 on the SulfurousAcid page; the direction is now chosen per line and from the drawn lines only.
- **Hit areas of hidden lines.** When the small-molecule links got hit areas so that they can be hovered, `.hit { pointer-events: stroke }` came later in the stylesheet than `.small { pointer-events: none }` and won: with the links hidden, invisible lines still caught the pointer. Needs `.hit.small { pointer-events: none }` after the `.hit` rule and `.small-always .hit.small { pointer-events: stroke }` for the shown state. Found by reading the stylesheet, not by a pointer test.

## 11. Publishing

The page is one HTML file. It can be opened from disk, or published as a private Claude artifact from `reaction_network.html` (the SulfurousAcid page is the artifact "DMSO and MSIA to H2SO3 reaction network"). Republish the same artifact after a rebuild so the link stays the same.

## 12. A second network with other tables: HBL

HBL (3-hydroxy-γ-butyrolactone, `O=C1CC(O)CO1`) is a unimolecular network: one start molecule, isomerizations and fragmentations, no co-reactants and no target. Its page was built on 2026-12-21 from `agentic-yarp/HBL/dft/results_261221/` with a project copy of the builder in `network_graph/` there (`README.md` in that folder has the full list). 368 rows give 368 reactions and 247 species: 128 isomers of HBL and 119 fragments.

The package builder does not read these tables as they are. What differed, and what the HBL copy does:

| Difference | SulfurousAcid (sections 3 to 6) | HBL copy |
|---|---|---|
| Header | 8 lines, read by line number | 11 lines, no date. Read by what a line starts with. An `INCOMPLETE:` line is shown under the page title. |
| Table columns | `# d m type reactant ---> product dG_act dG_rxn gxtb n_TS` | `# depth reactant ---> product dG_act dG_rxn n_TS` |
| Names in the SMILES columns | none | `CO` means carbon monoxide and `CH3OH` methanol (stated in the header). Read as SMILES, `CO` is methanol. A `WRITTEN_AS` table translates every token first. |
| Stereochemistry | none | The tables write stereo SMILES but key pathways without stereo. The species key drops stereo, so 21 pairs of E/Z or R/S spellings are one node each; the spellings are listed in the details panel. |
| Centre | two start species and three co-reactants on ring 0 | one start species on the centre point (ring-0 radius 0). A species there has no angle, so it is left out when its neighbours and its reaction dots are placed. |
| Backbone | species with S | isomers of the start molecule (same formula). Everything else is a fragment on the outer ring. |
| Routes | `Route N:` blocks | none. The builder works out the route from the start with the lowest highest barrier, then the fewest steps, for every species; the page shows it for a selected species. The "only reactions on a route" filter became "only reactions reachable from HBL at this barrier". |
| Check of the routes | lowest route against the first route of the file | against section B of `pathways.txt`: all 222 product states have the same highest barrier; 16 are reached in fewer steps than the file says. |
| Reference steps | a block in the file | none; the panel is removed. |
| Ring radii | fixed list | from the summed box widths on each ring (65 isomers on one ring, 119 fragments on the outer ring). |
| Dot of a reaction that gives only fragments | halfway to the outer ring | just outside the reactant's ring (ring + 0.7); halfway would put it on other species. A dot that would land exactly on a ring of species is moved in by 0.25. |
| Links to fragments | hidden at rest, shown on hover; a checkbox draws them always | drawn at rest, dashed, in a layer under everything else; a checkbox hides them until hovered (section 8) |

Not carried back into the package builder or template: all of the above stay in the HBL copy, including the links drawn at rest. Only the same-side line fix of section 8 is in both templates.
