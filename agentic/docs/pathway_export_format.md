---
type: synthesis
up: "[[DFT-Refinement-On-OSG-From-CRC]]"
tags: [dft, results, export, irc, pathways, harness, agent]
related: ["[[IRC-Outcome-Handling]]", "[[Rerunning-Failed-DFT-Tasks]]"]
---

# Results Output: Validated Pathways As Text

How to turn finished DFT runs into two plain-text files of IRC-validated pathways (reactant → product with activation barriers and a reference comparison), written so a person or an agent can produce the same output for any molecule.

Written 2026-12-10 from the KHP case. The worked example is `results/pathways.txt` and
`results/pathways_all_ts.txt` in this folder, made by `scripts/export_pathways.py`.

## 1. When to produce it

Only when every run it draws on is finished. Check each run first:

| Check | Command | Must show |
|---|---|---|
| Driver ended normally | `bash dft/scripts/03_status.sh <run>` | driver `NOT running`, `LOOP_EXIT=0` |
| Nothing still out | same | no `submitted` tasks; dispatcher table all `CLEANED` |
| Failures understood | same, `== failures ==` | each one explained (see `failure_cases.md`) and either rerun or accepted |

A report made while jobs are running is not wrong, but it is incomplete, and the header counts will change.

## 2. Inputs

| Input | Where | Used for |
|---|---|---|
| Result pickle of each run | `<run>/dft.pkl` | reactions with their DFT conformers, transition states and IRC outcomes |
| Failed reactions of each run | `<run>/failed_rxns.pkl` (if present) | so that a reaction that failed is still counted as examined |
| Reference barriers (optional) | a text file, e.g. `reference_khp.tsv` | the `ref` and `diff` columns |
| Level-of-theory key | `--lot`, default `B3LYP D3BJ 6-31+G*_orca` | selects which conformers and outcomes are read (`<lot>_<software>` as YARP names them) |

Reference file format: one product per line, `SMILES <tab> barrier`. A line starting with `#` is a
comment. Do not treat `#` elsewhere as a comment: it is the triple bond in SMILES (`[C-]#[O+]`).
Record the source of the values in the comment lines and pass a short description with `--ref-label`.

## 3. Rules that define the output

These are the decisions the output depends on. An agent reproducing this for another system must
apply the same ones, or say which it changed.

| # | Rule | Reason |
|---|---|---|
| R1 | A transition state counts as **validated** only if its DFT IRC outcome is `intended` or `inverse_intended` | both mean the path connects this reaction's reactant and product; they differ in which direction ORCA traced first. `unintended`, `no_adjmat_change` and a missing outcome do not count |
| R2 | **Barrier = G(TS) − G(reactant)**, computed from the stored free energies of the optimized TS and the optimized reactant | YARP's own `barrier` field is measured from the product side for an `inverse_intended` TS, so it is not comparable across transition states (see `README.md`, lesson 16) |
| R3 | **Reaction free energy = G(product) − G(reactant)** from the two optimized states | same source as R2 |
| R4 | The reaction's own label (`outcome_label`) is **not** used to select | YARP picks it by its stored barrier (R2), so a reaction can be labelled by a TS that is not its lowest |
| R5 | Pathways are grouped by **product**, matched as SMILES with stereochemistry removed and fragments sorted | the same product can come from several YARP reactions (different atom mappings); the reactant here is achiral, so stereo labels on products are arbitrary |
| R6 | The barrier shown for a product in file 1 is the **lowest** over all its validated transition states, from all its reactions | the kinetically relevant one |
| R7 | A reaction present in several runs is taken from the **first run listed**; list a rerun before the run it redoes | a rerun repeats the whole reaction, so mixing its transition states with the older run's would count some twice |
| R8 | A reference value is attached when the product matches by R5; no match prints `-` | |
| R9 | Sort pathways by the lowest barrier; within a pathway, sort transition states by barrier | |
| R10 | Units kcal/mol; two decimals in tables, one on arrow labels | |

## 4. The two files

### 4.1 `pathways.txt`: one arrow per product

```
<header: 6 to 9 lines, see 4.3>

 #  reactant       product                   dG_act  dG_rxn     ref   diff  n_TS
--------------------------------------------------------------------------------------
 1  O=CCCOO   ---> OC1CCOO1                   34.89   -3.78   36.71   -1.8  2
 5  O=CCCOO   ---> O=CCC(O)O                  59.98  -60.07       -         1

Arrow labels, ready to copy:

O=CCCOO  --[ dG_act = 34.9 (ref 36.7) ]-->  OC1CCOO1
O=CCCOO  --[ dG_act = 60.0 ]-->  O=CCC(O)O

Reference products without a validated pathway here: none
```

| Column | Meaning |
|---|---|
| `#` | rank by `dG_act` |
| `reactant`, `product` | YARP canonical SMILES; fragments of one state joined by `.` |
| `dG_act` | R2, lowest validated TS (R6) |
| `dG_rxn` | R3 |
| `ref`, `diff` | reference barrier and `dG_act − ref`; both columns are left out when no reference file is given |
| `n_TS` | number of validated transition states behind this arrow |

The last line lists reference products that have no validated pathway, so a gap cannot go unnoticed.

### 4.2 `pathways_all_ts.txt`: every validated transition state

```
10  O=CCCOO  --[ dG_act = 66.8, 68.0, 69.3 ]-->  C=COO.C=O      dG_rxn = 19.52   ref = 70.37
        66.78   inverse_intended  imag   -964.3   full / 11195543.375371281 / TS 2
        67.98   inverse_intended  imag   -993.8   full / 11195543.375371281 / TS 1
        69.33   inverse_intended  imag   -983.7   full / 11195543.375371281 / TS 3
```

One block per product, in the same order as file 1. The arrow carries all barriers, lowest first.
Each following line is one transition state: barrier, IRC outcome, imaginary frequency (cm⁻¹), and
`run / reaction hash / TS number`, which locate its files:

```
<run>/SCRATCH/<reaction>_hl_refine.transition_state_optimization/tsopt_run<N>/tsopt_<N>.xyz   TS geometry
<run>/SCRATCH/<reaction>_hl_refine.irc_validation/irc_run<M>/                                IRC end points and full path
```

`N` is the TS number printed. The IRC folder number `M` can differ from it, because IRC folders
are numbered over the valid transition states only.

### 4.3 Header (both files)

Every file starts with the same lines, so that it can be read on its own:

1. what it is and the reactant(s);
2. the level-of-theory key;
3. the runs used, in priority order;
4. counts: reactions examined, reactions with at least one validated TS, distinct products;
5. the definitions of `dG_act` and `dG_rxn` and the temperature;
6. the source of the reference values (only with a reference file);
7. a note that SMILES can be pasted into a drawing program.

### 4.4 Optional last section of `pathways.txt`: comparison with a previous search

With `--previous <run folders>` the file ends with a comparison against an earlier search of the
same reactant. Each previous run is read on its own by rules R1 to R6 (R7 does not apply: they are
independent searches, not reruns), and products are matched by R5.

| Part | Content |
|---|---|
| A | products validated here and in none of the previous runs, as arrows with `dG_act` and the reference value |
| B | products validated in both: `dG_act` here, the lowest `dG_act` over the previous runs, and in how many of them it was validated |
| C | products validated in the previous search and not here |
| last lines | how many reference products the previous search validated, over all its runs together and per run, and which it never validated |

"Not validated" in an earlier run can mean the path was not found or that its calculation was lost
(wall-time kill, crash); the section cannot tell these apart. A product in part B found in only a
few previous runs is one that depends on conformer sampling.

## 5. How to produce it

```bash
cd <projects>/test_KHP_fruitfly
source dft/env.sh
python dft/scripts/export_pathways.py dft/results dft/rerun_ref dft/full \
    --ref dft/reference_khp.tsv \
    --ref-label "Zhao & Savoie 2021, SI Table 6 (B3LYP/6-31+G*, Gaussian)"
```

To add the comparison of 4.4 (KHP: the dev lead's seven CRC runs):

```bash
B=<group baselines>/master_d75574d/attempt2
python dft/scripts/export_pathways.py dft/results dft/rerun_ref dft/full \
    --ref dft/reference_khp.tsv --ref-label "Zhao & Savoie 2021, SI Table 6 (B3LYP/6-31+G*, Gaussian)" \
    --previous $B/crest_r1 $B/crest_r2 $B/crest_r3 $B/crest_topn_r1 $B/rdkit_r1 $B/rdkit_r2 $B/rdkit_topn_r1 \
    --previous-label "dev lead's seven CRC runs of 2026-12-04/05 (same YARP commit, same DFT level, ORCA on SGE)"
```

Arguments: output folder, then run folders in priority order (R7), then the optional reference.
The script only reads the runs. It overwrites the two files in the output folder.

For a project made with `yarp_project_kit`, the same script is `scripts/export_pathways.py`, with
the project's DFT level as the default `--lot`.

## 6. Checks before handing the files on

| Check | How | KHP example |
|---|---|---|
| Counts in the header add up | reactions examined = reactions in the runs after R7; products ≤ reactions with a validated TS | 41 examined, 22 with a validated TS, 21 products (two reactions give the same product) |
| Every reference product is accounted for | last line of `pathways.txt` | "none" missing |
| No barrier is negative or absurd | scan `dG_act` | 34.9 to 103.7 |
| Each validated TS has one large imaginary frequency | `imag` column of file 2 | −296 to −2145 cm⁻¹ |
| Thermodynamics is consistent | `dG_act` > `dG_rxn` for every row | holds for all 21 |
| Large differences from the reference are flagged, not hidden | `diff` column | CC(=O)COO −31.6, C=COCOO −10.7: reported as found |
| Sum of `n_TS` in file 1 = number of TS lines in file 2 | count | 36 |

A negative or near-zero barrier means a TS optimization fell to a minimum; such a structure should
not have a validated IRC, so if one appears, look at that TS before using the file.

## 7. What the output does not say

State these when passing the files on:

- **Coverage.** Only reactions in the starting xTB pickle are examined, from one xTB replica.
  Reactions that failed before DFT are absent, not "disproved".
- **Lost transition states.** A reaction can have transition states whose IRC was lost (job
  removed, ORCA crash, iteration cap). They are simply not listed. `irc_report.py --per-ts` shows
  them as "IRC lost or failed"; a product missing here may be behind one of them.
- **Lowest found, not lowest possible.** `dG_act` is the lowest among the transition states that
  were located.
- **Isomers.** Matching ignores stereochemistry, so a cis product here can be paired with a trans
  reference value (KHP: `O=C/C=C/OO` against the reference's cis isomer).
- **Method differences.** The reference may use another program or settings (KHP: Gaussian without
  D3BJ against ORCA with D3BJ).

## 8. Adapting it

| Change wanted | What to do |
|---|---|
| Another molecule | same script; give that project's run folders and, if there is one, its reference file |
| Another level of theory | `--lot "<lot>_<software>"`, exactly as it appears in the conformer keys of the pickle |
| Include `unintended` paths | change R1 in the script (`GOOD`); say so in the header, since such a TS connects different species |
| Keep stereoisomers apart | change R5 (`flat`) to keep stereochemistry |
| Another format (CSV, JSON) | keep rules R1 to R9 and the header content; only the writing part at the end of the script changes |

## 9. For an agent: the task in one paragraph

Given finished DFT run folders, load each `dft.pkl` (and `failed_rxns.pkl`), keeping each reaction
from the first run that has it. For every reaction read G of the DFT-optimized reactant and
product, and for every DFT transition state with IRC outcome `intended` or `inverse_intended`
compute G(TS) − G(reactant). Group by product SMILES without stereochemistry. Write `pathways.txt`
(one line and one arrow per product with the lowest barrier, G(product) − G(reactant), the
reference value and difference if a reference is given, and the number of validated transition
states, sorted by barrier, ending with the reference products that are missing) and
`pathways_all_ts.txt` (the same arrows with all barriers, then one line per transition state with
barrier, outcome, imaginary frequency and run / reaction / TS number). Start both with the header
of 4.3. Run the checks of section 6 and report the caveats of section 7 with the files. Do not use
YARP's `barrier`, `reverse_barrier` or `outcome_label` fields for selection.

See also: `README.md` (how the runs are made) · `failure_cases.md` (failures and reruns) ·
`scripts/irc_report.py` (per-reaction status including lost IRC runs) ·
`scripts/compare_reference.py` (KHP-only comparison table) ·
wiki page [IRC-Outcome-Handling](IRC-Outcome-Handling) in `agentic-yarp/yarp.update.wiki`
