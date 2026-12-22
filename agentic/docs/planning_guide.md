# Planning a reaction search

How to plan a search with this workflow before anything is submitted: what to check, how to keep
the size under control, and which decisions belong to the user. Distilled from three projects: KHP
(one depth from one molecule), HBL (several depths from one molecule) and SulfurousAcid (several
start species with co-reactants, towards a target). The two exploration drivers in
`../examples/network_exploration/` are the worked code; this page is the method.

## 1. Before planning

| Check | Why |
|---|---|
| Setup check list (`../README.md`, section 3.7) passes | a pilot that fails on the link or an image tells you nothing about the chemistry |
| Charge and multiplicity of every species | YARP uses one charge and one multiplicity per run (section 5) |
| Is any species a radical, or is O2 involved? | GFN2-xTB did not converge for radical + molecule complexes here; g-xTB with CREST at GFN-FF did (`failure_cases.md`, X3 and X4) |
| Known reactions of the system (paper, experiment) | they become the pilot (section 2) |
| Free disk on the cluster | a replica is a few GB and tens of thousands of files |
| Size of the molecule against the template's `max_runtime` | the DFT run times were sized for 12 atoms; stay under 20 h |

## 2. Pilot first

Run a small pilot at each level before the full run.

- **xTB pilot: the known reactions.** If the screen does not validate steps known from experiment,
  it will remove the known mechanism from the search. In SulfurousAcid the first pilot failed for
  all 11 open-shell reference reactions, which changed the level of theory before anything large ran.
- **DFT pilot: two reactions.** `bash scripts/dft_01_prepare.sh pilot 2 <xtb_run>`. It exercises the
  link, the images and the hand-off, and gives the first timings.
- A pilot is also the first real test of anything that was only tested on made-up data.

## 3. Size comes first

Count before running. Enumeration costs seconds to minutes; the xTB stage costs hours per replica.

| Measured | Reactions |
|---|---|
| HBL, exhaustive, depths 1 / 2 / 3 | 72 / 3,444 / 56,906 |
| SulfurousAcid, depth 1 from 2 start species with 3 partners | 416 |
| SulfurousAcid, depth 2 from every depth-1 product, unscreened | about 46,000 (upper estimate) |
| HBL pace at xTB | 327 reactions in about 5 hours per replica |

Exhaustive enumeration does not close. Every search beyond depth 1 needs a rule for which products
become reactants of the next depth, and a limit on reactions per depth (1,000 was used).

Ways to cut, in the order they were applied:

| Cut | Setting in the examples |
|---|---|
| Enumeration filters: Lewis score, formal charge | `lewis_score`, `formal_charge` (0.5 and 2.5 for KHP; 0.2 and 5.0 for sulfur, where YARP writes S–O as S+–O- and radicals score low) |
| Product filters: drop 3- or 4-membered rings; drop carbene or carbanion carbons (CO exempt); HBL also dropped products with a formal charge | `product_filters` |
| Never compute a reaction twice | reactions already in the record are dropped |
| Only some products seed the next depth | sections 4.1 and 4.2 |

## 4. Two ways to grow a network

### 4.1 From one molecule, guided by the xTB IRC (`hbl_irc_guided/`)

One depth:

1. Reactants ("seeds"): at depth 1 the start molecule; later every single-molecule product of a
   reaction of the previous depth whose xTB IRC connects reactant and product in at least one
   replica, and that was never a reactant before.
2. Enumerate break-2/form-2 from each seed, apply the product filters.
3. Drop reactions already in the record.
4. Run the rest at xTB in N replicas (`xtb/d<depth>_r<k>/`).

`explore.sh auto` repeats this until no new isomer is left. A depth with more new reactions than
`--max-reactions` (default 1000) is not started; `auto` stops there and the user decides
(`--force`, or `--max-barrier X` to explore only from isomers reached below X kcal/mol at xTB).

### 4.2 Several species towards a target, with a gate (`sulfurous_acid_gated/`)

Everything that defines the search is in one file, `network.yaml`: start species, partners
(co-reactants), targets, which element a product must contain to become a seed, enumeration orders,
product filters, depth limit, replicas, the gate, and the reference reactions for the pilot.

- Each seed is enumerated alone and together with each partner, as one YARP reactant.
- A target is an end point, not explored from.
- Radical fragmentations (break-1/form-0) are enumerated separately for a radical on its own;
  break-1/form-1 and break-2/form-2 do not produce them.

**The gate.** Before each depth the script counts the new reactions and takes the first option that
gives at most N (`gate.max_reactions`):

| Option | Meaning |
|---|---|
| open | the previous depth is still running, its enumerated products are few (`gate.max_open_seeds`) and give at most N reactions: go on without waiting for xTB |
| screened | wait for the previous depth; seeds are products of reactions whose xTB IRC connects reactant and product in at least one replica |
| screened, trimmed | as screened, without the break/form orders that `gate.trim_orders` excludes for some partners (for OH and O2 only break-1/form-1 was kept) |
| barrier cap | also only seeds reached below X kcal/mol; X walks down `gate.barrier_ladder` (80, 60, 40) |
| budget | lowest-barrier seeds first, as many as fit in N; the rest stay candidates for the next depth |
| STOP | one seed alone is above N: nothing is created and `record/DECISION_NEEDED.md` lists the options |

Every decision is written to `record/gate.json` with the counts of each option tried. What the
gate did in the real search:

| Depth | Screened seeds → reactions | Option taken | Seeds → reactions run |
|---|---|---|---|
| 1 | 2 start species | start | 2 → 416 |
| 2 | 23 → 3,342 | screened, trimmed, barrier ≤ 80 | 16 → 484 |
| 3 | 31 → 4,241 | screened, trimmed, barrier ≤ 80 | 19 → 827 |
| 4 | 34 → 6,320 | screened, trimmed, barrier ≤ 60 | 15 → 887 |

### 4.3 What both keep on disk

A `record/` folder that a person or a new agent session can read without the script's memory:
every reaction ever submitted with its label per replica and barrier, every species or isomer and
whether it was explored from, the validated reactions as a YARP pickle that
`dft_01_prepare.sh <name> all validated` starts from, and a log of what `auto` did. The gated
example also rewrites a one-page `STATUS.md`, lists validated routes to the target in `ROUTES.md`,
and writes `XTB_DONE` when the exploration has ended: the signal to start DFT.

## 5. Replicas and spin

- **Replicas.** CREST has no seed, so the same input gives different conformers and sometimes
  different labels. Two or three replicas per depth were used; a reaction counts as validated if
  any replica validates it. `n_conf: 3` is not replication: it is three conformer pairs from one
  CREST search.
- **For small molecules the replicas overlap.** Of 38 validated TSs in two further HBL replicas, 21
  were the same structure as one already sent to DFT.
- **One multiplicity per run.** Reactions are grouped by multiplicity into separate runs
  (`xtb/d<depth>_m<mult>_r<replica>/`) and separate DFT runs. The multiplicity used for a seed with
  a partner was |unpaired(seed) − unpaired(partner)| + 1: closed shell + OH a doublet, closed shell
  + O2 a triplet, radical + O2 a doublet, radical + OH a singlet.
- **All species were treated as neutral.** Charged species (ions in solution) were not run in these
  projects; one charge applies to a whole run.

## 6. From xTB to DFT

- A DFT run starts from one xTB pickle. The DFT stage makes no TS guess of its own; it re-optimizes
  the xTB reactant, product and each valid xTB TS (up to three).
- Proposed order for a target search: the reactions on validated routes first, then the rest.
- One DFT run per multiplicity.
- xTB barriers are for screening and ordering only; they are not results.

**Enumerating the next depth ahead of DFT.** The normal order is DFT on a depth, then choose seeds
from the DFT results, then enumerate. While a DFT run is still finishing, the next depth can be
enumerated from the DFT results of the moment (`explore.sh enumerate --dft dft/<run>`): only from
isomers with a route from the start molecule on which every step has a DFT-validated TS. It creates
no run. A ledger records for every candidate whether it was enumerated or why it was held back
(DFT inconclusive, DFT still running, reactant of its step not reachable, every TS unintended), and
the highest DFT barrier on the way, so a barrier limit can be applied afterwards. Running the same
command again later picks up what DFT has confirmed since. In HBL this took 43 of 72 candidate
isomers and gave 1,066 reactions instead of 1,770.

## 7. Decisions to bring to the user

Do not choose these silently. State the measured size and a recommendation.

| Decision | Defaults used so far |
|---|---|
| Start species, partners and target | from the user's question |
| Whether to run the pilot first | yes |
| Reactions per depth (N) and replicas | 1,000; 2 or 3 |
| Product filters | small rings and carbon lone pairs dropped |
| Break/form orders, and fragmentation for radicals | b2f2 for closed shell; b1f1 + b2f2 and b1f0 for the radical search |
| Whether a target is explored from | no |
| Maximum depth | 3 or 4 |
| Low level of theory | GFN2-xTB; g-xTB with CREST at GFN-FF for open-shell runs |
| DFT level | B3LYP-D3BJ/6-31+G* |
| A depth above N | never forced without asking |
| A known step that the screen removes | whether to force its product in as a start species |
| Deleting run files | never without asking |

## 8. What is not known

- Barrierless steps (radical additions) may come out "not validated"; the screen then hides a real step.
- GFN2-xTB and g-xTB on open-shell species are a screen only.
- Routes are followed in the direction computed; a route that needs a reaction in reverse is not counted.
- Charged species and explicit solvent were not part of any of these searches.
- The two example drivers were each run in one project and were not generalized.
