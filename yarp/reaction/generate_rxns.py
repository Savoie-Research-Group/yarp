"""
Wrapper function to manage the generation of reaction objects during main_yarp routine
"""
import pickle
from pathlib import Path

from yarp.yarpecule.yarpecule import yarpecule
from yarp.yarpecule.input_parsers import load_reaction_from_xyz_file, load_reactions_from_xyz_directory, load_reactions_from_smiles_file
from yarp.reaction.reaction import reaction
from yarp.reaction.enum import enumerate_products
from yarp.reaction.filters import filter_enum_candidates, filter_enum_products, separate_molecules


def root_reactants(rxns, separate_prods=False):
    """
    Map each reactant and product (and, with separate_prods, each product fragment) of
    `rxns` to the root reactant it descends from.

    The relative formal charge post-filter measures from this root, so the allowed
    charge does not grow by `formal_charge_relative` at every depth.

    `rxns` is read in order, as YARP writes it (each depth after the one it was
    enumerated from). A reaction whose reactant has not been seen yet starts a new
    root (itself); its products and fragments inherit that reactant's root. A
    species first reached from one root keeps that root, so cycles (A -> B, then
    B -> A) cannot make a product its own ancestor. If a parent comes after its
    child in `rxns`, the child measures from its parent instead, the less strict
    choice. With separate_prods, a fragment's root is the whole root reactant, so the
    bound is looser for a fragment than for the molecule it came from.

    Parameters:
    -----------
    rxns : dict of reaction objects

    separate_prods : bool
        Also map the separated fragments of each product, as filter_enum_candidates does.

    Returns:
    --------
    roots : dict
        {yarpecule hash: root reactant yarpecule}
    """
    roots = dict()
    for rxn in rxns.values():
        reactant = rxn.reactant.graph
        root = roots.setdefault(reactant.hash, reactant)
        prod = rxn.product.graph
        for p in [prod] + (separate_molecules(prod) if separate_prods else []):
            roots.setdefault(p.hash, root)
    return roots


def generate_rxns(inp):
    """
    Wrapper function to manage the generation of reaction objects during main_yarp routine

    Parameters:
    -----------
    inp : InputParser object
        Settings parsed from user provided input file.
        TO-DO: Take advantage of more modular InputParser object and feed in only the pieces of
        the input file that are relevant to this part of the code.
        Will allow for more straightforward testing of this function.

    Returns:
    --------
    output : dict of reaction objects
        Reactant-product pairs contained in a reaction object and ready for further processing!
    """
    output = None
    verbose = inp.verbose
    source = Path(inp.init_struct.source)

    # Initialize reactions for product enumeration
    if inp.enum.ON:
        print("Product enumeration enabled. Enumerating products.")

        # Enumerating from single starting species
        if inp.init_struct.mode == 'species':
            if verbose:
                print(f" - Initializing starting reactant node from {source}")
                print(f" - Processing starting node as a single species. No pre-enumeration filters will be applied!")

            output = dict()
            reactant = yarpecule(inp.init_struct.source, mode="yarp")

            raw_products = enumerate_products(
                    r_yp=reactant, n_break=inp.enum.n_break, n_form=inp.enum.n_form,
                    react=inp.enum.react_atoms, mode=inp.enum.mode, exhaustive=inp.enum.exhaustive,
                    lone_pair_elements=inp.enum.lone_pair_elements, lone_pair_atoms=inp.enum.lone_pair_atoms,
                    verbose=verbose
                )

            clean_products = filter_enum_products(
                raw_products, l_cutoff=inp.enum.post_enum_filters.lewis_score,
                fc_cutoff=inp.enum.post_enum_filters.formal_charge, ring_filter=inp.enum.post_enum_filters.ring_filter,
                fc_relative=inp.enum.post_enum_filters.formal_charge_relative, reactant=reactant,
                verbose=verbose
            )

            for prod in clean_products:
                # Products carry the parent's coordinates verbatim and
                # index-aligned. Relaxing them is the xTB pre-optimization's
                # job now, at the conformer stage.
                r2p = reaction(reactant, prod)
                if r2p.hash in output:
                    print(f"Skipping duplicate reaction hash {r2p.hash}; keeping the first reaction.")
                    continue
                output[r2p.hash] = r2p

        # Enumerating from reaction object(s)
        if inp.init_struct.mode == 'reaction':
            if verbose:
                print(f" - Initializing starting reactant node(s) from {inp.init_struct.source}")
                print(f" - Initial source identified as reactant(s); pre-enumeration filters will be applied!")

            # 3 different modes for initializing reaction object(s)
            og_rxns = None
            if inp.init_struct.type == 'yarp_pickle':
                if verbose: print(" - Processing starting node(s) as YARP generated pickle file")

                og_rxns = pickle.load(open(inp.init_struct.source, 'rb'))
                assert isinstance(og_rxns, dict), "Input pickle file must contain a dictionary!"
                assert all(isinstance(v, reaction) for v in og_rxns.values()), "YARP requires a dictionary of reaction objects to continue"

            elif inp.init_struct.type == 'xyz':
                if source.is_dir():
                    if verbose: print(f" - Processing starting node(s) as reaction xyz files in {source}")
                    og_rxns = load_reactions_from_xyz_directory(source)
                elif source.is_file() and source.suffix.lower() == ".xyz":
                    if verbose: print(f" - Processing starting node(s) as reaction xyz file {source}")
                    rxn = load_reaction_from_xyz_file(source)
                    og_rxns = {rxn.hash: rxn}

            elif inp.init_struct.type == 'smiles':
                if verbose: print(f" - Processing starting node(s) as mapped reaction SMILES in {source}")
                og_rxns = load_reactions_from_smiles_file(source)

            else:
                raise RuntimeError("We can only start from a YARP pickle file, a reaction xyz file, a directory of reaction xyz files, or a mapped reaction SMILES file currently, sorry friend!")

            # Pickles may contain string, numeric, or mixed hash keys.
            original = {}
            for key, rxn in og_rxns.items():
                hash_key = str(key)
                if hash_key in original:
                    print(f"Skipping duplicate reaction hash {hash_key}; keeping the first reaction.")
                    continue
                original[hash_key] = rxn
            og_rxns = original
            og_rxns_hash = set(og_rxns)

            candidates = filter_enum_candidates(
                og_rxns, separate_prods=inp.enum.pre_enum_filters.separate_prods,
                prop_filter=inp.enum.pre_enum_filters.property_filter,
                netconfig=inp.enum.pre_enum_filters.product_blinders, verbose=verbose)

            # The relative formal charge filter measures from each candidate's root reactant
            roots = None
            if inp.enum.post_enum_filters.formal_charge_relative is not None:
                roots = root_reactants(og_rxns, separate_prods=inp.enum.pre_enum_filters.separate_prods)

            new_rxns = dict()
            for mol in candidates:
                if verbose:
                    print(f" - Enumerating from {mol.inchi} ({mol.canon_smi}) node")

                # Reactive atom maps are resolved inside enumerate_products
                # against this final candidate graph. That is deliberately
                # later than candidate filtering/product separation, because a
                # split fragment can have a smaller atom-map subset and a new
                # local atom index order.
                raw_products = enumerate_products(
                    r_yp=mol, n_break=inp.enum.n_break, n_form=inp.enum.n_form,
                    react=inp.enum.react_atoms, mode=inp.enum.mode, exhaustive=inp.enum.exhaustive,
                    lone_pair_elements=inp.enum.lone_pair_elements, lone_pair_atoms=inp.enum.lone_pair_atoms,
                    verbose=verbose,
                )

                clean_products = filter_enum_products(
                    raw_products, l_cutoff=inp.enum.post_enum_filters.lewis_score,
                    fc_cutoff=inp.enum.post_enum_filters.formal_charge, ring_filter=inp.enum.post_enum_filters.ring_filter,
                    fc_relative=inp.enum.post_enum_filters.formal_charge_relative,
                    reactant=roots.get(mol.hash, mol) if roots is not None else None,
                    verbose=verbose
                )

                for prod in clean_products:
                    # See the note in the 'species' branch above: geometry
                    # relaxation has moved to the xTB pre-optimization.
                    r2p = reaction(mol, prod)
                    hash_key = str(r2p.hash)

                    # The hash is directionless; keep the first existing or new record.
                    if hash_key in og_rxns_hash or hash_key in new_rxns:
                        print(f"Skipping duplicate reaction hash {hash_key}; keeping the first reaction.")
                        continue
                    new_rxns[hash_key] = r2p
            
            output = og_rxns | new_rxns

    # Initialize reactions characterization without product enumeration
    else:
        print(f"Product enumeration not enabled. Initializing reactions from input node(s).")
        print(f" - Input node source: {source}")

        # 3 different modes for initializing reaction object(s)
        output = None
        if inp.init_struct.type == 'yarp_pickle':
            if verbose: print(" - Processing starting node(s) as YARP generated pickle file")

            output = pickle.load(open(inp.init_struct.source, 'rb'))
            assert isinstance(output, dict), "Input pickle file must contain a dictionary!"
            assert all(isinstance(v, reaction) for v in output.values()), "YARP requires a dictionary of reaction objects to continue"

        elif inp.init_struct.type == 'xyz':
            if source.is_dir():
                if verbose: print(f" - Processing starting node(s) as reaction xyz files in {source}")
                output = load_reactions_from_xyz_directory(source)
            elif source.is_file() and source.suffix.lower() == ".xyz":
                if verbose: print(f" - Processing starting node(s) as reaction xyz file {source}")
                rxn = load_reaction_from_xyz_file(source)
                output = {rxn.hash: rxn}

        elif inp.init_struct.type == 'smiles':
            if verbose: print(f" - Processing starting node(s) as mapped reaction SMILES in {source}")
            output = load_reactions_from_smiles_file(source)

        else:
            raise RuntimeError("We can only start from a YARP pickle file, a reaction xyz file, a directory of reaction xyz files, or a mapped reaction SMILES file currently, sorry friend!")

    return output
