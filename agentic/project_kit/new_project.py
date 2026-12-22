#!/usr/bin/env python3
"""
Generate a ready-to-run YARP project folder (inputs + scripts) for a new molecule.

    python new_project.py --name glucose --smiles 'OCC1OC(O)C(O)C(O)C1O' --root /path/to/projects
    python new_project.py --molecules molecules.csv --root /path/to/parent      # columns: name,smiles[,charge,multiplicity]
    python new_project.py --name x --smiles CCO --root /tmp/t --dry-run         # show what would be written

The folder holds everything needed for: enumeration + xTB on CRC (SGE), then DFT refinement with the
jobs on OSG, driven from CRC through the dispatcher. Nothing is submitted; the generated README.md
lists the commands in order. From Python:

    from new_project import create_project
    path = create_project(name="glucose", smiles="...", root="/path/to/projects")

The templates in templates/ are the scripts proven on the KHP test case, with the project-specific
parts (name, paths, molecule, charge, multiplicity, level of theory) filled in.
"""
import argparse
import csv
import datetime
import json
import os
import re
import stat
import sys
from pathlib import Path

KIT = Path(__file__).resolve().parent
REPO = KIT.parents[1]            # the YARP checkout this kit lives in (<yarp>/agentic/project_kit)


def _conda_sh():
    """conda.sh of the conda that is active now, or None."""
    exe = os.environ.get("CONDA_EXE")
    sh = Path(exe).resolve().parents[1] / "etc" / "profile.d" / "conda.sh" if exe else None
    return str(sh) if sh and sh.exists() else None


# Site settings have no built-in value: give them on the command line or through the environment
# variable named in REQUIRED (put the exports in your ~/.bashrc once).
DEFAULTS = {
    "charge": 0,
    "multiplicity": 1,
    "n_break": 2,
    "n_form": 2,
    "queue": "long",
    "dft_lot": "B3LYP D3BJ 6-31+G*",
    "yarp_src": str(REPO),
    "conda_sh": _conda_sh(),
    "conda_env": os.environ.get("YARP_CONDA_ENV", "yarp"),
    "sif_dir": os.environ.get("YARP_SIF_DIR"),
    "osg_dispatch": str(KIT.parent / "osg_dispatch"),
    "remote_host": os.environ.get("YARP_OSG_HOST", "osg"),
    "osg_data": os.environ.get("YARP_OSG_DATA"),
}
REQUIRED = {
    "conda_sh": "--conda-sh <conda>/etc/profile.d/conda.sh (found by itself when conda is active)",
    "sif_dir": "--sif-dir or $YARP_SIF_DIR: folder on this cluster holding YARP's .sif images",
    "osg_data": "--osg-data or $YARP_OSG_DATA: your data folder on the access point, e.g. /ospool/ap40/data/<osg_user>",
}
# template (relative to templates/) -> file in the project
FILES = {
    "env.sh": "env.sh",
    "README.md": "README.md",
    "auto_rerun.md": "auto_rerun.md",
    "lessons_learned.md": "lessons_learned.md",
    "inputs/xtb.yaml": "inputs/xtb.yaml",
    "inputs/dft.template.yaml": "inputs/dft.template.yaml",
    "inputs/path_to_container": "inputs/path_to_container",
    **{f"scripts/{p.name}": f"scripts/{p.name}" for p in sorted((KIT / "templates" / "scripts").iterdir()) if p.is_file()},
}


def create_project(name, smiles, root, dry_run=False, **options):
    """Write <root>/<name>/ and return its path. Refuses to touch an existing folder."""
    if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,30}", name):
        raise ValueError(f"project name {name!r}: use letters, digits and '_' only, starting with a letter "
                         "(it becomes part of tmux session and job names)")
    if "'" in smiles or not smiles.strip():
        raise ValueError(f"SMILES {smiles!r} is empty or contains a quote")
    unknown = set(options) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"unknown option(s): {', '.join(sorted(unknown))}")
    p = {**DEFAULTS, **{k: v for k, v in options.items() if v is not None}}
    missing = [hint for key, hint in REQUIRED.items() if not p[key]]
    if missing:
        raise ValueError("missing site setting(s):\n  " + "\n  ".join(missing))
    charge, mult = int(p["charge"]), int(p["multiplicity"])
    if mult < 1:
        raise ValueError("multiplicity must be 1 or more")
    project = Path(root).resolve() / name
    if project.exists():
        raise FileExistsError(f"{project} already exists; choose another name or root")

    values = {
        "PROJECT": name, "ROOT": str(project), "SMILES": smiles.strip(), "CHARGE": charge, "MULT": mult,
        "UNPAIRED": mult - 1, "N_BREAK": int(p["n_break"]), "N_FORM": int(p["n_form"]), "QUEUE": p["queue"],
        "DFT_LOT": p["dft_lot"], "YARP_SRC": p["yarp_src"], "CONDA_SH": p["conda_sh"], "CONDA_ENV": p["conda_env"],
        "SIF_DIR": p["sif_dir"], "OSG_DISPATCH": p["osg_dispatch"], "REMOTE_HOST": p["remote_host"],
        "OSG_DATA": p["osg_data"], "DATE": datetime.date.today().isoformat(),
    }
    # the xTB stage blocks are written once and used by both inputs, so they cannot drift apart
    values["LL_STAGES"] = fill((KIT / "templates" / "inputs" / "ll_stages.yaml").read_text(), values).rstrip()

    plan = {dest: fill((KIT / "templates" / src).read_text(), values) for src, dest in FILES.items()}
    plan["project.json"] = json.dumps({"name": name, "smiles": smiles.strip(), **p, "created": values["DATE"],
                                       "generated_by": str(KIT)}, indent=1) + "\n"
    if dry_run:
        print(f"would create {project}/ with:")
        for dest in sorted(plan):
            print(f"  {dest}  ({len(plan[dest].splitlines())} lines)")
        return project

    for sub in ("inputs", "scripts", "xtb", "dft", "logs"):
        (project / sub).mkdir(parents=True)
    for dest, text in plan.items():
        path = project / dest
        path.write_text(text)
        if path.suffix in (".sh", ".py"):
            path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP)
    return project


def fill(text, values):
    text = re.sub(r"@@([A-Z_]+)@@", lambda m: str(values[m.group(1)]), text)
    return text


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name"); ap.add_argument("--smiles")
    ap.add_argument("--molecules", help="CSV with a header line: name,smiles[,charge,multiplicity]")
    ap.add_argument("--root", required=True, help="parent folder; the project is created as <root>/<name>/")
    ap.add_argument("--dry-run", action="store_true")
    for key, default in DEFAULTS.items():
        ap.add_argument(f"--{key.replace('_', '-')}", default=None, help=f"default: {default}")
    args = ap.parse_args()
    options = {k: getattr(args, k) for k in DEFAULTS}
    if args.molecules:
        rows = list(csv.DictReader(open(args.molecules)))
    elif args.name and args.smiles:
        rows = [{"name": args.name, "smiles": args.smiles}]
    else:
        ap.error("give --name and --smiles, or --molecules")
    for row in rows:
        opts = dict(options)
        for key in ("charge", "multiplicity"):
            if row.get(key) not in (None, ""):
                opts[key] = row[key]
        try:
            path = create_project(row["name"].strip(), row["smiles"], args.root, dry_run=args.dry_run, **opts)
        except (ValueError, FileExistsError) as err:
            sys.exit(f"new_project.py: {err}")
        if not args.dry_run:
            print(f"created {path}   (next: read {path}/README.md)")


if __name__ == "__main__":
    main()
