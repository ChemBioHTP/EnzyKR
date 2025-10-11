import argparse
import os
import numpy as np


def parse_pdb(pdb_path: str, ligand_resname: str = "UNL"):

    ca_coords = []
    lig_coords = []

    def is_hydrogen(atom_name: str, element: str):
        # Detect hydrogen by element or atom name prefix
        if element:
            if element.upper().startswith('H'):
                return True
        return atom_name.strip().upper().startswith('H')

    with open(pdb_path, 'r') as f:
        for line in f:
            if not (line.startswith('ATOM') or line.startswith('HETATM')):
                continue

            atom_name = line[12:16].strip()
            res_name = line[17:20].strip()
            element = line[76:78].strip() if len(line) >= 78 else ''


            try:
                x = float(line[30:38].strip())
                y = float(line[38:46].strip())
                z = float(line[46:54].strip())
            except ValueError:
                continue

            if line.startswith('ATOM') and atom_name == 'CA' and res_name != ligand_resname:
                ca_coords.append([x, y, z])

            # Ligand heavy atoms: residue name matches, and non-hydrogen
            if res_name == ligand_resname:
                if not is_hydrogen(atom_name, element):
                    lig_coords.append([x, y, z])

    return np.array(ca_coords, dtype=np.float32), np.array(lig_coords, dtype=np.float32)


def compute_distance_maps(ca_coords: np.ndarray, lig_coords: np.ndarray):

    if ca_coords.size == 0:
        ca_ca = np.zeros((0, 0), dtype=np.float32)
        pli = np.zeros((0, lig_coords.shape[0] if lig_coords.size else 0), dtype=np.float32)
        return ca_ca, pli


    diff_ca = ca_coords[:, None, :] - ca_coords[None, :, :]
    ca_ca = np.linalg.norm(diff_ca, axis=-1).astype(np.float32)


    if lig_coords.size == 0:
        pli = np.zeros((ca_coords.shape[0], 0), dtype=np.float32)
    else:
        diff_pli = ca_coords[:, None, :] - lig_coords[None, :, :]
        pli = np.linalg.norm(diff_pli, axis=-1).astype(np.float32)

    return ca_ca, pli


def main():
    parser = argparse.ArgumentParser(description="Generate distance maps (CA_CA and PLI) from a PDB file.")
    parser.add_argument('--pdb', required=True, help='Path to input PDB file')
    parser.add_argument('--ligand', default='UNL', help='Ligand residue name (default: UNL)')
    parser.add_argument('--outdir', default='.', help='Output directory (default: current directory)')
    parser.add_argument('--prefix', default='', help='Optional prefix for output filenames')
    parser.add_argument('--hier', action='store_true', help='Additionally save a hierarchical container file (npz/npy_dict/h5)')
    parser.add_argument('--format', choices=['npz', 'npy_dict', 'h5'], default='npz', help='Format for hierarchical container (default: npz)')
    args = parser.parse_args()

    ca_coords, lig_coords = parse_pdb(args.pdb, args.ligand)

    ca_ca, pli = compute_distance_maps(ca_coords, lig_coords)

    os.makedirs(args.outdir, exist_ok=True)
    #ca_ca_path = os.path.join(args.outdir, f"{args.prefix}CA_CA.npy")
    #pli_path = os.path.join(args.outdir, f"{args.prefix}PLI.npy")

    #np.save(ca_ca_path, ca_ca)
    #np.save(pli_path, pli)


    if args.hier:
        base = os.path.splitext(os.path.basename(args.pdb))[0]
        if args.format == 'npz':
            bundle_path = os.path.join(args.outdir, f"{args.prefix}{base}.npz")
            np.savez_compressed(bundle_path, CA_CA=ca_ca, PLI=pli)
            print(f"Saved hierarchical npz: {bundle_path} (keys: CA_CA, PLI)")
        elif args.format == 'npy_dict':
            bundle_path = os.path.join(args.outdir, f"{args.prefix}{base}.npy")
            obj = {base: {"CA_CA": ca_ca, "PLI": pli}}
            np.save(bundle_path, obj, allow_pickle=True)
            print(f"Saved hierarchical npy (pickled dict): {bundle_path}")
        elif args.format == 'h5':
            bundle_path = os.path.join(args.outdir, f"{args.prefix}{base}.h5")
            try:
                import h5py  
            except Exception as e:
                print(f"h5 format requested but h5py is not available: {e}")
                return
            with h5py.File(bundle_path, 'w') as f:
                grp = f.create_group(base)
                grp.create_dataset('CA_CA', data=ca_ca, compression='gzip')
                grp.create_dataset('PLI', data=pli, compression='gzip')
            print(f"Saved hierarchical h5: {bundle_path} (datasets: /{base}/CA_CA, /{base}/PLI)")


if __name__ == '__main__':
    main()