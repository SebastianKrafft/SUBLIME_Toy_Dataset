"""
Patches SUBLIME's data_loader.py and main.py to accept CSBM .npz inputs
and persist the learned adjacency after each trial. Idempotent.
"""

import argparse
import os
import shutil
import sys


def backup(path: str) -> None:
    bak = path + ".orig"
    if not os.path.exists(bak):
        shutil.copy2(path, bak)
        print(f"  backed up {os.path.basename(path)} -> {os.path.basename(bak)}")
    else:
        print(f"  backup already exists for {os.path.basename(path)}")


def read(path: str) -> str:
    with open(path) as f:
        return f.read()


def write(path: str, src: str, dry: bool) -> None:
    if dry:
        print(f"  [DRY-RUN] would write {os.path.basename(path)}")
    else:
        with open(path, "w") as f:
            f.write(src)
        print(f"  wrote {os.path.basename(path)}")


SENTINEL_DL = "# CSBM-CONTROL-PATCH: load_synthetic"
SENTINEL_MAIN = "# CSBM-CONTROL-PATCH: save_adj"


DATA_LOADER_APPEND = '''
# CSBM-CONTROL-PATCH: load_synthetic  (added by setup_sublime.py)
import json as _json_dl
import numpy as _np_dl

def load_synthetic(npz_path, sparse=None):
    z = _np_dl.load(npz_path, allow_pickle=True)
    features  = torch.FloatTensor(z["features"])
    labels    = torch.LongTensor(z["labels"])
    nfeats    = int(features.shape[1])
    nclasses  = int(labels.max().item() + 1)
    train_mask = torch.BoolTensor(z["train_mask"])
    val_mask   = torch.BoolTensor(z["val_mask"])
    test_mask  = torch.BoolTensor(z["test_mask"])
    adj = z["adj_true"].astype("float32")
    if sparse:
        adj = sparse_mx_to_torch_sparse_tensor(
            __import__("scipy.sparse", fromlist=["csr_matrix"]).csr_matrix(adj)
        )
    return features, nfeats, labels, nclasses, train_mask, val_mask, test_mask, adj


def load_data(args):
    if hasattr(args, "dataset") and str(args.dataset).endswith(".npz"):
        return load_synthetic(args.dataset, args.sparse)
    return load_citation_network(args.dataset, args.sparse)
# END CSBM-CONTROL-PATCH
'''


def patch_data_loader(path: str, dry: bool) -> bool:
    src = read(path)
    if SENTINEL_DL in src:
        print("  data_loader.py already patched — skipping")
        return False
    OLD_LOAD_DATA = (
        "def load_data(args):\n"
        "    return load_citation_network(args.dataset, args.sparse)"
    )
    if OLD_LOAD_DATA not in src:
        print("  WARNING: could not find expected load_data body — please apply patch manually")
        print("  Expected to find:\n  " + OLD_LOAD_DATA.replace("\n", "\n  "))
        return False
    new_src = src.replace(OLD_LOAD_DATA, "")
    new_src = new_src.rstrip() + "\n" + DATA_LOADER_APPEND
    backup(path)
    write(path, new_src, dry)
    return True


OLD_DATASET_ARG = (
    "    parser.add_argument('-dataset', type=str, default='cora',\n"
    "                        choices=['cora', 'citeseer', 'pubmed'])"
)
NEW_DATASET_ARG = (
    "    # CSBM-CONTROL-PATCH: save_adj — choices restriction removed\n"
    "    parser.add_argument('-dataset', type=str, default='cora')"
)

OLD_BEST_EPOCH = (
    "                        if val_accu > best_val:\n"
    "                            best_val = val_accu\n"
    "                            best_val_test = test_accu\n"
    "                            best_epoch = epoch"
)
NEW_BEST_EPOCH = (
    "                        if val_accu > best_val:\n"
    "                            best_val = val_accu\n"
    "                            best_val_test = test_accu\n"
    "                            best_epoch = epoch\n"
    "                            # CSBM-CONTROL-PATCH: save_adj\n"
    "                            if not args.sparse:\n"
    "                                _best_adj_np = f_adj.cpu().numpy()"
)

OLD_BEST_VAL_INIT = (
    "                best_val = 0\n"
    "                best_val_test = 0\n"
    "                best_epoch = 0"
)
NEW_BEST_VAL_INIT = (
    "                best_val = 0\n"
    "                best_val_test = 0\n"
    "                best_epoch = 0\n"
    "                _best_adj_np = None  # CSBM-CONTROL-PATCH: save_adj"
)

OLD_PRINT_BEST = (
    '                print("Best val ACC: ", best_val.item())\n'
    '                print("Best test ACC: ", best_val_test.item())'
)
NEW_PRINT_BEST = (
    '                print("Best val ACC: ", best_val.item())\n'
    '                print("Best test ACC: ", best_val_test.item())\n'
    '                # CSBM-CONTROL-PATCH: save_adj — persist per-trial outputs\n'
    '                if hasattr(args, "save_adj") and args.save_adj and _best_adj_np is not None:\n'
    '                    _suf = f"_trial{trial}" if args.ntrials > 1 else ""\n'
    '                    _adj_path = args.save_adj.replace(".npy", f"{_suf}.npy")\n'
    '                    np.save(_adj_path, _best_adj_np)\n'
    '                if hasattr(args, "results_json") and args.results_json:\n'
    '                    _suf = f"_trial{trial}" if args.ntrials > 1 else ""\n'
    '                    _rj = args.results_json.replace(".json", f"{_suf}.json")\n'
    '                    with open(_rj, "w") as _f:\n'
    '                        import json as _json_main\n'
    '                        _json_main.dump({"val_acc": best_val.item(),\n'
    '                                         "test_acc": best_val_test.item(),\n'
    '                                         "best_epoch": best_epoch,\n'
    '                                         "dataset": args.dataset,\n'
    '                                         "trial": trial}, _f)'
)

OLD_PARSE = "    args = parser.parse_args()"
NEW_PARSE = (
    "    # CSBM-CONTROL-PATCH: save_adj — new arguments\n"
    "    parser.add_argument('-save_adj', type=str, default='',\n"
    "        help='file path (.npy) to save the best learned adjacency per trial')\n"
    "    parser.add_argument('-results_json', type=str, default='',\n"
    "        help='file path (.json) to save accuracy summary per trial')\n"
    "    args = parser.parse_args()"
)

OLD_IMPORT_ARGPARSE = "import argparse"
NEW_IMPORT_ARGPARSE = "import argparse\nimport json  # CSBM-CONTROL-PATCH"


def patch_main(path: str, dry: bool) -> bool:
    src = read(path)
    if SENTINEL_MAIN in src:
        print("  main.py already patched — skipping")
        return False

    patches = [
        (OLD_DATASET_ARG,   NEW_DATASET_ARG,   "-dataset choices"),
        (OLD_BEST_EPOCH,    NEW_BEST_EPOCH,     "best_adj_np tracking"),
        (OLD_BEST_VAL_INIT, NEW_BEST_VAL_INIT,  "_best_adj_np init"),
        (OLD_PRINT_BEST,    NEW_PRINT_BEST,     "per-trial save"),
        (OLD_PARSE,         NEW_PARSE,           "new CLI args"),
        (OLD_IMPORT_ARGPARSE, NEW_IMPORT_ARGPARSE, "import json"),
    ]
    ok = True
    for old, new, label in patches:
        if old not in src:
            print(f"  WARNING: patch '{label}' — could not find expected text:")
            print("  ---"); print(old); print("  ---")
            ok = False
        else:
            src = src.replace(old, new, 1)

    if not ok:
        print("  Some patches failed — see warnings above.  File NOT written.")
        return False
    backup(path)
    write(path, src, dry)
    return True


# ----------------------------------------------------------------------- CLI

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sublime_dir", default=".",
                    help="path to the cloned SUBLIME repo (default: current dir)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print what would change without writing")
    a = ap.parse_args()

    dl_path   = os.path.join(a.sublime_dir, "data_loader.py")
    main_path = os.path.join(a.sublime_dir, "main.py")

    for p in (dl_path, main_path):
        if not os.path.exists(p):
            sys.exit(f"ERROR: {p} not found — is --sublime_dir pointing at the SUBLIME repo root?")

    print(f"Patching SUBLIME at: {os.path.abspath(a.sublime_dir)}")
    print("\n>>> data_loader.py")
    patch_data_loader(dl_path, a.dry_run)
    print("\n>>> main.py")
    patch_main(main_path, a.dry_run)
    print("\nDone.")


if __name__ == "__main__":
    main()
