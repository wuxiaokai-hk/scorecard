"""Fetch the nine SBA loan files (about 210 MB) into ./data at a fixed version."""
import pathlib
import shutil
import subprocess
import tempfile

REPO, COMMIT = "https://github.com/pengdsci/datasets", "c2861f365a53fbd439910f2ff7718b570d47cee2"


def main():
    out = pathlib.Path("data")
    if len(list(out.glob("w06-SBAnational0*.csv"))) == 9:
        return print("Data already here.")
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as t:
        git = lambda *a: subprocess.run(["git", "-C", t, *a], check=True)
        git("init", "-q")
        git("remote", "add", "origin", REPO)
        git("sparse-checkout", "set", "--no-cone", "/SBAloan/w06-*")
        git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", COMMIT)
        git("checkout", "-q", COMMIT)
        for f in pathlib.Path(t, "SBAloan").glob("w06-*.csv"):
            shutil.copy(f, out)
    print("Saved", len(list(out.glob("w06-*.csv"))), "files to data/")


if __name__ == "__main__":
    main()
