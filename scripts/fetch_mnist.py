"""Optional download of the exact Keras MNIST file. No model code is run."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=ROOT / "local-inputs",
                        help="root directory in which to create data/mnist.npz")
    args = parser.parse_args()
    dest = args.inputs / "data" / "mnist.npz"
    cfg = ROOT / "configs/04_extended/setup_manifest.json"
    ref = json.loads(cfg.read_text(encoding="utf-8"))["dataset"]
    if dest.exists():
        if dest.stat().st_size != ref["bytes"] or sha256(dest.read_bytes()).hexdigest() != ref["sha256"]:
            raise SystemExit("Existing MNIST file does not match. Choose a different input directory.")
        print("Verified the existing MNIST input.")
        return
    with urlopen(URL, timeout=90) as response:
        data = response.read(ref["bytes"] + 1)
    if len(data) != ref["bytes"] or sha256(data).hexdigest() != ref["sha256"]:
        raise SystemExit("Downloaded bytes differ from the dataset in the experiment manifest.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as handle:
        handle.write(data)
    print(f"Verified MNIST ({len(data)} bytes) and saved {dest}")


if __name__ == "__main__":
    main()
