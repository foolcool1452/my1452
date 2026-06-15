Exit code: 0
Wall time: 0.2 seconds
Output:
import shutil
import urllib.request
import zipfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
BASE_URL = "https://zenodo.org/records/14696348/files"

FILES = [
    "Processed_Audio_Word.zip",
    "Processed_Audio_Sentence.zip",
    "Processed_sEEG_Vocalized_Word.zip",
    "Processed_sEEG_Mimed_Word.zip",
    "Processed_sEEG_Imagined_Word.zip",
    "Processed_sEEG_Vocalized_Sentence.zip",
    "Processed_sEEG_Mimed_Sentence.zip",
    "Processed_sEEG_Imagined_Sentence.zip",
]


def download(url, destination):
    partial = destination.with_suffix(destination.suffix + ".part")
    print(f"Downloading {destination.name}", flush=True)
    with urllib.request.urlopen(url) as response, partial.open("wb") as output:
        shutil.copyfileobj(response, output, length=1024 * 1024)
    partial.replace(destination)


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for filename in FILES:
        archive = DATA_DIR / filename
        extracted = DATA_DIR / filename.removesuffix(".zip")
        if extracted.exists() and any(extracted.glob("*.npy")):
            print(f"Ready: {extracted.name}")
            continue
        if not archive.exists():
            download(f"{BASE_URL}/{filename}?download=1", archive)
        print(f"Extracting {archive.name}", flush=True)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(DATA_DIR)
        print(f"Ready: {extracted.name}")


if __name__ == "__main__":
    main()

