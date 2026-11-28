"""Lataa Theoph-aineisto (R:n datasets, teofylliinin oraalinen farmakokinetiikka)."""
from pathlib import Path
from urllib.request import urlopen

URL = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv/datasets/Theoph.csv"
OUT = Path(__file__).parent / "data" / "Theoph.csv"

if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_bytes(urlopen(URL, timeout=30).read())
    print(f"Tallennettu: {OUT}")
