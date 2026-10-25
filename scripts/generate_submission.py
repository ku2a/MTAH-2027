import csv
from pathlib import Path

from mtah_2027.atd import load


REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_PATH = REPO_ROOT / "out" / "submission.csv"


def main() -> None:
    tracking = load(fuente="tactical")
    slots_mas_cercanos = tracking.mas_cercano_al_balon()

    labels = []
    for slot in slots_mas_cercanos:
        if slot == -1:
            label = "D"
        elif tracking.es_local[slot]:
            label = "H"
        else:
            label = "A"
        labels.append(label)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8", newline="") as output_file:
        writer = csv.writer(output_file)
        writer.writerow(["frame", "label"])
        writer.writerows(enumerate(labels))

    print(f"Generados {tracking.n_frames} frames")
    print(f"H: {labels.count('H')}")
    print(f"A: {labels.count('A')}")
    print(f"D: {labels.count('D')}")
    print(f"Entrega escrita en: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
