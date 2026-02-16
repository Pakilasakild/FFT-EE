import sys
import csv
import re
import traceback
from pathlib import Path
from typing import Optional, List, Tuple

import numpy as np
import matplotlib.pyplot as plt
from scipy.io import wavfile
import warnings
from scipy.io.wavfile import WavFileWarning

warnings.simplefilter("ignore", WavFileWarning)

BAND_NAMES = ["Sub-bass", "Bass", "Low-mid", "Mid", "High-mid", "Presence", "Brilliance"]
BANDS_HZ = {
    "Sub-bass": (20.0, 60.0),
    "Bass": (60.0, 250.0),
    "Low-mid": (250.0, 500.0),
    "Mid": (500.0, 2000.0),
    "High-mid": (2000.0, 4000.0),
    "Presence": (4000.0, 6000.0),
    "Brilliance": (6000.0, 20000.0),
}

GENRES = ["Metal", "Rock", "Hip-hop", "Disco", "Classical"]

# Expected ranges in % for each genre
# Classical is no expected ranges.
EXPECTED_L = [
    [1, 15, 20, 20, 10, 5, 1],        # Metal
    [5, 10, 15, 20, 20, 10, 5],       # Rock
    [20, 25, 1, 10, 5, 10, 10],       # Hip-hop
    [5, 20, 10, 15, 15, 10, 15],      # Disco
    None,                             # Classical
]

EXPECTED_U = [
    [5, 20, 25, 25, 15, 10, 5],       # Metal
    [10, 15, 20, 25, 25, 15, 10],     # Rock
    [25, 50, 5, 15, 10, 15, 15],      # Hip-hop
    [10, 25, 15, 20, 20, 15, 20],     # Disco
    None,                             # Classical
]


def sanitize_filename(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^A-Za-z0-9_\-]", "", s)
    return s or "output"


def print_expected_ranges(genre_name: str, L: List[float], U: List[float]):
    print(f"Expected presence ranges for {genre_name} (Li–Ui in %):")
    for i, b in enumerate(BAND_NAMES):
        print(f"  {b:<10}: {L[i]:.0f}–{U[i]:.0f}%")
    print()


def print_measured_percentages(band_perc: dict):
    print("Measured band presence (% of total energy):")
    for b in BAND_NAMES:
        print(f"  {b:<10}: {band_perc[b]:6.2f}%")
    print()


def band_accuracy(P: float, L: float, U: float) -> float:
    if L > U:
        L, U = U, L
    if L <= P <= U:
        return 1.0
    d = (L - P) if P < L else (P - U)
    width = U - L
    if width == 0:
        return 1.0 if d == 0 else 0.0
    Ai = 1.0 - (d / width)
    return float(np.clip(Ai, 0.0, 1.0))


def load_wav_mono(filepath: Path) -> Tuple[int, np.ndarray]:
    sample_rate, data = wavfile.read(str(filepath))

    if data.ndim == 2:
        data = data.mean(axis=1)

    if np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float32) / np.iinfo(data.dtype).max
    else:
        data = data.astype(np.float32)

    return int(sample_rate), data


def compute_fft(sample_rate: int, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    N = len(data)
    fft_vals = np.fft.rfft(data)
    fft_mags = np.abs(fft_vals)
    freqs = np.fft.rfftfreq(N, d=1.0 / sample_rate)
    return freqs, fft_mags


def band_energy(freqs: np.ndarray, mags: np.ndarray, f_low: float, f_high: float) -> float:
    mask = (freqs >= f_low) & (freqs < f_high)
    if not np.any(mask):
        return 0.0
    return float(np.sum(mags[mask] ** 2))


def compute_band_percentages(freqs: np.ndarray, mags: np.ndarray) -> dict:
    energies = {}
    for name in BAND_NAMES:
        lo, hi = BANDS_HZ[name]
        energies[name] = band_energy(freqs, mags, lo, hi)

    total = sum(energies.values())
    if total <= 0:
        return {k: 0.0 for k in energies}

    return {k: (energies[k] / total) * 100.0 for k in energies}


def save_fft_screenshot_0_5000(freqs: np.ndarray, mags: np.ndarray, sample_rate: int, out_png: Path, title: str):
    x_max = min(5000.0, sample_rate / 2.0)

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(freqs, mags)
    ax.set_title(title)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude")
    ax.set_xlim(0.0, x_max)
    ax.grid(True)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def analyze_wav_for_csv(filepath: Path, show_plot: bool) -> Tuple[Optional[dict], Optional[List[float]]]:
    if not filepath.exists():
        print(f"\nAnalyzing: {filepath}\n  [ERROR] File not found")
        return None, None

    try:
        sample_rate, data = load_wav_mono(filepath)
    except Exception as e:
        print(f"\nAnalyzing: {filepath}\n  [ERROR] Could not read wav: {e}")
        return None, None

    print(f"\nAnalyzing: {filepath}")

    freqs, mags = compute_fft(sample_rate, data)
    band_perc = compute_band_percentages(freqs, mags)
    print_measured_percentages(band_perc)

    if show_plot:
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(freqs, mags)
        ax.set_title(f"FFT: {filepath.name}")
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Magnitude")
        ax.set_xlim(0.0, sample_rate / 2.0)
        ax.grid(True)
        fig.tight_layout()
        plt.show()

    duration_s = len(data) / float(sample_rate) if sample_rate else 0.0

    row = {
        "sample_rate": int(sample_rate),
        "num_samples": int(len(data)),
        "duration_s": round(duration_s, 6),
    }
    for b in BAND_NAMES:
        row[b] = band_perc[b]

    for b in BAND_NAMES:
        row[f"Ai_{b}"] = ""
    row["overall_accuracy"] = ""

    P_list = [band_perc[b] for b in BAND_NAMES]
    return row, P_list


def analyze_wav_classical(filepath: Path, classical_dir: Path) -> bool:
    if not filepath.exists():
        print(f"\nAnalyzing: {filepath}\n  [ERROR] File not found")
        return False

    try:
        sample_rate, data = load_wav_mono(filepath)
    except Exception as e:
        print(f"\nAnalyzing: {filepath}\n  [ERROR] Could not read wav: {e}")
        return False

    print(f"\nAnalyzing (Classical screenshot): {filepath}")

    freqs, mags = compute_fft(sample_rate, data)

    band_perc = compute_band_percentages(freqs, mags)
    print_measured_percentages(band_perc)

    out_png = classical_dir / f"{filepath.stem}.png"
    save_fft_screenshot_0_5000(
        freqs=freqs,
        mags=mags,
        sample_rate=sample_rate,
        out_png=out_png,
        title=f"FFT 0–5000 Hz: {filepath.name}",
    )
    print(f"Saved screenshot: {out_png}")
    return True


def choose_genre() -> int:
    print("Choose genre to analyze:")
    for i, g in enumerate(GENRES, start=1):
        print(f"  {i}) {g}")
    while True:
        try:
            c = int(input(f"Enter 1-{len(GENRES)}: ").strip())
            if 1 <= c <= len(GENRES):
                return c - 1
            print(f"Invalid. Enter 1-{len(GENRES)}.")
        except ValueError:
            print(f"Invalid. Enter a number 1-{len(GENRES)}.")


def choose_plot_mode() -> bool:
    ans = input("Show FFT plots (non-Classical only)? (y/N): ").strip().lower()
    return ans in ("y", "yes")


def write_csv(rows: List[dict], out_csv_path: Path):
    fieldnames = (
        ["sample_rate", "num_samples", "duration_s"]
        + BAND_NAMES
        + [f"Ai_{b}" for b in BAND_NAMES]
        + ["overall_accuracy"]
    )

    with out_csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f"\nSaved CSV: {out_csv_path.resolve()}")


def collect_wav_files_from_args(args: List[str]) -> List[Path]:
    wav_files: List[Path] = []
    for a in args:
        p = Path(a.strip('"'))
        if p.is_dir():
            wav_files.extend([f for f in p.rglob("*.wav") if f.is_file()])
        elif p.is_file() and p.suffix.lower() == ".wav":
            wav_files.append(p)

    return sorted({f.resolve() for f in wav_files})


def determine_classical_output_dir(args: List[str]) -> Path:
    cleaned = [Path(a.strip('"')) for a in args]
    if len(cleaned) == 1 and cleaned[0].is_dir():
        return cleaned[0] / "classical"
    return Path.cwd() / "classical"


def main():
    args = sys.argv[1:]
    if not args:
        print("Drag a folder onto the script, or run:")
        print("  python script.py path/to/folder")
        input("Press Enter to exit...")
        return

    wav_files = collect_wav_files_from_args(args)
    if not wav_files:
        print("\nNo .wav files found in the provided input.")
        input("\nPress Enter to exit...")
        return

    g_idx = choose_genre()
    genre_name = GENRES[g_idx]

    if genre_name == "Classical":
        classical_dir = determine_classical_output_dir(args)
        classical_dir.mkdir(parents=True, exist_ok=True)
        print(f"\nClassical mode: saving FFT screenshots (0–5000 Hz) to:\n  {classical_dir.resolve()}")

        saved = 0
        for wav in wav_files:
            if analyze_wav_classical(wav, classical_dir):
                saved += 1

        print(f"\nDone. Saved {saved} screenshot(s) to: {classical_dir.resolve()}")
        input("\nPress Enter to exit...")
        return

    show_plot = choose_plot_mode()
    out_csv = Path(f"{sanitize_filename(genre_name)}_fft_band_energies.csv")

    L = EXPECTED_L[g_idx]
    U = EXPECTED_U[g_idx]
    if L is None or U is None:
        print("\n[ERROR] Missing expected ranges for this genre.")
        input("Press Enter to exit...")
        return

    print()
    print_expected_ranges(genre_name, L, U)

    rows: List[dict] = []
    all_P: List[List[float]] = []
    all_Ai: List[List[float]] = []
    all_overall: List[float] = []

    for wav in wav_files:
        row, P_list = analyze_wav_for_csv(wav, show_plot=show_plot)
        if row is None or P_list is None:
            continue

        rows.append(row)
        all_P.append(P_list)

        Ai_vec = [band_accuracy(P_list[i], L[i], U[i]) for i in range(len(BAND_NAMES))]
        all_Ai.append(Ai_vec)
        all_overall.append(sum(Ai_vec) / len(Ai_vec))

    if not rows:
        print("\nNo valid files analyzed; CSV not written.")
        input("\nPress Enter to exit...")
        return

    P_arr = np.array(all_P, dtype=float)
    mean_P = P_arr.mean(axis=0) if P_arr.size else np.zeros(len(BAND_NAMES))

    Ai_arr = np.array(all_Ai, dtype=float)
    mean_Ai = Ai_arr.mean(axis=0) if Ai_arr.size else np.zeros(len(BAND_NAMES))

    mean_overall = float(np.mean(all_overall)) if all_overall else 0.0

    summary_row = {"sample_rate": "", "num_samples": "", "duration_s": ""}

    for i, b in enumerate(BAND_NAMES):
        summary_row[b] = round(float(mean_P[i]), 6)

    for i, b in enumerate(BAND_NAMES):
        summary_row[f"Ai_{b}"] = round(float(mean_Ai[i]), 6)

    summary_row["overall_accuracy"] = round(mean_overall, 6)

    rows.append(summary_row)
    write_csv(rows, out_csv)

    input("\nDone. Press Enter to exit...")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        print("\n[FATAL ERROR] The program crashed. Full traceback below:\n")
        traceback.print_exc()
        input("\nPress Enter to exit...")
