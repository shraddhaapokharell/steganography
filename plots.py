"""Waveform and spectrogram comparison of an original and a stego file."""

import matplotlib

matplotlib.use("Agg")  # save to a file without opening a window

import matplotlib.pyplot as plt
import numpy as np

FFT_SIZE = 2048


def plot_comparison(original, stego, rate, title, target):
    """original and stego are one channel each, as floats from -1 to 1."""
    difference = stego - original
    seconds = np.arange(len(original)) / rate
    signals = [("Original", original), ("Stego", stego), ("Difference (stego - original)", difference)]

    figure, axes = plt.subplots(3, 2, figsize=(14, 10), sharex=True, layout="constrained")
    limit = max(np.abs(original).max(), np.abs(stego).max()) * 1.05 or 1
    zoom = np.abs(difference).max() * 1.1 or 1

    for row, (name, signal) in enumerate(signals):
        wave_axis, spec_axis = axes[row]
        wave_axis.plot(seconds, signal, linewidth=0.4, color="C3" if row == 2 else "C0")
        # The difference is tiny, so it gets its own, magnified scale
        scale = zoom if row == 2 else limit
        wave_axis.set_ylim(-scale, scale)
        note = " (magnified scale)" if row == 2 else ""
        wave_axis.set_title(f"{name}: waveform{note}")
        wave_axis.set_ylabel("Amplitude")

        # All three spectrograms share one colour scale, so they can be compared
        with np.errstate(divide="ignore"):  # silent parts have zero power
            _, _, _, image = spec_axis.specgram(
                signal, NFFT=FFT_SIZE, Fs=rate, noverlap=FFT_SIZE // 2,
                cmap="magma", vmin=-130, vmax=-30,
            )
        spec_axis.set_facecolor("black")
        spec_axis.set_title(f"{name}: spectrogram")
        spec_axis.set_ylabel("Frequency (Hz)")

    for axis in axes[-1]:
        axis.set_xlabel("Time (s)")
        axis.set_xlim(0, len(original) / rate)
    figure.colorbar(image, ax=axes[:, 1], label="Power (dB/Hz)")
    figure.suptitle(title)
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(target, dpi=150)
    plt.close(figure)