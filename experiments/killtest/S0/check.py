import sys
import numpy as np
import soundfile as sf
from scipy.signal import find_peaks
import matplotlib.pyplot as plt

name = sys.argv[1]
x, fs = sf.read(name)
plate = x[:, 0]
force = x[:, 1]
noise = x[:2 * fs]

print("file", name, "rate", fs, "length", round(len(x) / fs, 1), "s")
for ch in range(2):
    n_rms = np.sqrt(np.mean(noise[:, ch] ** 2))
    peak = np.max(np.abs(x[:, ch]))
    print("Ch", ch + 1, "noise", round(20 * np.log10(n_rms + 1e-12), 1), "dBFS  peak",
          round(20 * np.log10(peak + 1e-12), 1), "dBFS  peak over noise",
          round(20 * np.log10(peak / (n_rms + 1e-12)), 1), "dB  clipped samples",
          int(np.sum(np.abs(x[:, ch]) >= 0.999)))

taps, _ = find_peaks(np.abs(force), height=0.3 * np.max(np.abs(force)), distance=fs)
print("taps found", len(taps), "at", np.round(taps / fs, 2), "s")
if len(taps) == 0:
    sys.exit()
t0 = taps[0]

seg = plate[t0:t0 + 2 * fs]
spec = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
freqs = np.fft.rfftfreq(len(seg), 1 / fs)
spec_db = 20 * np.log10(spec / np.max(spec) + 1e-12)
band = (freqs > 20) & (freqs < 2000)
pk, _ = find_peaks(spec_db * band, prominence=10, height=-60)
print("lowest Ch1 peaks (Hz):", np.round(freqs[pk][:6], 1))
for h in [60, 120, 180]:
    k = np.argmin(np.abs(freqs - h))
    print("level at", h, "Hz:", round(np.max(spec_db[k - 2:k + 3]), 1), "dB re peak")
print("content above 24 kHz (dB re peak):", round(np.max(spec_db[freqs > 24000]), 1))

w = int(0.01 * fs)
env = np.sqrt(np.convolve(seg ** 2, np.ones(w) / w, "valid"))
env_db = 20 * np.log10(env / np.max(env) + 1e-12)
below = np.where(env_db[np.argmax(env):] < -40)[0]
if len(below) > 0:
    print("Ch1 ringdown to -40 dB:", round(below[0] / fs, 3), "s")
else:
    print("Ch1 ringdown: did not reach -40 dB in the 2 s window")

p = int(np.argmax(np.abs(force[t0 - fs // 100:t0 + fs // 100]))) + t0 - fs // 100
pulse = force[p - int(0.001 * fs):p + int(0.003 * fs)]
tail = np.max(np.abs(force[p + int(0.0005 * fs):p + int(0.005 * fs)]))
print("Ch2 tail after 0.5 ms / peak:", round(tail / np.abs(force[p]), 2), "(pass if under 0.2)")

fig, ax = plt.subplots(3, 1, figsize=(9, 10))
ax[0].plot(np.arange(len(seg)) / fs, seg)
ax[0].set_title("Ch1 plate, first tap")
ax[0].set_xlabel("s")
ax[1].semilogx(freqs[band], spec_db[band])
ax[1].set_title("Ch1 spectrum")
ax[1].set_xlabel("Hz")
ax[1].set_ylabel("dB re peak")
ax[2].plot((np.arange(len(pulse)) - int(0.001 * fs)) / fs * 1000, pulse, ".-")
ax[2].set_title("Ch2 force pulse (read the width off this)")
ax[2].set_xlabel("ms")
plt.tight_layout()
plt.savefig(name.replace(".wav", "_check.png"))
print("plot saved", name.replace(".wav", "_check.png"))