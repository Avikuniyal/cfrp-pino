import sys
import sounddevice as sd
import soundfile as sf
import numpy as np

FS = 192000
seconds = float(sys.argv[1])
name = sys.argv[2]
dev = None
for i, d in enumerate(sd.query_devices()):
    if "UMC" in d["name"] and d["max_input_channels"] >= 2:
        dev = i
if dev is None:
    print(sd.query_devices())
    sys.exit("UMC202HD not found")

print("recording", seconds, "s at", FS, "Hz. Silence for 2 s, then tap.")
x = sd.rec(int(seconds * FS), samplerate=FS, channels=2, device=dev, dtype="float32")
sd.wait()
sf.write(name, x, FS, subtype="FLOAT")
for ch in range(2):
    peak = np.max(np.abs(x[:, ch]))
    print("Ch", ch + 1, "peak", round(20 * np.log10(peak + 1e-12), 1), "dBFS", "CLIPPED" if peak >= 0.999 else "")
print("saved", name)