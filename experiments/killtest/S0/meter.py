import sys
import sounddevice as sd
import numpy as np

FS = 192000
dev = None
for i, d in enumerate(sd.query_devices()):
    if "UMC" in d["name"] and d["max_input_channels"] >= 2:
        dev = i
if dev is None:
    print(sd.query_devices())
    sys.exit("UMC202HD not found")
print("device", sd.query_devices(dev)["name"])

def cb(indata, frames, time, status):
    db = 20 * np.log10(np.max(np.abs(indata), axis=0) + 1e-12)
    print("Ch1", round(db[0], 1), "   Ch2", round(db[1], 1))

with sd.InputStream(device=dev, channels=2, samplerate=FS, blocksize=FS // 4, callback=cb):
    input("metering, Enter to stop\n")