# Phone-as-microphone test (technical feasibility, ~20 min)

Goal: can an iPhone be the demo microphone, passed (here: put down and picked up) between speakers? Whether the *model* copes with a close mic is answered separately by the AMI phone simulation. No code changes are needed: `live.py --device NAME` and `enrol.py --device NAME` open any macOS input by name (substring) at 16 kHz mono.

**Before both routes:** iPhone Settings → Display & Brightness → Auto-Lock → Never; Low Power Mode off; Mac and iPhone on the same Wi-Fi (or the Mac on the iPhone's hotspot if eduroam blocks devices).

## Route A: Continuity (built in)

1. iPhone: Settings → General → AirPlay & Continuity → Continuity Camera on. Same Apple Account on both, Wi-Fi and Bluetooth on.
2. Mac: System Settings → Sound → Input → pick the iPhone (the phone chimes, shows "Connected to …"). If it doesn't appear, plug in a USB cable once.
3. Check the device name:
   `! .venv/bin/python -c "import sounddevice as sd; print(sd.query_devices())"`
4. Record 1 min while you talk, put the phone down, pick it up, walk a few steps, unlock it once:
   `! .venv/bin/python scripts/live.py --device "iPhone" --record data/real/phone-continuity.wav`
   (use the exact name from step 3 if "iPhone" doesn't match)

## Route B: SonoBus + BlackHole

1. Mac: `! brew install blackhole-2ch` (may ask to allow the driver in System Settings → Privacy & Security; then restart CoreAudio or log out/in). Install SonoBus for macOS (sonobus.net) and SonoBus on the iPhone (App Store).
2. Both apps: Setup → Options → Use Specific UDP Port, the same port on both.
3. Mac SonoBus: Setup Audio → output = "BlackHole 2ch"; mute the Mac's own input in SonoBus. iPhone SonoBus: Connect → Direct → the Mac's `IP:port` (Mac IP: `! ipconfig getifaddr en0`). Jitter buffer: Initial Auto.
4. Check that "BlackHole 2ch" is listed (step A3), then record as in A4:
   `! .venv/bin/python scripts/live.py --device "BlackHole" --record data/real/phone-sonobus.wav`
   We read channel 1 (left) of BlackHole: if the timeline shows nothing while you talk, pan SonoBus's iPhone input to centre/left.

## Notes (fill in)

| | Continuity | SonoBus + BlackHole |
|---|---|---|
| device name in `query_devices()` | | |
| connects without fiddling? | | |
| dropouts when put down / picked up / moved / unlocked | | |
| felt latency (speech → timeline) | | |
| one voice stays one speaker on the timeline? | | |
| works on the venue network / hotspot? | | |

If one route works: enrol through it too (`scripts/enrol.py NAME --record 15 --device "…"`), since enrolment and session should use the same microphone.
