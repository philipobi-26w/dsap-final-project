# Phone-as-microphone test & solo check

Goal: verify that an iPhone works reliably as the live demo microphone (held and passed between speakers) with the demo model (**PLDA 1.5 s, delayed mode**, `data/runs/default-plda`, tuned threshold `−13`, 2 s delay).

Run all commands below from `.worktrees/demo` (or the repo root) using `.venv/bin/python` — never `uv run`, and never write to `data/runs/default`.

**Before both routes:**
- iPhone: Settings → Display & Brightness → Auto-Lock → Never; Low Power Mode off.
- Mac and iPhone on the same Wi-Fi (or Mac on the iPhone's Personal Hotspot if eduroam blocks peer-to-peer).

## Route A: Continuity (built in)

1. iPhone: Settings → General → AirPlay & Continuity → Continuity Camera **on**. Same Apple Account on both, Wi-Fi and Bluetooth **on**.
2. Mac: System Settings → Sound → Input → select the iPhone (the phone chimes and shows "Connected to …"). If it doesn't appear, connect once via USB cable.
3. Check the device name/index:
   ```sh
   .venv/bin/python -c "import sounddevice as sd; print(sd.query_devices())"
   ```
4. Quick 1-min stability check (talk, put the phone down, pick it up, walk a few steps, unlock it once):
   ```sh
   .venv/bin/python scripts/live.py --run-dir data/runs/default-plda --delay --device "iPhone" --record data/real/phone-continuity.wav
   ```
   *(Replace `"iPhone"` with the exact substring or index from step 3 if needed.)*

## Route B: SonoBus + BlackHole (fallback if Continuity drops when moved)

1. Mac: install BlackHole 2ch (`brew install blackhole-2ch`, allow driver in System Settings → Privacy & Security, then restart CoreAudio or log out/in). Install SonoBus on macOS (sonobus.net) and iPhone (App Store).
2. Both apps: Setup → Options → Use Specific UDP Port (use the same port on both).
3. Mac SonoBus: Setup Audio → Output = `BlackHole 2ch`; mute the Mac's own input in SonoBus.
   iPhone SonoBus: Connect → Direct → Mac's `IP:port` (get Mac IP with `ipconfig getifaddr en0`). Jitter buffer: Initial Auto.
4. Confirm `"BlackHole 2ch"` appears in `sd.query_devices()`, then run the 1-min stability check:
   ```sh
   .venv/bin/python scripts/live.py --run-dir data/runs/default-plda --delay --device "BlackHole" --record data/real/phone-sonobus.wav
   ```
   *(Channel 1 / left is read: if the timeline stays flat while talking, pan SonoBus's iPhone input to centre/left.)*

## Route comparison notes (tested 2026-12-16)

| | Continuity (primary) | SonoBus + BlackHole (backup) |
|---|---|---|
| device name in `query_devices()` | `"iPhone"` (substring) | `"BlackHole 2ch"` (`"BlackHole"`) |
| connects without fiddling? | Yes (native macOS Sound Input) | Needs both apps + matching UDP port + Mac IP |
| dropouts when put down / picked up / moved / unlocked | 4 tiny blips (28–81 ms) in first 13 s, **0 dropouts** in remaining 92 s; handling thumps hit −0.5 dBFS | Frequent 20–150 ms UDP jitter-buffer underruns (especially around 25–28 s, 35–38 s, 45–48 s), though 1.5 s windows tolerated them; steady level (peak −11 dBFS) |
| felt latency (speech → timeline) | ~2 s (dominated by `--delay`) | ~2 s (dominated by `--delay`) |
| one voice stays one speaker on the timeline? | Stayed 1 speaker at constant distance; split into 2 at 40–60 s when distance changed (+10 dB RMS jump) | **1 speaker** across `th = −22..−10` (splits from `−7`), 45.5 s / 45.5 s |
| works on the venue network / hotspot? | Peer-to-peer Wi-Fi/BT (no eduroam routing needed) | Needs LAN/hotspot direct UDP (`IP:port`); use iPhone Personal Hotspot if eduroam isolates clients |

**Takeaway:** Use **Continuity** as primary (zero dropouts, zero extra apps, no eduroam UDP issues) and keep **SonoBus + BlackHole** ready as backup. Hold the phone at a **consistent distance (~15–20 cm)** — big distance jumps split a speaker.

---

## Solo test (~2 min, using the working route)

Replace `<DEV>` with the working device name or index from above.

### 1. Check `enrolled/` is empty
Make sure `data/runs/default-plda/enrolled/` has no old laptop enrolments (`enrolment.py` concatenates every WAV of a speaker):
```sh
ls -la data/runs/default-plda/enrolled/
```

### 2. Enrol through the phone (15 s)
Hold the phone at normal speaking distance (~15–20 cm), run:
```sh
.venv/bin/python scripts/enrol.py Philip --run-dir data/runs/default-plda --record 15 --device "<DEV>"
```
Press Enter and read steadily at normal volume:
> The quick brown fox jumps over the lazy dog, while seven bright yellow birds sing in the old oak tree. Every morning I check the weather, pack my bag, and cycle to the university along the river. When sunlight strikes raindrops in the air, they act as a prism and form a rainbow.

### 3. Record the 2-min solo stress test
Run:
```sh
.venv/bin/python scripts/live.py --run-dir data/runs/default-plda --delay --device "<DEV>" --record data/real/phone-solo.wav
```
Read the blocks below in order (~2 min total), following the stage directions:

1. **Baseline (close, ~15 cm):**
   "Welcome to our live demo test. I am holding the phone about fifteen centimetres from my mouth and speaking at my normal presentation volume. This first stretch is long enough for the system to lock onto my voice and match it against my enrolment."
2. **Silence check:**
   *(Pause completely for 4 seconds. Timeline should show no speech.)*
3. **Put down & pick up (simulating passing the phone):**
   *(Set the phone down on the table, wait 2 seconds, pick it back up.)*
   "I just put the phone down and picked it up again, like handing it to the next speaker. Did the audio connection survive without a dropout, and does the timeline still label me as the same speaker?"
4. **Distance check (arm's length, ~50 cm):**
   *(Hold the phone at arm's length.)*
   "Now I am holding the phone much further away, roughly at arm's length. Real speakers sometimes lower their hand while talking, so we want to see whether the voice activity detector still catches my speech and whether my voice stays in the same cluster."
5. **Back to close (~15 cm) + short turns with pauses:**
   *(Bring phone back to ~15 cm.)*
   "Back to close range." *(pause 2 s)* "Short turn one." *(pause 2 s)* "Short turn two." *(pause 2 s)* "And back to a normal sentence to see how quickly the delayed timeline settles."
6. **Voice style variation (quieter, then louder/projected):**
   *(Speak softly / lower energy, ~15 cm:)* "Now I am speaking a bit more quietly, almost like an aside during a talk, to check if softer speech splits into a new speaker."
   *(Pause 2 s, then speak clearly and loudly, as if projecting to a lecture hall:)* "And now I am projecting my voice loudly for the back row of the room. If the model keeps this as one speaker with my name on it, we are in good shape for the live demo."
7. **Wrap-up:**
   *(Pause 3 s, then close the matplotlib window to stop and export the session.)*

### 4. What to watch during the solo test
- **Speaker count:** Does your voice stay **1 speaker**, or does it split (especially on arm's length, quiet/loud, or after picking up the phone)?
- **Naming:** Does it show `Philip` consistently?
- **Delay:** Does the ~2 s delayed label update feel natural to watch live?
- **Dropouts / noise:** Any glitches when setting the phone down or picking it up?

### 5. Optional: score & pick fallback thresholds
If time allows, label speech segments in Audacity as `data/real/phone-solo.txt` and run:
```sh
.venv/bin/python experiments/real_mic.py data/real/phone-solo.wav --models plda --enrolled-run data/runs/default-plda --results-dir data/experiments/phone-test --thresholds -19 -16 -13 -10 -7
```

### Solo test results (2026-12-16, Continuity, `data/real/phone-solo.wav`)
- **Audio:** 99.5 s, 16 kHz, peak −11.6 dBFS (clean, no clipping), only one 81 ms zero blip at 70.5 s.
- **Live result (`default-plda --delay`, default `th = −13`):** **1 speaker (60.8 s, 100%)**, consistently named `Philip` across pauses, put-down/pick-up, arm's length, short turns, and quiet/loud stretches.
- **Threshold sweep (delayed, offline replay of `phone-solo.wav`):**
  - `th = −22, −19, −16, −13`: **1 speaker** (`61.0 s`), named `Philip`.
  - `th = −10, −7, −4`: **2 speakers** (`49.5 s` `Philip`, `11.5 s` `Speaker 2`).
- **Demo fallback thresholds:** default `−13`; if voices merge → `--threshold -10` (keep holding distance steady); if one voice splits → `--threshold -16` (or `-19`).
