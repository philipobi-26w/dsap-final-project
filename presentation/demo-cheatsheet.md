# Live demo cheat sheet (run from main repo)

Model: **PLDA 1.5 s, delayed (2 s)** (`data/runs/default-plda`, threshold `−13`). Live window runs on the **second monitor for the whole talk**.

## 1. Before the talk (Continuity + enrol Pau & Francois)

1. **iPhone:** Auto-Lock → Never, Low Power Mode off, Continuity Camera on, Wi-Fi + Bluetooth on.
2. **Mac:** System Settings → Sound → Input → select **iPhone** (plug in USB once if missing). Verify:
   ```sh
   uv run python -c "import sounddevice as sd; print(sd.query_devices())"
   ```
3. **Enrol Pau & Francois** (15 s each, hold phone ~15–20 cm; `Philip` is already enrolled):
   ```sh
   uv run python scripts/enrol.py Pau --run-dir data/runs/default-plda --record 15 --device "iPhone"
   uv run python scripts/enrol.py Francois --run-dir data/runs/default-plda --record 15 --device "iPhone"
   ```

## 2. Start before slide 1

```sh
uv run python scripts/live.py --run-dir data/runs/default-plda --delay --device "iPhone" --record data/real/phone-live.wav
```

- Drag the matplotlib window onto the **second monitor** and maximize it.
- **Passing the phone:** hold at ~15–20 cm (don't abruptly change distance), leave a ~0.5–1 s pause when handing over, avoid loud thumps.

## 3. End of the talk

- Close the matplotlib window (**`Cmd+W`**, not `Ctrl+C`).
- Name any un-enrolled Q&A speakers in the terminal (or press Enter). Session exports to `data/runs/default-plda/sessions/<timestamp>/`.

---

## Fallbacks

### If Continuity doesn't work → SonoBus + BlackHole 2ch
1. **Network:** Connect Mac to the **iPhone Personal Hotspot** if eduroam blocks UDP. Get Mac IP: `ipconfig getifaddr en0`.
2. **Mac SonoBus:** Setup Audio → Output = `BlackHole 2ch`, mute Mac's own input; Setup → Options → Use Specific UDP Port (e.g. `12000`).
3. **iPhone SonoBus:** same UDP port → Connect → Direct → `<Mac-IP>:12000` (Jitter buffer: `Initial Auto`).
4. **Run** (add `--no-enrolled` if you didn't re-enrol over SonoBus):
   ```sh
   uv run python scripts/live.py --run-dir data/runs/default-plda --delay --device "BlackHole" --record data/real/phone-live.wav
   ```

### Other quick fixes
- **Voices merge:** restart with `--threshold -10`
- **One voice splits:** restart with `--threshold -16` (or `-19`)
- **Wrong names:** restart with `--no-enrolled` (`Speaker 1..n`, name at the end)
- **Phone dead → laptop mic:**
  ```sh
  uv run python scripts/live.py --run-dir data/runs/default-plda --delay --no-enrolled --record data/real/phone-live.wav
  ```
- **Nothing works → replay WAV:**
  ```sh
  uv run python scripts/live.py --run-dir data/runs/default-plda --delay --replay data/real/phone-rehearsal.wav
  ```
  *(or synthetic: `--no-enrolled --replay data/runs/default/demo_conversation.wav`)*
