# Live demo script (phone microphone, PLDA 1.5 s delayed)

**Model:** VCTK-tuned **PLDA 1.5 s, delayed mode** (`data/runs/default-plda`, tuned threshold `−13`, 2 s delay).
**Primary mic:** iPhone via **Continuity** (`--device "iPhone"`). **Backup mic:** SonoBus + BlackHole 2ch (`--device "BlackHole"`).

Run every command below from the repo root (or `.worktrees/demo`) with `.venv/bin/python` — never `uv run`, and never write to `data/runs/default`.

---

## Quick-start command (live talk)

1. **Before going on stage:** iPhone Auto-Lock → Never, Low Power Mode off, Continuity Camera on, Wi-Fi + Bluetooth on. Select the iPhone in Mac System Settings → Sound → Input (verify with `.venv/bin/python -c "import sounddevice as sd; print(sd.query_devices())"`).
2. **Start the live window:**
   ```sh
   .venv/bin/python scripts/live.py --run-dir data/runs/default-plda --delay --device "iPhone" --record data/real/phone-live.wav
   ```

---

## Rules for passing the phone

- **Talk only while holding the phone.** Don't start speaking while someone else is still handing it over.
- **Keep a consistent distance (~15–20 cm from your mouth).** Big distance jumps (e.g. +10 dB closer right next to the mouth) can split one voice into two speakers.
- **Leave a short pause (~0.5–1 s) between turns** while passing the phone, and pass it gently (avoid loud table thumps).
- **Never talk over each other.** Each person's first turn is long on purpose so the system has enough voice to open and stabilise their cluster.

---

## Pre-talk enrolment (each presenter, ~15 s via the phone)

Everyone who should be named automatically must enrol **through the same iPhone/Continuity channel** before the talk (`enrolment.py` concatenates every WAV under `enrolled/<NAME>/`). Check who is already enrolled:
```sh
ls -la data/runs/default-plda/enrolled/
```
*(Philip is already enrolled via Continuity; remove `enrolled/<NAME>/` before re-enrolling if switching mic routes.)*

For each presenter (`NAME` = e.g. `Philip`, `Emil`, `Erik`, ...), hold the phone at ~15–20 cm and run:
```sh
.venv/bin/python scripts/enrol.py NAME --run-dir data/runs/default-plda --record 15 --device "iPhone"
```
Press Enter and read your paragraph at normal presentation volume:

- **A:** The quick brown fox jumps over the lazy dog, while seven bright yellow birds sing in the old oak tree. Every morning I check the weather, pack my bag, and cycle to the university along the river.
- **B:** When sunlight strikes raindrops in the air, they act as a prism and form a rainbow. My favourite foods are fresh bread, sharp cheese and a cup of strong black coffee on a cold winter day.
- **C:** Please call Stella and ask her to bring these things with her from the store: six spoons of fresh snow peas, five thick slabs of blue cheese, and maybe a snack for her brother Bob.

---

## 5-min group check (before 17:00)

Run once with 2–3 group members in the room (ideally the lecture room or a similar room) to verify separation and record a real rehearsal WAV as a replay fallback:

1. Enrol the 2–3 presenters via Continuity (above).
2. Run the conversation script below while recording `phone-rehearsal.wav`:
   ```sh
   .venv/bin/python scripts/live.py --run-dir data/runs/default-plda --delay --device "iPhone" --record data/real/phone-rehearsal.wav
   ```
3. **Checklist — what to look at:**
   - [ ] Continuity connects cleanly and stays connected while passing the phone (no dropouts).
   - [ ] All 2–3 presenters get **distinct colours** at the default threshold (`−13`).
   - [ ] If two voices merge → re-test with `--threshold -10`; if one voice splits → re-test with `--threshold -16`. Write down the winning threshold for the talk.
   - [ ] Enrolled names match the right speakers (if naming confuses two presenters, plan to run with `--no-enrolled` and name them at the end).
   - [ ] The 2 s delayed timeline updates cleanly at turn boundaries and goes blank during the 3 s silence.
   - [ ] Keep `data/real/phone-rehearsal.wav` on disk as your live replay fallback.

---

## Fallbacks (if something goes wrong live)

| Symptom | Fix / command |
|---|---|
| **Two presenters merge into one colour** | Restart with `--threshold -10` (keep holding distance steady; `-10` can split big distance/volume jumps):<br>`.venv/bin/python scripts/live.py --run-dir data/runs/default-plda --delay --device "iPhone" --threshold -10` |
| **One presenter splits into two colours** | Restart with `--threshold -16` (or `-19`):<br>`.venv/bin/python scripts/live.py --run-dir data/runs/default-plda --delay --device "iPhone" --threshold -16` |
| **Continuity won't connect or drops** | Switch to **SonoBus + BlackHole 2ch** (connect Mac to iPhone Personal Hotspot if eduroam blocks UDP):<br>`.venv/bin/python scripts/live.py --run-dir data/runs/default-plda --delay --device "BlackHole"` |
| **Enrolled names are wrong / confusing** | Drop automatic naming and use `Speaker 1..n` (name them in the terminal at the end):<br>`.venv/bin/python scripts/live.py --run-dir data/runs/default-plda --delay --device "iPhone" --no-enrolled` |
| **Phone completely unavailable** | Use the MacBook mic (drop `--device`, add `--no-enrolled` since laptop ≠ phone channel; sit close and speak clearly):<br>`.venv/bin/python scripts/live.py --run-dir data/runs/default-plda --delay --no-enrolled` |
| **Mic or room unusable (last resort)** | Replay the recorded group rehearsal in real time:<br>`.venv/bin/python scripts/live.py --run-dir data/runs/default-plda --delay --replay data/real/phone-rehearsal.wav`<br>Or replay the synthetic 3-speaker VCTK conversation:<br>`.venv/bin/python scripts/live.py --run-dir data/runs/default-plda --delay --no-enrolled --replay data/runs/default/demo_conversation.wav` |

---

## Conversation (~2 min)

**A:** Welcome to our live demo. What you see on the screen is a timeline of who is speaking right now. The system has never heard our voices during training, so it has to work out by itself how many people are talking and who is who.

**B:** And it does that in real time. Every quarter of a second it looks at the last one and a half seconds of audio, turns it into a voice fingerprint, and compares that fingerprint with the speakers it has already seen.

**C:** If the fingerprint doesn't match anybody well enough, it opens a new speaker. That's why a new colour appears on the timeline when someone starts talking for the first time.

**A:** So far, so good. Shall we try some short turns?

**B:** Sure.

**C:** Why not.

**A:** Short turns are harder, because the window still contains the previous voice for a moment.

**B:** That's why we run in delayed mode: everything appears two seconds later, which lets the labels switch cleanly right at the turn boundary instead of lagging behind.

**C:** Before the voice reaches the clustering, a voice activity detector decides which parts are speech at all. We replaced our own energy-based detector with Silero, because ours treated noise as speech.

**A:** Let's see if it notices silence.

*(everyone stays quiet for about three seconds)*

**B:** Nothing should be labelled during that pause. Now let's mix it up a bit: first me, then the two of you.

**C:** Here I am again. I hope it still remembers my voice from earlier.

**A:** And me too. At the end of the session we can name every speaker, and the talk-time statistics at the bottom show who spoke the most.

**B:** Which is probably you.

**A:** Probably. Thanks for watching, that's the end of our demo.
