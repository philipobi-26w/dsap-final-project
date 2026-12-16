# Live demo runbook (whole-talk second monitor, PLDA 1.5 s delayed)

**Format:** No separate "Live demo" slide. The live matplotlib window runs on a **second monitor for the entire talk**, showing the real-time speaker timeline and talk-time bars while **Pau, Philip, and Francois** pass the iPhone between sections (and during Q&A).
**Model:** VCTK-tuned **PLDA 1.5 s, delayed mode** (`data/runs/default-plda`, tuned threshold `−13`, 2 s delay).
**Primary mic:** iPhone via **Continuity** (`--device "iPhone"`). **Backup mic:** SonoBus + BlackHole 2ch (`--device "BlackHole"`).

Run every command below from the repo root (or `.worktrees/demo`) with `.venv/bin/python` — never `uv run`, and never write to `data/runs/default`.

---

## 1. Pre-talk enrolment (before 17:00, via Continuity)

Everyone who should be named automatically must enrol **through the same iPhone/Continuity channel** (`enrolment.py` concatenates every WAV under `enrolled/<NAME>/`). Check who is currently enrolled:
```sh
ls -la data/runs/default-plda/enrolled/
```
*(Philip is already enrolled via Continuity. If you switch to SonoBus backup, delete `data/runs/default-plda/enrolled/` and re-enrol or run `--no-enrolled`.)*

Before the talk, connect the iPhone via Continuity (Auto-Lock → Never, Low Power Mode off, Continuity Camera on, select iPhone in Mac System Settings → Sound → Input), then enrol **Pau** and **Francois** (~15 s each, holding the phone at ~15–20 cm):

```sh
# Enrol Pau (15 s)
.venv/bin/python scripts/enrol.py Pau --run-dir data/runs/default-plda --record 15 --device "iPhone"

# Enrol Francois (15 s)
.venv/bin/python scripts/enrol.py Francois --run-dir data/runs/default-plda --record 15 --device "iPhone"
```
*(To re-enrol Philip if needed: `rm -rf data/runs/default-plda/enrolled/Philip` then run the same command with `Philip`.)*

Sample ~15 s enrolment paragraphs (read at normal presentation volume):
- **Pau:** The quick brown fox jumps over the lazy dog, while seven bright yellow birds sing in the old oak tree. Every morning I check the weather, pack my bag, and cycle to the university along the river.
- **Francois:** When sunlight strikes raindrops in the air, they act as a prism and form a rainbow. My favourite foods are fresh bread, sharp cheese and a cup of strong black coffee on a cold winter day.
- **Philip:** Please call Stella and ask her to bring these things with her from the store: six spoons of fresh snow peas, five thick slabs of blue cheese, and maybe a snack for her brother Bob.

---

## 2. 5-min group check (before 17:00, with Pau, Philip & Francois)

Run once with all three presenters before the talk to verify separation, naming, and record a real rehearsal WAV as a replay fallback:

```sh
.venv/bin/python scripts/live.py --run-dir data/runs/default-plda --delay --device "iPhone" --record data/real/phone-rehearsal.wav
```

**Checklist — what to look at:**
- [ ] Continuity connects cleanly and stays connected while passing the phone between Pau, Philip, and Francois (no dropouts).
- [ ] All three get **distinct colours** and their enrolled names (**Pau**, **Philip**, **Francois**) at default threshold `−13`.
- [ ] If two voices merge → re-test with `--threshold -10`; if one voice splits → re-test with `--threshold -16`. Note the winning threshold for the talk.
- [ ] If naming confuses two presenters → plan to run with `--no-enrolled` (pure `Speaker 1..n`) and name them at the end.
- [ ] The 2 s delayed timeline updates cleanly at handoffs and stays blank during silence.
- [ ] Keep `data/real/phone-rehearsal.wav` on disk as your live replay fallback.

---

## 3. Starting the live window before the talk (second monitor)

1. **Before stepping up:** Confirm iPhone Auto-Lock = Never, Low Power Mode = off, and verify the device is listed:
   ```sh
   .venv/bin/python -c "import sounddevice as sd; print(sd.query_devices())"
   ```
2. **Launch `live.py` before slide 1** (add `--threshold -10` or `-16` only if the group check needed it):
   ```sh
   .venv/bin/python scripts/live.py --run-dir data/runs/default-plda --delay --device "iPhone" --record data/real/phone-live.wav
   ```
3. **Place on the second monitor:** Drag the matplotlib window onto the second screen and maximize/fullscreen it so the audience can watch the timeline and talk-time bars update live throughout the whole presentation.
4. **During the talk — phone-passing rules:**
   - **Talk only while holding the phone.** Wait until the handoff is complete before starting your section.
   - **Keep a consistent distance (~15–20 cm from your mouth).** Big distance jumps (+10 dB closer) can split one voice into two speakers.
   - **Leave a ~0.5–1 s pause** while handing the phone over, and pass it gently (avoid loud thumps).
   - **Q&A:** Any un-enrolled voice (e.g. an audience member or TA handed the phone) automatically opens a new colour labelled `Speaker N` — great live demonstration of open-set attribution.

---

## 4. End of the talk (wrapping up the session)

1. **Close the matplotlib window** (red close button or `Cmd+W`) to stop recording cleanly — don't `Ctrl+C` the terminal or the export won't run.
2. **Name any un-enrolled speakers in the terminal:** `live.py` prompts `Name for Speaker N (Enter keeps it):` for anyone not already matched to Pau/Philip/Francois (e.g. type a name for a Q&A speaker, or press Enter to keep `Speaker N`).
3. **Automatic export:** `live.py` saves `segments.csv`, `stats.csv`, and `timeline.png` to `data/runs/default-plda/sessions/<YYYYMMDD-HHMMSS>/` and prints the final talk-time summary table in the terminal (and the raw audio is saved in `data/real/phone-live.wav`).

---

## 5. Fallbacks (if something goes wrong live)

| Symptom | Fix / command |
|---|---|
| **Two presenters merge into one colour** | Restart with `--threshold -10` (keep holding distance steady; `-10` can split big distance/volume jumps):<br>`.venv/bin/python scripts/live.py --run-dir data/runs/default-plda --delay --device "iPhone" --threshold -10` |
| **One presenter splits into two colours** | Restart with `--threshold -16` (or `-19`):<br>`.venv/bin/python scripts/live.py --run-dir data/runs/default-plda --delay --device "iPhone" --threshold -16` |
| **Continuity won't connect or drops** | Switch to **SonoBus + BlackHole 2ch** (use iPhone Personal Hotspot if eduroam blocks UDP):<br>`.venv/bin/python scripts/live.py --run-dir data/runs/default-plda --delay --device "BlackHole"` |
| **Enrolled names are wrong / confusing** | Drop automatic naming and use `Speaker 1..n` (name them in the terminal at the end):<br>`.venv/bin/python scripts/live.py --run-dir data/runs/default-plda --delay --device "iPhone" --no-enrolled` |
| **Phone completely unavailable** | Use the MacBook mic (drop `--device`, add `--no-enrolled` since laptop ≠ phone channel; sit close and speak clearly):<br>`.venv/bin/python scripts/live.py --run-dir data/runs/default-plda --delay --no-enrolled` |
| **Mic or room unusable (last resort)** | Replay the recorded group rehearsal in real time:<br>`.venv/bin/python scripts/live.py --run-dir data/runs/default-plda --delay --replay data/real/phone-rehearsal.wav`<br>Or replay the synthetic 3-speaker VCTK conversation:<br>`.venv/bin/python scripts/live.py --run-dir data/runs/default-plda --delay --no-enrolled --replay data/runs/default/demo_conversation.wav` |

---

## Optional rehearsal script (~2 min, for the 5-min group check)

Use this during the pre-talk group check with **Pau (A)**, **Philip (B)**, and **Francois (C)** to test long turns, short turns, handoffs, and silence:

**A (Pau):** Welcome to our live demo. What you see on the screen is a timeline of who is speaking right now. The system has never heard our voices during training, so it has to work out by itself how many people are talking and who is who.

**B (Philip):** And it does that in real time. Every quarter of a second it looks at the last one and a half seconds of audio, turns it into a voice fingerprint, and compares that fingerprint with the speakers it has already seen.

**C (Francois):** If the fingerprint doesn't match anybody well enough, it opens a new speaker. That's why a new colour appears on the timeline when someone starts talking for the first time.

**A (Pau):** So far, so good. Shall we try some short turns?

**B (Philip):** Sure.

**C (Francois):** Why not.

**A (Pau):** Short turns are harder, because the window still contains the previous voice for a moment.

**B (Philip):** That's why we run in delayed mode: everything appears two seconds later, which lets the labels switch cleanly right at the turn boundary instead of lagging behind.

**C (Francois):** Before the voice reaches the clustering, a voice activity detector decides which parts are speech at all. We replaced our own energy-based detector with Silero, because ours treated noise as speech.

**A (Pau):** Let's see if it notices silence.

*(everyone stays quiet for about three seconds)*

**B (Philip):** Nothing should be labelled during that pause. Now let's mix it up a bit: first me, then the two of you.

**C (Francois):** Here I am again. I hope it still remembers my voice from earlier.

**A (Pau):** And me too. At the end of the session we can name any unknown speakers, and the talk-time statistics at the bottom show who spoke the most.

**B (Philip):** Which is probably you.

**A (Pau):** Probably. Thanks for watching!
