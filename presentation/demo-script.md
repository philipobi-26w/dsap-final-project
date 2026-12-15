# Live demo script

Rules for the readers: speak at normal volume about 50–80 cm from the laptop, never talk over each other, and leave a short breath (~0.5 s) between turns. Each person's first turn is long on purpose, so the system has enough voice to start that person's cluster.

## Enrolment (each person, ~15 s)

`uv run python scripts/enrol.py NAME --record 15`, then read your own paragraph:

**A:** The quick brown fox jumps over the lazy dog, while seven bright yellow birds sing in the old oak tree. Every morning I check the weather, pack my bag, and cycle to the university along the river.

**B:** When sunlight strikes raindrops in the air, they act as a prism and form a rainbow. My favourite foods are fresh bread, sharp cheese and a cup of strong black coffee on a cold winter day.

**C:** Please call Stella and ask her to bring these things with her from the store: six spoons of fresh snow peas, five thick slabs of blue cheese, and maybe a snack for her brother Bob.

## Conversation (~2 min)

`uv run python scripts/live.py --record data/real/rehearsal1.wav`

**If it goes wrong live** (demo model: UBM + LDA, 1.5 s, cosine; tuned thresholds 0.1 online / 0.3 delayed; see `data/experiments/real-mic-ubm/README.md`):
- Two of us share one colour (merged): restart with `--threshold 0.2` (online). Don't go higher online; from 0.3 one voice starts to split. With `--delay`, use `--threshold 0.35`.
- One of us gets two colours (split): restart with `--threshold 0.0`.
- Nothing works (mic, room): replay the rehearsal, `uv run python scripts/live.py --replay data/real/rehearsal1.wav`, or the synthetic conversation `--replay data/runs/default/demo_conversation.wav`.
- The delayed mode (`--delay`) doesn't fix merging; it only makes the labels switch on time.

**A:** Welcome to our live demo. What you see on the screen is a timeline of who is speaking right now. The system has never heard our voices during training, so it has to work out by itself how many people are talking and who is who.

**B:** And it does that in real time. Every quarter of a second it looks at the last one and a half seconds of audio, turns it into a voice fingerprint, and compares that fingerprint with the speakers it has already seen.

**C:** If the fingerprint doesn't match anybody well enough, it opens a new speaker. That's why a new colour appears on the timeline when someone starts talking for the first time.

**A:** So far, so good. Shall we try some short turns?

**B:** Sure.

**C:** Why not.

**A:** Short turns are harder, because the window still contains the previous voice for a moment.

**B:** That's also why the labels switch about a second late. The delayed mode fixes most of that, but then everything appears two seconds later.

**C:** Before the voice reaches the clustering, a voice activity detector decides which parts are speech at all. We replaced our own energy-based detector with Silero, because ours treated noise as speech.

**A:** Let's see if it notices silence.

*(everyone stays quiet for about three seconds)*

**B:** Nothing should be labelled during that pause. Now let's mix it up a bit: first me, then the two of you.

**C:** Here I am again. I hope it still remembers my voice from earlier.

**A:** And me too. At the end of the session we can name every speaker, and the talk-time statistics at the bottom show who spoke the most.

**B:** Which is probably you.

**A:** Probably. Thanks for watching, that's the end of our demo.
