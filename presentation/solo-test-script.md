# Solo real-mic test script

Setup: MacBook on the desk, AC running as usual, nothing else playing. Speak at normal volume. *Italics* are instructions, don't read them.

## 1. Enrolment (~15 s)

`uv run python scripts/enrol.py Philip --record 15`

*Sit about 50 cm from the laptop. Start reading as soon as the recording starts and read at a steady pace until it stops:*

> The quick brown fox jumps over the lazy dog, while seven bright yellow birds sing in the old oak tree. Every morning I check the weather, pack my bag, and cycle to the university along the river. On rainy days I take the tram instead, and read the news on my phone.

## 2. Recording (~3 min)

`uv run python scripts/live.py --record data/real/solo1.wav`

*Wait about 3 s after the window opens before you start talking. Close the window when you're done.*

**Part A: close, about 50 cm (long turns)**

> Hello, this is a test recording for our speaker attribution project. I'm sitting at my desk at home, and the air conditioning is running in the background. The system should notice that only one person is talking, and it should keep me as the same speaker the whole time.

*(pause about 3 s)*

> Our pipeline turns every one and a half seconds of audio into a voice fingerprint. It compares each new fingerprint with the speakers it has already heard, and if nothing matches well enough, it opens a new speaker. For a single voice, that should never happen.

*(pause about 2 s)*

**Part B: short turns with pauses**

> Okay.

*(pause 2 s)*

> Yes, that's right.

*(pause 3 s)*

> Let me think about that for a second.

*(pause 2 s)*

> No.

*(pause 4 s)*

> Short phrases are harder, because the window doesn't contain much voice.

*(pause 2 s)*

**Part C: silence (AC only)**

*Stay completely quiet for about 20 s. Don't type or move the laptop.*

**Part D: far, about 1 m (lean back or step back, same volume)**

> Now I'm sitting about one metre away from the laptop. The microphone picks up more of the room and more of the air conditioning, so the voice sounds thinner and more distant. This is closer to what happens in a real meeting, where not everyone sits right next to the microphone.

*(pause about 3 s)*

> Let's see whether it still recognises me as the same person, or whether it thinks a new speaker has joined.

*(pause about 2 s)*

**Part E: back close, different speaking style**

*Move back to about 50 cm.*

> And I'm back at the desk. Let me try speaking a bit faster and more casually, like in a normal conversation: so yesterday I went to the supermarket, and they had run out of almost everything, which was annoying, but at least the bakery was still open.

*(pause about 2 s)*

> *(quieter, almost mumbling)* Sometimes people also speak quietly, like this, which makes it harder.

*(pause about 2 s)*

> *(normal again)* That's the end of the test recording. Thanks.

*Wait about 3 s, then close the window. When the terminal asks for names, type `Philip`.*

## 3. Labelling in Audacity

1. Open `data/real/solo1.wav`.
2. Select each stretch you spoke, from the first word to the last, and press Cmd+B, then type `Philip`. One label per sentence or phrase is fine; gaps shorter than about 0.5 s stay inside the label.
3. Leave the pauses, the 20 s silence and the start and end unlabelled.
4. Export with File → Export → Export Labels… to `data/real/solo1.txt`.
