# InnerSpace

A frozen Qwen3-1.7B walks through Qwen3-1.7B.

The landscape is the 8,000 concepts of [ConceptEyeTaxonomy](https://github.com/anttiluode/ConceptEyeTaxonomy),
each one the residual stream after block 8 at the word in `Item: <word>`. The explorer is the same model. It stands
somewhere in that 2048-dimensional space, feels where things are through the heading ring from
[MotorCircuitLLM2Claude](https://github.com/anttiluode/MotorCircuitLLM2Claude), asks the model what the spot it
stands on is, thinks about where it is, and decides where to go next. You watch it fly through a three.js galaxy of
Qwen's words.

Everything it says, every place it chooses, every reading of a spot comes from Qwen. It is walking through itself.

## Run on Windows

```powershell
cd D:\anttiluode
git clone https://github.com/anttiluode/InnerSpace
cd InnerSpace
python3.13 -m pip install -r requirements.txt
python3.13 server.py
```

The browser opens at http://127.0.0.1:8010. The first start reads the 8,000 words at block 8 (well under a minute
on the 3060) and caches them in `runs/`. The page loads three.js and fonts from the internet. Use the CUDA Python
from the motor-circuit and taxonomy repos.

Options: `--goal "…"`, `--start dream` (the word it wakes up at), `--speed 0.35` (seconds per step), `--steer 1.0`
(LISTEN strength), `--limit 3000` (fewer words), `--port`, `--tiny` (random tiny model, plumbing only).

## On the page

* **The galaxy.** Every star is a word, coloured by its WordNet category (*Colours* shows the key), placed where
  ConceptEyeTaxonomy2's PCA map put it. The stars nearest the explorer light up and get names.
* **The explorer** is the glowing body with its heading ring: 64 neurons around a circle, the bright bump is the way
  it faces. Dashed threads run to its landmarks. The trail shows where it has been. Gold diamonds are *crossings*.
* **The explorer thinks**: its own sentence about where it is and what it wants (Qwen, serif, warm).
* **Where it actually is**: the nearest concepts by cosine. Put it next to what it thinks.
* **The model, shown this exact spot, says**: the spot written into the slot of `Item: thing` after block 8, then
  *What is the item above?*, *What kind of thing…?*, *What does it mean?* The first words are calibrated (what writing
  the spot adds over the empty slot's favourites); the grey ones in brackets are the plain top answers.
* **Felt through the heading ring**: where its landmarks lie relative to its body, computed by the ring, drawn as a
  small compass with the heading up.
* **Journal**: crossings found by the instrument (gold), notes the explorer chose to write (warm italic), LISTEN
  results (pink), and anything you wrote (green).
* **Controls**: edit the goal (or hover the goal bar for ideas), *Whisper* (it hears you on its next decision and
  decides what to do with it), *Go* (send it somewhere yourself), *Listen here*, step speed, listen strength, and
  three cameras: *Cinema* follows it in a slow orbit, *Orbit* is yours to drag, *Galaxy* shows the whole map.

## What the explorer can do

| Action | What happens |
|---|---|
| `GO <concept>` | Any word or short phrase. A phrase that is not one of the 8,000 is read from Qwen on the spot. The body turns toward it through the ring in 45° steps, then walks 7 straight steps |
| `BRIDGE <a> TO <b>` | Goes to *a*, then walks the straight road to *b* in 12 steps while the model reads every step: this is how it looks for borders |
| `TURN LEFT` / `TURN RIGHT` | 45° inside its plane |
| `FORWARD` | One step the way it faces |
| `LISTEN` | The steering test, below |
| `MARK <name>` / `RETURN <name>` | Leave a marker, walk back to one. `home` is where it woke up |
| `NOTE <finding>` | Writes in its journal |

## Who does what

| Step | Done by |
|---|---|
| Choosing where to go and why, writing notes, the thoughts on screen | Qwen as explorer, from a prompt with its goal, the nearest concepts, the model's reading of the spot, what it feels, and what happened lately |
| Saying what a spot is | Qwen as host: the spot alone, written after block 8 into a neutral slot |
| Every turn, and which way the body faces | The heading ring (exact Fourier shifts of a 64-neuron bump) |
| Where a landmark lies relative to the body | The ring's vector step, arg(z_landmark · conj(z_heading)), on the landmark's projection onto the plane |
| Walking | Straight steps through 2048 dimensions |
| Crossings | The instrument: logged when the model's calibrated one-word name for the spot changes to a word it has not given in the last three steps |
| LISTEN | The spot's direction is added to the residual stream after block 8 at every position while Qwen answers *Say what is on your mind right now*, greedy. Shown next to the untouched answer and a random direction of the same size, which is the control |

Qwen never sees coordinates or angles. If its reply cannot be parsed, the body takes one step forward and the page
counts it under *not understood*.

## How the body works

The explorer moves in a 2D plane cut through the 2048-dimensional space. *u* is the way it faced when the plane
was cut and *v* points toward whatever it last turned to face. Forward is cos(h)·u + sin(h)·v, where h is the
ring's heading. A plane through 2048 dimensions has no natural left and right: "right" is the side of *v*, and each
new plane keeps *v* on the same side as the old one, so right stays roughly right as it travels. A landmark whose
road mostly leaves the plane is felt as such ("…but most of the way to it runs outside my plane").

A spot is written back into Qwen rescaled to the median word length, because a blend of words is shorter than a
word (ConceptEye's norm matching). The 3D picture is a map: a spot that is not a word is drawn at the
softmax-weighted mean of its nearest words' places, and the ring is drawn in the 3D plane through the explorer and
the stars it last faced, with its "toward" mark on that star. The walking is real, the picture is a projection.

## Honest limits

* A 1.7B model as explorer wanders more than it researches. It repeats itself and sometimes forgets its goal; the
  page shows that as it happens. A bigger model with hidden states drops in through `--model`.
* Crossings are where the host's one-word name changes. On a road from *a* to *b* the name has to end as *b*, so a
  crossing is a fact about where Qwen's reading turns, not a discovery by itself. What is interesting is where along
  the road it turns and through which words.
* LISTEN at strength 1 may change little at some spots and too much at others. The random control is there so
  that "the model talks differently here" can be told apart from "anything this big changes the model".
* The 8,000 words are WordNet nouns. Verbs, names and phrases exist only when the explorer goes to them.
* Status: built and tested offline with a tiny random model (plumbing) and exact geometry tests. Not yet run on
  Qwen3-1.7B.

## Files

`server.py` threads and web server · `explorer.py` the expedition: perception, actions, journal, LISTEN · `brain.py`
the explorer's prompt and parser · `space.py` the landscape and the body · `ring.py` the heading ring (from
QwenWarehouse / MotorCircuitLLM2Claude) · `qwen.py` reading, writing back, replies, steering · `data/words.json` the
8,000 words, WordNet categories, Qwen's own kind names and the 3D layout from ConceptEyeTaxonomy2 ·
`static/index.html` the galaxy · `test_innerspace.py` offline tests (`python3.13 -m unittest -v test_innerspace`)
