# Query-Guided Audio Search: When to Stop Zooming
**Question.** How much of a five-minute recording can a tree search skip, compared with checking every
window, before it loses a described sound? Which rule best recognises that the sound is not there?

## Results
| Search and stopping rule | Encoded audio per query | Time per query | Recall | Wrong place | Missed | False alarms |
|---|---:|---:|---:|---:|---:|---:|
| Sliding window, fixed threshold | 590 s | 7.5 s | 35% | 25% | 40% | 0% |
| Sliding window, calibrated threshold | 590 s | 7.5 s | 42% | 35% | 23% | 20% |
| Sliding window, calibrated gain | 590 s | 7.5 s | 47% | 38% | 15% | 20% |
| Tree search, fixed threshold | 251 s | 3.2 s | 33% | 25% | 42% | 0% |
| Tree search, calibrated threshold | 230 s | 2.9 s | 38% | 37% | 25% | 20% |
| Tree search, calibrated gain | 223 s | 2.8 s | 43% | 40% | 17% | 20% |

![Recall against encoded audio](results/recall_vs_audio.png)

- With the gain rule, the tree encodes 62% less audio and finds 26 of 60 sounds, not 28: too close to call.
- A sliding window with a 10 s hop is a strong rival: without a rule, both encode 300 s and it finds 55%, the tree 50%. At 200 s the tree appears to lead (28 against 23 of 60 sounds), but five sounds may be chance.
- No rule wins on both errors. The fixed threshold never raised a false alarm but missed the most sounds; the gain rule missed the fewest but accepted 4 of 20 absent sounds.
- The model limits recall more than the search: even the full scan without a rule finds only 52%.
- If the four queries on a recording share encoded windows, the saving with the gain rule falls to 37%.

*Recall*: present sounds found with overlap (intersection over union) of at least 0.5. *Wrong place*: overlap too low.
*Missed*: no answer. *False alarm*: answer for an absent sound. *Encoded audio*: windows times 10 s, each method alone.
*Time per query*: window encoding times, each measured once, plus search time; not text encoding or audio loading.

## How it works
1. **Recordings:** six sounds of 8 to 14 s, 0 to 15 dB above pink noise. 10 recordings calibrate
   and 20 test; they share sound categories but no clips.
2. **Scores:** the audio-text model CLAP compares 10 s windows with four queries, one without a match.
3. **Search:** the sliding window scores all 59 windows (5 s hop). The tree scores two probes in each of
   8 intervals, then keeps halving the best interval, up to a budget of about 30 windows.
4. **Rules:** accept a score above 0.3 (set in advance), above a calibrated threshold, or with a
   calibrated gain over the recording's mean score (tree: its 16 first probes; sliding window: all
   windows). This total gain replaces the gain from parent to child at each step.

## Reproduce
Python 3.12, CPU only. Only installation and downloads need a network. The run took 314 s on an Intel Core i5-11600K (6 threads).
```
pip install -e ".[dev]"
hf download laion/clap-htsat-fused --revision 365dea6ef167def6676140ed93bbc43f84dabb28 --local-dir assets/laion--clap-htsat-fused
hf download ashraq/esc50 --repo-type dataset --revision e3e2a63ffff66b9a9735524551e3818e96af03ee --local-dir assets/ashraq--esc50
pytest && python run.py
```

## Limits
- Composed recordings are simpler than natural ones; the test has only 60 present and 20 absent queries.
- Sounds are joined from short clips to suit the 10 s window; shorter events need finer windows.
- Windows are encoded one at a time; batching could make the sliding window faster than shown.
- No model trained specifically for this task is compared. Code: MIT. ESC-50 clips: non-commercial licence.
