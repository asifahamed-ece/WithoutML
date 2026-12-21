# Music false-alarm test: protocol

Written and committed before any music test was recorded. Results are reported
in full, whatever they show.

## Question

How often does each detector mistake music for a siren, using the same 3-of-4
vote, the same clips, the same volume and the same board position?

## Songs (fixed before testing)

The first two non-live results of each YouTube search below, plus the song in
which a DSP false alarm was first seen. Hindi songs were removed at the user's
request after the first run was stopped part-way; that partial run is not
scored.

| Genre (search) | Song | Video |
|---|---|---|
| NCS progressive house | Jim Yosef - Firefly | x_OwcYTNbHs |
| NCS progressive house | Elektronomia - Energy | fzNMd3Tu1Zw |
| punjabi songs | For A Reason, Karan Aujla | -YlmnPh-6rE |
| punjabi songs | Straight Up, Karan Aujla | 78iVnV4HU9Y |
| indian classical flute instrumental | Hariprasad Chaurasia, flute | M_qRB-HbOpg |
| indian classical flute instrumental | Krishna theme, flute | mGC-S7n_HkE |
| tamil songs | Veezha Veera | -ZnYdmreOrk |
| tamil songs | Aeroplane | jturxcajQgg |
| lofi hip hop | 1 A.M Study Session | lTRiuFIWV54 |
| lofi hip hop | Best of lofi hip hop 2021 | n61ULEU7CO0 |
| first seen | Janji - Heroes Tonight | 3nQNiWdeH2Q |

## Procedure

1. Same setup as the live siren test: laptop speakers about 15 cm from the
   board, system volume 142%, YouTube volume 100%.
2. Each song plays from 0:30 for 30 s at normal speed, then again from 0:30 for
   30 s at 2x speed. All 1x segments come first, in the order above, then all
   2x segments. Same order for both detectors; DSP first.
3. The board is not reset during the run. `scripts/log_serial_timed.py` stamps
   every serial line with the PC clock, and the browser records when each
   segment starts and stops. If an advert plays, the segment starts after it.

## Scoring (`scripts/score_music_test.py`)

- A vote decision counts for a song only if its whole 4.16 s window falls
  inside that song's segment.
- A false alarm is any vote that says siren. Every song is reported, along
  with the 1x and 2x totals.
- Single-block calls are reported too: ML blocks at 0.75 confidence or more,
  DSP blocks whose decision is siren.

## Limits

- Phone-quality YouTube audio through laptop speakers, in one room.
- 11 songs chosen by search rank, not a representative sample of music.
- The 2x condition is artificial; it raises pitch and speeds up slides.
