# Phase 6 · Playback, analysis and sound

Starting point `b86a899`. The checkout is a listening candidate. Human preference and hardware qualification remain open.

## Reproduction

Run `python -m pytest -q tests/test_phase6.py tests/test_phase5.py tests/test_stable_audio3.py`. The [new fixtures](../../tests/test_phase6.py) and [original observations](AUDIO.md) cover the following cases.

- **A3 and U3.** A generated hit used to repeat. `generate hit of thunder` now ends once, including in a longer mix export. `retrigger layer 2` restarts the selected take without changing mute. Enabling a loop converts a hit to a loop. The archive saves the mode and starts playback fresh. Earlier archives default to loops. Live pan, volume, mute and solo ramp from the previous gain for 5 ms. New sources and offline renders start primed. Silence clears the gain immediately. Loop repair checks local slopes per channel and skips one-shot effects.
- **A4.** The Phase 5 filter still suppressed the 17 kHz fixture at 2× and 48 kHz. A synthetic 512-frame cold read measured 0.00000389 RMS and the prepared read measured 0.00000390. The extreme sampler preparation rule still applies.
- **A5.** The candidate aligns synthesis centres, carries phase across batches, links channels and reinserts isolated attacks. The pitch and polyphase stages use the same rational ratio. At 48 kHz the weak edge on the 440 Hz octave tests now exceeds 0.09 RMS in a 10 ms window. Isolated impulses move at most one frame. A local eight-second stereo phaser call took 134 ms. Its coefficients and character are unchanged.
- **A6.** The earlier 880 Hz octave error is covered by a 75-note sweep at both 44.1 and 48 kHz. Maximum absolute error was 3.06 cents or less. The detector refines local peaks and checks low harmonics. It estimates one pitch in a strong window. Chords and complex noises can still be ambiguous. Both analysis paths use the same fallback on cancelling stereo and report mono retention.
- **A7.** The library keeps the adapter's original float audio at its source rate alongside the playable file. Gain and estimated fourfold peak are recorded in settings. Only previews trim and fade. Timed loops and hits keep their silence. Weighted normalization reached −14 LUFS within 0.01 LU for the three reference tones. Gain is capped at +20 dB and peak at 0.95. Short or ungated material uses RMS. This peak estimate is for gain staging, without a compliance claim.
- **A8.** Adjacent edits merge before the 4 ms blend. Edits preserve all samples outside the selection, including hot input. Continue accepts a full timeline or an explicitly labelled extension. It refuses zero new frames. Edited library audio is float to preserve the source.

## Independent review

Sol at High found a 2.33 peak at a continuation join, source scaling on file edits, a circular boundary on sped-up hits, pre-echo on a decaying kick and two loop controls that left a hit ended. The review also identified an octave error with a strong second harmonic and a seam hidden by an isolated transient. Local tests reproduced the failures. The follow-up uses a bounded crossfade, raw file decode for edits, zero extension and clamped interpolation for hits, a shared transition to loop playback, attack preservation after silence, a narrower pitch tie threshold and a robust neighbourhood slope. The tests include reverse playback and compare prepared export with live interpolation at 1.1×.

## Listening and rollback

Use `python docs/audit/phase6.py /tmp/new-listening-set voice.wav field.wav` with a new output directory and local recordings longer than 0.4 s. Listen at fixed volume, complete ratings.csv for clicks, attack, stereo and preference, then reveal key.csv. An initial local run produced twelve randomized pairs including synthetic percussion, drone, rain, wide ambience, a rough loop and synthesized speech. Every pair matched within 0.001 LU. A real field recording and human scores are outstanding.

`ORAM_DSP_PROFILE=classic` restores the earlier independent-channel stretch. The working build exercises the new timing correction. Set `ORAM_DSP_PROFILE=linked` to include weighted generation gain as well. Ordinary generation retains RMS weighting pending listening. Undo restores a pre-effect take. The library's original.wav preserves decoded source samples, without provider container metadata. Factor in the extra disk space when qualifying a release.
