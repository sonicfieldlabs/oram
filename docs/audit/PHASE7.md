# Phase 7 · Performance controls and library recovery

Starting point `28fbb3f`. See [the interaction findings](PRODUCT.md) and [library finding S5](README.md).

## Performing and editing

The Mac window and dashboard now identify the selected layer even when L4 is empty. Record and Overdub address the displayed slot. Stop names the recording slot if selection changes. Layer time uses captured frames and travels in the replaceable meter frame. Master capture has separate controls, output and fault state. The Mac shortcuts are Command-Shift-R and Command-Shift-O. The dashboard uses R and O outside text fields. Silence keeps takes. Reset still requires confirmation.

Open **Edit** on a finished layer to set loop markers in seconds. Use the numeric controls, change the time step, apply the loop, or restore the full range. Zoom adds horizontal scrolling without changing the underlying time coordinates. The gain reset targets unity and pan can be centred. The dashboard fade handles also respond to Left, Right and Home. Hit layers expose Retrigger. Mac log rows use server event identities and timestamps. Provider, connection, input, active job and placement cancellation remain visible independently of log history.

The plug-in has adjustable loop markers, Full, editable fades and selected-layer level and playhead readouts. Buttons explain unavailable capture actions. Direct edits and parsed commands share the undoable range operation. Earlier passes implemented local transport priority, connection replacement, stale waveform and search rejection, job ownership, shared state frames and background capture finalization. The dashboard now loads without a remote font request.

## Library

Delete moves the asset folder into a uniquely named directory inside Library Trash. Failure rolls back the index transaction. Startup recovers interrupted moves when the row and revision match. External legacy references only lose their index entry. **Show Trash** opens the local folder. To restore a deliberate deletion, move the individual sound folder back under the same Sounds/year/month and run **Check index**. Reconciliation checks files, restores unindexed assets and reports conflicts without overwriting duplicate IDs. Keep both copies of any conflicts until reconciled. The Mac Reveal action uses the returned local file URL.

Search advances by creation time and ID. Older daemons can still use offsets. New side metadata stores relative paths. Run [phase7.py](phase7.py) to repeat a 50-item SQLite page plus count on temporary records. Median of 21 local trials was 0.72 ms at 1k and 0.75 ms at 10k for indexed paging. Literal substring searches took 1.10 and 5.80 ms respectively. Keep literal search for now. Check index is an explicit maintenance action and holds a database write lock during repair.

## Checks and limits

- Python tests cover interrupted moves, rollback, duplicates, library relocation, concurrent insert/delete and cursor ties. All 1,139 Python tests and 16 dashboard handler fixtures passed locally.
- [Chromium fixture](../../tests/dashboard-browser.cjs) at widths 1040, 760 and 390 exercised keyboard edits, zoom, both themes, reduced motion, pending generation, separate Stop, selection, cancellation and offline input. The setting uses simulated replies.
- The Swift debug build and local fake-daemon reconnect, reversed search, replacement waveform and meter fixture passed. All six native tests passed including editor bounds at 700×520, 760×560 and 1400×1040, plus processor undo and redo.
- VoiceOver, actual Finder behavior in a packaged installation, hardware response and in-host resizing remain manual. For rollback keep Trash and a database copy together. The additive fields and offset fallback allow older readers to open the same assets.

## Independent review

Sol at High identified keyboard selection and repeated Record races, a pan draft that could move to another slot, a stale native start marker, a delayed deletion that invalidated search, and two recovery checks that could miss conflicts. The follow-up guards transport shortcuts, binds pan to the original take, reads the other loop marker from the selected layer, refreshes the active query on delete and checks both the audio and creation timestamp before reconciling. Keyboard fade nudges accumulate pending changes. The master control announces Stop and the adjacent status includes missing frames and partial paths.

The Chromium fixture covers these target changes and keyboard interactions at all three widths. The Swift daemon fixture exercises delayed deletion. The JUCE editor test switches slots and changes just the end before the next timer tick. Python exercises conflicting metadata and unreadable indexed audio.
