# Capture Protocol

The repo's largest blocker is not analysis. It is that `ThicknessReading.
measurable` returns `False` for every frame on record, because thickness and
boundary sharpness need **raking light** and no frame has it.

Everything in tier 2 — the thickness map, boundary sharpness, concentration —
is waiting on five photographs and one lamp.

---

## Rule zero — fingertips

**A close, well-lit, raking-light photograph of a fingertip pad is a fingerprint
capture.**

Position 2 as this document originally specified it — camera at 6–8 inches,
light skimming across the pads — is a print rig. It was written into the protocol
without anyone noticing, by the same reasoning that produced everything else
here: optimize for resolving fine surface detail, and fine surface detail on a
fingertip is a biometric.

### It costs nothing to fix

The two signals sit at different spatial frequencies:

| | scale |
|---|---|
| friction ridges | ~0.4–0.5 mm pitch |
| callus boundaries, lesions, plate edges | millimetres to centimetres |

So a low-pass filter sized to ridge pitch **destroys the biometric and leaves
the load structure essentially untouched.** That is a clean separation, not a
trade-off — the same frequency argument `band-not-scale.md` uses to explain why
washing removes grime and not the boundary map, running the other way.

### The rule

- **Aim at the proximal and middle phalanx pads**, where the load markers
  actually are. The distal tip carries the most biometric and the least load
  information — specimen 008's index marker was on the proximal phalanx, not the
  tip.
- **Angle the tips away** from the camera, or keep them out of frame.
- **Blur to ridge pitch and strip EXIF before any frame leaves the device** —
  including before sending it to a model. `blur_radius_px()` computes the
  radius for a given capture scale.
- Findings that survive this unharmed: presence or absence of pad grain, healed
  lesions, plate boundaries, everything the band readout uses. Nothing the repo
  measures needs ridge detail.

`CaptureSession.biometric_safe` returns `False` until this is handled, and
`problems` reports it first.

### And it already applied to the hold-out protocol

`calibration-standard.md` says never publish a stimulus image — publishing spends
it. Rule zero is the stronger version: a fingertip frame should not leave the
device unblurred **even unpublished**, because transmission is not the same as
publication and neither is reversible.

---

## Build this first — the raking-light stage

One object. Everything else in this document depends on it, and nothing else in
this repo is worth building until it exists.

**Why a jig rather than discipline.** Each frame currently costs a fiddly setup:
remember the angle, guess the height, brace the phone, hope it matches last
time. Habits do not survive at five minutes of setup; they survive at ten
seconds. The jig converts a recurring cost into a one-time cost, which is the
only thing that makes the scheduled trigger below realistic. It is not an
accessory to the protocol — it *is* the protocol, made repeatable.

### Spec

| part | requirement | why |
|---|---|---|
| **base** | flat board, matte, dark neutral (charcoal or black). Dark fleece over cardboard works. | reflections off the base are fill, and fill destroys the terminator |
| **light** | one LED, fixed at **1–3 cm above the board plane**, at one edge, aimed across it | height is the single failure repeated in every frame so far. Above the hand grazes *along* the surface; at the plane it crosses *across* |
| **light distance** | fixed and marked | a moving source changes the shadow length, and shadow length is the reading |
| **hand position** | outline or tape marks on the board | so the same zones fall under the same rake every time |
| **camera** | fixed height and spot — marks on the table, a stack of books, anything rigid | motion blur has cost more detail here than light angle has |
| **scale reference** | **a ruler or coin in frame, every shot** | see below |
| **exposure reference** | a neutral gray patch in frame | otherwise apparent thickness is confounded with exposure |

Cost is near zero. Cardboard, dark cloth, a block to set the LED height, tape
marks, a book stack. The precision that matters is *repeatability*, not
accuracy — the same wrong angle every time is usable; a different right angle
each time is not.

### The gap this fixes, which the protocol had missed

**No frame in the specimen series contains a scale reference.** Every thickness
figure in this repo is in normalized units with no way to convert to millimetres
and no way to compare across sessions — a map from March and a map from August
cannot be put side by side, because nothing establishes that a pixel means the
same thing in both.

A ruler at the edge of frame is free and it is currently missing from every
measurement the repo claims to make. Same for the exposure reference: without a
known-neutral patch, "thicker" and "brighter" are the same signal.

This is a protocol defect, not an operator one. It should have been rule zero.

Reader rule (2026-12-09): a frame with no object of known size gets proportions only and SCALE: UNKNOWN; see known_failure_cases.md, 'scale-free read'.

### What it unblocks, in order

1. **Position 5 becomes repeatable**, so `ThicknessReading.measurable` can return
   `True` for the first time and tier 2 stops being theoretical.
2. **The knuckle positions run on the same stage** — reorient the hand, keep the
   light. That moves the knuckle scar field from `TESTIMONY` to `MEASURED`.
3. **Frames become comparable across time**, which is what a dated band series
   requires and what the calibration standard is waiting on.
4. **Counterfaces go on the same stage.** Boot soles and tool handles photograph
   under the same rake, and `WearSystem.is_complete_specimen` can stop returning
   `False`.

### First three shots once it is built

- **Both hands, position 5.** The bilateral pair under raking light. Nothing in
  the series has this, and it is the frame that resolves the state.
- **Both hands, knuckle position B** — loose fist, light skimming the MCP ridge.
  The one question asked of this repo that no frame has answered.
- **One boot sole.** Because it is on the same stage, costs one more minute, and
  is the only instrument here that scales past one body.

---

## The five positions

| # | position | hand | camera | light | resolves |
|---|---|---|---|---|---|
| 1 | **palm flat** | palm up, flat as a table; fingers spread moderately — not stretched, not closed; thumb abducted ~45° | directly above, 12–18 in | single source, side, skimming | crease map, zone coverage, gross girth |
| 2 | **fingertips** | relaxed, palm up, fingers slightly curled as if holding a softball | close, 6–8 in, focused on the pads | side, skimming across the pads | pad texture, proximal phalanx pad markers |
| 3 | **thenar** | thumb extended, palm rotated ~30° toward camera, thenar facing the light | from the thumb side, close | raking across the thenar mass | thenar volume, thumb crotch, thumb pad |
| 4 | **dorsal** | back of hand up, flat; fingers together or slightly spread | directly above | side, same angle as position 1 | dorsal event marks, vein and tendon relief, MCP state |
| 5 | **lateral raking** | flat, palm up | from the wrist side, ~30° off vertical | opposite side — camera at 6 o'clock, light at 12 | **thickness map**, boundary sharpness, hypothenar relief |

**Position 5 is the one that unblocks tier 2.** Without it the state readout
stays ambiguous no matter how many other frames exist.
`CaptureSession.resolves_tier_2` checks for exactly that position in raking
light, and nothing else satisfies it.

---

## The five rules

| | rule | why |
|---|---|---|
| 1 | **Both hands, all five positions, same session** | bilateral comparison is its own control. Asymmetric load distribution — one hand loading precision grip, the other loading a stabilizer — is readable only across the pair. |
| 2 | **Same light geometry every frame** | comparison across time requires it. A state that changes because the lamp moved is not a finding. |
| 3 | **Shoot before and after any dirty work** | the paired grime control: same hands, one variable. This is the demonstration in `known_failure_cases.md`, produced on purpose instead of by accident. |
| 4 | **Shoot on a schedule, not when something happens** | the narrative gate. Disposition-gated capture samples the anomaly and hides the maintained baseline — the opposite of what the band readout needs. |
| 5 | **Keep a dated log** | "Monday, post-shower, 70 hr driving week, yard work Saturday" is enough. The map integrates a load history; without the history the image is uninterpretable. |

`CaptureSession.problems` reports every one of these that a session misses,
rather than accepting the frames and discovering later that they cannot be read.

### The trigger, specifically

```
current gate    notice → decide → photograph      ← depends on disposition
replaced by     fuel stop · odometer crossing a round number ·
                week rollover · log entry
```

`Trigger.NOTICED_SOMETHING` exists in the enum and `is_scheduled` returns
`False` for it. The failure mode is named rather than omitted, so a session
built on it says so in its own report.

**The boring frames are the expensive ones.** No incentive in any population
produces them, which is why the fix has to be a trigger and not a resolution.

---

## Equipment: one light is the specification, not a compromise

Worth stating plainly, because the intuition runs the wrong way.

**A single hard source is the requirement.** Two lights, a softbox, a bounce, or
ordinary room light all produce *fill* — and fill is what erases the shadow that
carries the thickness information. The measurement lives in the terminator
between a raised zone and a thin one, and fill light climbs into it and flattens
it out.

So one bare LED is the correct instrument. What matters is not how many lights
there are but:

| | requirement | why |
|---|---|---|
| **kill the ambient** | shoot in a dark room, that lamp only | any second source is fill, and fill destroys the reading |
| **get it LOW** | near the plane of the hand, not above it | height is the single most common failure. Light from above grazes *along* the surface; the map needs it crossing *across* |
| **flat surface, not vertical** | hand on a table, not pressed to a wall | pressing distorts the tissue being measured |
| **camera perpendicular** | to the hand's plane, not to the light | position 5 puts them opposite each other on purpose |
| **brace the phone** | table edge, book, anything | motion blur has cost more detail in this series than light angle has |

Every one of those is free. None of them is a hardware problem, and a better
camera fixes none of them.

The specimen series has failed on **height and blur**, repeatedly — not on
equipment.

---

## What this unblocks, in order

1. **Tier 2 becomes measurable at all.** Currently every state readout in this
   repo returns `unresolved` or `NOT MEASURABLE`.
2. **The band thresholds stop being stipulated.** `ContrastThresholds` ships
   with `is_evidence_based` returning `False` for every value. A dated series in
   consistent light is what replaces them.
3. **The calibration standard gets its first entries.** Load history, dated
   band-state series, maintenance practice — the fields in
   `calibration-standard.md` that exist only as schemas.
4. **The seasonal prediction becomes testable.** Failure rate peaking at
   transitions rather than at peak load needs a dated series across a shoulder
   season, and nothing else.

---

## Status

Not run. The protocol is five photographs, one lamp, and a notebook line, and it
is the cheapest thing standing between this repo and its own tier-2 metrics.

Everything specified here is geometry and cadence. None of it is stipulated in
the sense the rest of the repo uses that word — there are no thresholds to
falsify, only a procedure to follow or not follow.
