# Design prototype: what to match

Extracted from Zubin's playable prototype (https://claude.ai/artifact/Y1apPppWma952UzmpYx9zr) with his picks
applied: system light/dark, Deep colours, Flat dots, Pad, both timeline views, neutral SF Pro, Springy motion.
Colour math and vocabulary are already ported to `app/Sources/Core/` (PadColor, Feelings). Values are CSS px = pt.

## Palette (only saturated colour on screen is the dots)
| token | dark | light (warm off-white) |
|---|---|---|
| bg | #0d0d10 | #f4f0e9 |
| ink | #ecebf0 | #1d1c20 |
| mute | ink @ 55% | ink @ 58% |
| faint | ink @ 28% | ink @ 30% |
| soft (fills) | white @ 6% | black @ 4.5% |
| soft2 (buttons) | white @ 11% | black @ 8.5% |
| line | white @ 8% | black @ 8% |
Danger text #ff6b62. No shadows, no blur/glass.

## Motion
Springy: cubic-bezier(.34,1.45,.64,1) over 260 ms ≈ SwiftUI `.spring(duration: 0.26, bounce: 0.3)`. Nothing over 300 ms.
Press feedback: scale .92 (round buttons) / .96 (pills) / .86 (dots) in 140 ms. Reduced motion → no movement.

## Screen 1: Input (launch lands here, keyboard up)
- Top bar 44pt: left = timeline button (three small dots in a triangle, mute), centre = "Wednesday, 9:41 PM" (faint, 14pt).
- Text field fills the screen: 25pt medium, line-height 1.35, placeholder "How are you, right now?" (faint), padding 22/4.
- Hint line 13pt mute above the controls (dictation errors/permission only).
- Bottom row: mic 64pt circle (soft2 fill; live = ink fill, bg-coloured glyph, a 2pt ink ring breathing 1.3 s), and a
  "Done" pill 56pt tall, radius 28, ink fill, bg text, 17pt semibold.
- Done stops dictation, then goes to the tag screen. Back from tag returns here with the text intact.

## Screen 2: Tag
- Top bar: back chevron; centre = one-line snippet of the text (14pt mute, "Just a feeling" when empty).
- Preview dot 64pt, live. Under it a 13pt mute line: "Placed from what you wrote. Nudge it if it feels off." /
  "Drag to where you are right now." / (editing) "Move it if it changed."
- Pad: square, width min(330, 44% of screen height), corner radius 32, the colour field drawn from PadColor
  (a small bitmap, e.g. 56×56, scaled smoothly). Faint white @22% cross lines through the centre, inset 12%.
  Axis labels 12pt faint outside the pad: "high energy" top, "low energy" bottom, "unpleasant" left (vertical),
  "pleasant" right (vertical).
- Thumb: 40pt circle, 3pt white border, filled with the live colour. Pulses scale 1.2 over 160 ms and a light haptic on
  crossing a quadrant. When the model suggests, the thumb starts at centre then springs to the suggestion.
- On the pad, the 3 nearest vocabulary words are drawn at their own positions, 12pt semibold, dark ink @78%,
  opacity = max(0, 1 − distance·1.6).
- Chips under the pad: the 5 nearest words plus any already picked. 38pt tall, radius 19, soft fill, 15pt.
  Picked = filled with that word's pad colour, dark text (#16141a) semibold. Tap toggles.
- Footer: switch "Share this dot with friends" (default from settings), then full-width Save pill.
- Save: light haptic, the pill dips to .95, then the timeline opens with the new dot popping in (scale 0→1, spring).

## Screen 3: Timeline (You | Friends)
- Top bar: left = view toggle button (icon shows the *other* view: a strip with two dots for Time of day, a 3+2 dot
  grid for Rows); centre = segmented "You | Friends" (soft track, radius 22, selected = soft2 + ink + semibold).
- Scroll area, newest at the bottom, opens scrolled to the bottom. Per day: date label 13pt mute
  ("Today", "Yesterday", else "Mon, Dec 8"), 12pt top / 16pt bottom padding.
- Rows view: wrapping row, 28pt dots, gap 10.
- Time of day view: a header "6 am · noon · midnight" (11pt faint), then a 30pt tall strip, radius 15, soft fill,
  faint ticks at 9, 12, 15, 18, 21; 22pt dots placed at (hour+min/60−6)/18 clamped to 3...97%, alternately
  nudged ±3pt vertically.
- Friends view: per day, one line per friend: name (13pt mute, 52pt column) then their dots in the same view.
  Below everything an invite card (soft fill, radius 22): "Invite a friend" + Copy/Share button.
- Scrubber on the right edge: 3pt soft2 track; knob 11×30 radius 6 (mute), grows to 40 and ink while dragging; a bubble
  (ink fill, bg text, 13pt semibold) shows the day label being passed. Drag maps linearly to scroll position.
- FAB 66pt ink circle with a plus, bottom centre: new check-in (one tap → input with keyboard).

## Dot detail (sheet, bg fill, top radius 30, grabber 38×5)
84pt dot, "Today, 9:41 PM" 17pt semibold, "Shared with friends" / "Private, stays on this phone" 13pt mute.
Text 19pt (or "No words, just a feeling." mute). Picked word chips. A 120pt mini pad (radius 20) with a 16pt marker.
Buttons: Edit, Delete (danger). Delete shows an undo toast ("Dot deleted · Undo", 4 s).
Edit goes back through input → tag with everything pre-filled.

Friend dot sheet (short): 84pt dot, friend name, "Yesterday, around 3 PM", and
"Friends share dots only. No words, text or exact times."

## Dots
Flat: solid fill, no glow, no edge feather. Multi-stop dots: a conic gradient through the stops with smoothstep
easing between neighbours (24 samples around the circle, starting angle from a hash of the id) plus a radial wash of
the average colour (90% at centre fading to 0 at 64% radius) on top so it never reads as slices.
