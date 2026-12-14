# The Void: MVP spec (copy of Zubin's Claude Doc, Dec 13 2026)

Source of truth: https://claude.ai/artifact/NPk6XmrFFfhQXMxdT3D7q1 (Tier 1 + Tier 2 only; Tier 3 explicitly out)
Design reference (playable web prototype): https://claude.ai/artifact/Y1apPppWma952UzmpYx9zr

## Overview

The Void is a native iPhone check-in app. You open it, type or speak how you feel, tag the feeling, and it becomes a coloured **dot**. You scrub back through your dots and your friends' dots. It's inspired by How We Feel, but simpler and calmer.

This spec is standalone: whoever builds it (human or agent) should need nothing else. It's ordered by a hierarchy of needs. Tier 1 is about 97% of the value and ships first. Tier 2 is the feel. Everything else is out of the MVP.

**Rule for builders:** do not scope creep. If a feature isn't in Tier 1 or Tier 2 below, don't build it, stub it, or add hooks for it. When in doubt, cut.

### Invariants (never broken)
1. **Emotion ML runs on device.** No check-in text or audio leaves the phone for classification. No server model, no API call.
2. **The UI never waits on ML.** Classification runs off the main thread. Typing, dictation and scrolling stay at 60/120 fps whether or not a model is loaded.
3. **Tagging works with no ML at all.** The model only pre-selects a suggestion; the user can always tag by hand in one gesture.
4. **Audio input is streaming dictation.** Words appear as you speak, not after you stop.
5. **Friends see dots only.** Never check-in text, audio or titles.
6. **Native iOS** (Swift + SwiftUI). No cross-platform framework, no web views.

## Tier 1: core flow (the MVP)

Three things: a tight check-in input, dead-simple emotion tagging, and a way to review your past and your friends' dots. Many check-ins per day is normal.

### 1. Check-in input
1. The app opens straight to the input: keyboard up, cursor in the field, no home screen in between. Target: field ready in under 400 ms from a warm launch.
2. **Type:** a plain multiline text field.
3. **Speak:** one mic button toggles streaming dictation into the same field. Use the Apple Speech framework: `SFSpeechRecognizer` with `requiresOnDeviceRecognition = true`, or the iOS 26 `SpeechAnalyzer`/`SpeechTranscriber` where available. Partial results stream in live, and the user can edit text mid-dictation.
4. Typing and dictation can mix in one check-in. Audio isn't stored in the MVP, only the text.
5. Empty text is allowed: a check-in can be a tag alone.
6. A **Done** action moves to tagging. Nothing is saved until the tag is set.

### 2. Emotion tagging
Model it on How We Feel's mood meter. There are two axes, **energy** (low to high) and **pleasantness** (unpleasant to pleasant), giving four quadrants:
- red: high energy, unpleasant
- yellow: high energy, pleasant
- blue: low energy, unpleasant
- green: low energy, pleasant

1. The tagging screen is one square 2D pad. The user drags a single thumb anywhere on it. Position is stored as continuous values `energy` and `pleasantness`, each in -1...1. This is the whole required interaction.
2. The pad shows a small set of feeling words near the thumb (e.g. 3 to 5 for the current region). They come from a fixed vocabulary of about 40 to 60 words placed on the grid. The user may tap one or more words; words are optional.
3. **ML suggestion (optional magic):** if a model is available, it reads the check-in text before the pad appears, pre-places the thumb, and pre-highlights words. The user nudges and confirms. If the model is slow, missing or unsure, the thumb starts at centre and nothing blocks.
4. One tap on **Save** commits. A haptic tick plays, then the new dot animates into the timeline.

### 3. The dot
1. A dot is a circle whose colour comes from the thumb position. The colour blends continuously across the four quadrant colours: a bilinear blend over the pad, in a perceptual space such as OKLab, not RGB. The centre is a soft neutral.
2. If the picked words sit in different regions, the dot is a smooth gradient between their colours (an angular or radial mesh gradient with soft blending). **Never** hard slices or pie wedges; the old version sliced naively, and that's the thing to fix.
3. Size is fixed in the MVP. Rendering must stay cheap: hundreds of dots on screen while scrolling.

### 4. Review: your dots and friends' dots
1. The main screen after the first check-in is a vertical, scrubbable timeline of dots. Newest is at the bottom, grouped by day with a quiet date label. A day's many dots sit in a row or loose cluster.
2. A scrubber (drag along the edge) jumps through days and months fast.
3. Tap a dot to see its check-in: time, text, feeling words and the pad position. Edit the text and tag, or delete it.
4. **Friends:** a second view (or a toggle) shows each friend's dots on the same timeline shape. Dots only: no text, no words, and no times finer than the hour.
5. **Sharing:** each check-in has a share switch. Its default is set once in settings (shared or private). Private dots never leave the device.
6. **Adding friends:** the simplest thing that works. Share an invite link or code; accepting it makes the two people mutual friends. No search, and no profiles beyond a display name.

### Tier 1 done means
- [ ] Launch to typing in under half a second; dictation streams live
- [ ] Tag a check-in by hand in one drag and one tap
- [ ] Dots blend smoothly, with no slices
- [ ] Scroll a year of dots (say 2,000) without a dropped frame
- [ ] A friend sees my shared dots and nothing else
- [ ] Everything works in airplane mode except friends

## Tier 2: how it feels

The UI should be exceptionally clean, calm, flat, soft and very reactive. Build Tier 1 first, then spend effort here before anything else.

- **Flat and soft:** no skeuomorphism, no heavy shadows, no glassy chrome. Large rounded shapes, generous spacing, one quiet neutral typeface (SF Pro).
- **Calm palette:** a near-black or warm off-white background that follows system dark/light. The only saturated colour on screen comes from the dots.
- **Reactive:** every touch answers within one frame. The pad's colour and the preview dot update live as the thumb moves. Use spring animations, short and damped; no animation runs over 300 ms.
- **Haptics:** a light tick on save, and when the thumb crosses into a new quadrant.
- **Few screens:** input, tag pad, timeline, friends, settings. No tab bar if gestures can do the job, and never more than two taps to start a new check-in.
- **Empty and quiet:** no streaks, badges, nagging notifications, onboarding carousels or prompts in the MVP. One optional daily reminder time in settings is the limit.

### Design picks (Zubin chose these in the prototype on Dec 13, 2026; they're the defaults for the build)

| Choice | Pick |
| --- | --- |
| Background | Follows system light or dark |
| Dot colours | Deep: high energy unpleasant #d9262f, high energy pleasant #f29d00, low energy unpleasant #2741cf, low energy pleasant #0e9466, centre neutral #8f8a99 |
| Dot style | Flat: solid fill, no glow or feathered edge |
| Tagging | The 2D pad with one thumb |
| Timeline | Both views, switched by one button on the timeline: time of day (dots placed along a 6 am to midnight strip per day) and rows (dots in a wrapping row per day) |
| Type | Neutral sans (SF Pro) |
| Motion | Springy: short, slightly overshooting springs, under 300 ms |

## Out of scope for the MVP (Tier 3)
These are "sauce on top". Don't build, stub, or design for them now.
- BeReal-style photo check-ins, or the app as the single place for all check-ins
- Storing or replaying audio
- Insights, charts, trends, weekly summaries, AI reflections or journaling prompts
- Comments, reactions, feeds, follower counts, or any social beyond mutual friends seeing dots
- Generated titles for check-ins (keep the experiments on the Mac out of the MVP)
- Widgets, Apple Watch, Mac, iPad, Live Activities, Siri or Shortcuts
- Health app sync, calendar or location context
- Export, themes, custom colours, dot sizes by intensity
- Any account system beyond what friend sharing needs

## Tech and build notes
The defaults below are recommendations. A builder may swap one only if the swap keeps every invariant.

### Stack
- Swift and SwiftUI, targeting iOS 26. It must run on an iPhone 14 Pro, which has no Apple Intelligence, so nothing may depend on Foundation Models.
- Local store: SwiftData. Personal sync across your own devices: iCloud (CloudKit private database).
- Friends: CloudKit sharing. Each user has one shared zone holding only their shared dot records, and an invite is a `CKShare` link. No custom backend.

### Emotion model
An earlier attempt ran a large Liquid model through chat completions and made the UI laggy. Do the opposite:
1. Use a small text classifier distilled on GoEmotions (28 labels), e.g. a MiniLM or DistilRoBERTa variant, converted to Core ML and quantised, ideally under 30 MB.
2. Run it on a background task after Done is tapped (or debounced while typing), with a 300 ms budget. If it misses the budget, show the pad at centre.
3. Map labels to the pad with a fixed table: each of the 28 labels has an `(energy, pleasantness)` coordinate. The suggested thumb position is the probability-weighted average. The suggested words are the top 1 to 3 labels, mapped to the pad vocabulary.
4. Load the model lazily after the first frame, never on the launch path.

### Data model
| Entity | Fields |
| --- | --- |
| CheckIn | id, createdAt, text, energy (-1...1), pleasantness (-1...1), words [String], isShared, mlSuggested (Bool) |
| SharedDot (CloudKit) | id, ownerId, createdAt rounded to the hour, colour stops (derived), no text or words |
| Friend | id, displayName, shareURL, acceptedAt |

### Starting point
There's a small demo shell of dot check-ins on Zubin's Mac. Rebuilding from scratch is fine; reuse only what already meets this spec.

### Open questions (from the doc; lead decides sensible defaults, report choices)
- Should the feeling words on the pad come from How We Feel's style of vocabulary, or a smaller custom set?
- Do friends see the hour of a dot, or only the day?
- Which repo do builds come from? (GitHub org ez-gz, like the "where" app?)
