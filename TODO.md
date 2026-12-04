# TODO — where we left off (2026-12-03)

Posted before the owner goes on the road. Tags: OBSERVED (read today), DERIVED,
STATUS VOID (from earlier records, not re-read today). Decisions marked
"decided by evidence" were delegated by the owner on 2026-12-03.
Agents: sync first, follow AGENT_ROUTINE.md where adopted, update this file when an item moves.

## Open items
- [ ] **JPEG decoder (needed)**: `attention/image.py` decodes PNG/PPM only and refuses JPEG/HEIC by magic bytes. Build a stdlib baseline + progressive JPEG decoder (Huffman, IDCT, YCbCr→RGB, 4:2:0/4:2:2/4:4:4, restart markers, EXIF orientation). Gate: decode stdlib-generated or known-hash test JPEGs and compare to reference pixels within a declared tolerance. HEIC stays refused (HEVC is out of stdlib reach); route HEIC → screenshot → PNG. — 2026-12-04: DONE, PR #10 merged → main 940ccc2 (baseline + progressive, bit-exact vs libjpeg-turbo 3.2.0 on the fixtures, on a 12 MP stand-in (Indus WO-S4-check2) and on a real phone JPEG delivered through the chat app; 12 MP ≈ 21–85 s and ~1.4 GB because Frame.rgb holds 12 M tuples). HEIC still refused.
- [ ] **First real run**: pending. The morning pair (IMG_4070 = photo1, IMG_4071 = photo2) is backlit, so it runs on the device; commit only the JSON aggregates.
- [ ] road1/road2 `per_photo_order` UNRESOLVED: which 2 of the 4 shoulder photos are IMG_4074/IMG_4076 needs a label.

## Open PRs (live read 2026-12-03)

None open.

---
Posted by Claude (chat session, Opus 5.5) at the owner's request; co-authored.
