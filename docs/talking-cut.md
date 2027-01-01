# Procedural talking shots in a cut

The existing public `cut` path accepts `kind: talking`. Supply a source image,
an explicit `mouth_box: [x, y, width, height]`, and a `poses` JSON path. Source
and pose paths resolve relative to the shot-list file. The track contains `fps`
and a `poses` list using REST, MBP, E, AI or O. Track fps must match the cut, and
pose count must equal the shot's frame budget. `visemes.poses_from_states` can
produce a compatible track from previously prepared states.

Talking clips use the ordinary exact-frame join, caption layout/rendering and
final clock/dark-edge checks. They bypass still-image segmentation and require
no cutout-model session. Their output is a bounded procedural mouth warp, not
phoneme recognition or a reconstructed speaking face. A passing clock or caption
diagnostic does not establish believable speech, anatomy or performance.

The integration test runs two talking shots and one caption through the real `cut` path on a small
procedural test image. It checks plumbing and frame counts, not how convincing the speech looks.
