# Critical fill reveal policy (opt-in, local fast2d)

A still shot may contain `reveal_policy`, using the source-bound region format in [caption protection](caption-protection.md), plus:

```json
{"max_critical_revealed_pct": 0, "on_exceeded": "safe_original"}
```

Supply the complete source size/hash, coverage and region records as well. `on_exceeded` is `safe_original` or `report`; the threshold is a finite number from 0 to 100. The field is opt-in. Omit it when there are no critical regions. An empty/partial/unknown annotation is not proof of safety and cannot produce a passing measurement. `safe: false`, non-still shots, storyboard mode and non-local/non-fast2d renderers conflict with this policy and are rejected before output work.

The existing show-through render/difference/coverage path checks every frame of the final candidate trajectory. Regions use their final actor/camera transform. Metrics are percentages of the visible, axis-aligned output envelope of each marked region (floor/ceil pixel bounds), taking maxima across regions/frames. They are not exact polygon-area fractions for rotated rectangles. The original-vs-filled pixel difference threshold remains the existing 20-level mean RGB difference. This is evidence of a visible difference, not proof that a fill is aesthetically wrong.

`critical_revealed_pct` counts differing pixels outside actor coverage. `critical_through_pct` counts differing pixels under coverage; **any nonzero critical through-fill fails the explicit policy**, even when block filtering would hide a thin translucent edge. `critical_visible_fill_pct` measures all differing pixels in the region. Each metric has its own peak frame/region; the maxima are not summed. Unknown/offscreen ownership, unsupported mapping or incomplete/nonfinite pixels stays unknown. Old whole-frame sampled metrics remain separate from exhaustive trajectory metrics.

The original safety gate has priority. An existing camera-only decision is never revived by a critical budget. For `report`, keep the originally selected motion and report exceeded/unknown without additional policy damping. For `safe_original`, measure the selected motion, then remaining smaller declared motion scales in order; never infer a result or assume monotonic improvement. A newly triggered original through-gate wins. If no valid candidate meets the budget, use the original-picture fallback and explicitly disclose motion loss. A `satisfied` result is within the chosen budget; it is not a film-quality or performed-action guarantee.

Reports include attempted scales, actual measurements, threshold/action, chosen scale/mode, unknown/error reasons and motion loss. Policy shots bypass legacy gate memos rather than interpreting old results as regional evidence; no-policy shots retain the old path. Policy identity participates in render/safe-outcome identities. Source/scene/plate/all actor files used for measurement are checked through the render/cache boundary. These are bounded freshness checks, not atomic filesystem attestation. Draft measurement must use the same linear interpolation as the draft renderer.

For acceptance controls such as a grass/sky reveal with no critical structure, omit `reveal_policy`; reveal size alone does not enable it. Native output review and timing remain separate from pure orchestration/array tests. No automatic background reconstruction, clean-plate generation or model inference is introduced by this policy.
