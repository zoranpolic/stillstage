# Candidate reveal guide

`stillstage reveal-map SPEC --shot NAME --layers DIR [--scale S] --out guide.png` uses explicitly selected existing layers. No preparation, artwork generation, movie encoding, spec edit, final-cut cache selection or fallback occurs.

The PNG is a candidate source-coordinate locating guide. Thresholded alpha support ignores camera and fractional compositing. Default candidate scales1,.6,.35 are evaluated independently and their source masks combined. Source fractions0..1 are not viewport percentages or clearance. The scope label is PNG metadata so the grid keeps native source coordinates.

The sidecar separately reports existing native QA aggregate and per-region critical percentages and frame/region witnesses. Original coverage/budget remain on every region result. One batched native trajectory pass per candidate step supplies both aggregate and per-region metrics; full native frames are not rerendered once per region. Unknown ownership, partial coverage, inactive/offscreen regions or no moving layers never become clearance. on_exceeded is not executed. No hashes are rewritten to manufacture owner acceptance.

Normal interpolation and authored output resolution are preserved, default1080. No hidden downsampling or frame sampling makes a job eligible. Admission includes output/source pixels, buffers, actor/frame/region/scale counts; cooperative deadline checks are not hard real-time or measuredRSS guarantees. Small source images can imply large output frames. Unavailable policy metrics stay unavailable.

Native QA consumes exact captured PNG copies in owned temporary staging. Bounded original proof reads precede staging; path rebinding must preserve all geometry/camera/motion/interpolation and asset bytes. Staged and original closures are checked afterward. This is current consistency, not historical signed execution or atomic filesystem assurance.

Both guide.png and guide.png.json must be absent; parent must exist. Protected input/related paths cannot be destinations. PNG raster validation and finite JSON precede exclusive writes; sidecar records PNG SHA. Failure cleanup only removes still-owned output inodes and preserves replacement files/primary errors.

Two filenames are not atomic. A crash may leave an incomplete pair; later invocations refuse overwrite. Consumers require both matching artifacts. Sources, specs, scenes and caches are not edited. A guide is not final-cut or release approval.


Helper-specific admission is 20 billion source-work units and 20 billion QA-work units,
with a 2 GiB working-set eligibility estimate. The encoded input capture cap remains
512 MiB. The ledger retains 40 source bytes per actor/pixel, 128 fixed source bytes,
192 output bytes,three encoded copies and 16 MiB headroom. QA work counts one
native pass plus conservative per-region aggregation; it is not a runtime forecast.
The cooperative deadline is 60 seconds per guide/QA phase, checked between bounded
operations; it is not a hard native-call timeout or measuredRSS limit. Frames,
actors,regions,source/outputpixels and combined work still restrict eligibility;
not all individual maxima are jointly admitted. Full-resolution plans are retained.

The main source-grid mask combines the requested steps. Compare an independently
observed motion-scale guide count with that same step's source_union_pixels, not
with the multi-step union. For example a measured .6-step reference is not a
reference for the default1/.6/.35 combined mask. No monotonic improvement or
final-cut scale selection is inferred from these candidate diagnostics.
