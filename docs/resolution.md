# Resolution validation

`cut`, `motion`, and `watch` accept a resolution height only when both that height
and its existing computed width (`height * 16 // 9`) are positive even integers.
Validation happens before source reads or output creation in those entrypoints;
the CLI rejects invalid values during argument parsing. Library values must be
integers, excluding booleans. No automatic rounding or new maximum is applied.
For example, 104 stays184×104 and500 stays888×500;721 requests1281×721 and is
rejected. Even height10 is also rejected because its computed width17 is odd.

Quick has no `--res` option and retains its existing1080/540 mode defaults.
Rig shots retain their stricter exact16:9 resolution policy. Low-level encoder
functions are not newly restricted by this preflight patch; square-pixel metadata
is a separate concern. This validation is not a memory/work budget or a guarantee
that every accepted resolution is suitable for every renderer or caption layout.
