# SPDX-License-Identifier: GPL-3.0-or-later
"""Exact external-pose 2D renderer. blender -b -P THIS -- CONFIG NEW_OUTDIR.
No audio, generation, text-viseme inference, padding or shortened tracks.
"""

import bpy, json, sys, math, hashlib, time
from pathlib import Path
from mathutils import Quaternion

args = sys.argv[sys.argv.index('--') + 1 :]
if len(args) != 2:
    raise ValueError('CONFIG NEW_OUTDIR required')
configpath = Path(args[0]).resolve()
cfg = json.loads(configpath.read_text())
out = Path(args[1]).resolve()
if (
    cfg.get('canvas') != [1920, 1080]
    or isinstance(cfg.get('fps'), bool)
    or cfg.get('fps') != 24
):
    raise ValueError('1920x1080/24fps required')
NF = cfg.get('frames')
samples = cfg.get('samples', 16)
if type(NF) is not int or not 0 < NF <= 14400:
    raise ValueError('Exact positive frames required')
if type(samples) is not int or samples not in [1, 4, 8, 16, 32, 64]:
    raise ValueError('Unsupported samples')
if out.exists() and any(out.iterdir()):
    raise ValueError('New empty output directory required')
camera_cfg = cfg.get('camera')
if 'camera' in cfg:
    if not isinstance(camera_cfg, dict) or set(camera_cfg) - {
        'zoom_start',
        'zoom_end',
        'anchor',
    }:
        raise ValueError('Invalid camera options')
    z0 = camera_cfg.get('zoom_start', 1)
    z1 = camera_cfg.get('zoom_end', z0)
    anchor = camera_cfg.get('anchor', [0.5, 0.5])
    if any(
        isinstance(v, bool)
        or not isinstance(v, (int, float))
        or not math.isfinite(v)
        or not 1 <= v <= 1.25
        for v in [z0, z1]
    ):
        raise ValueError('Camera zoom must be finite1..1.25')
    if (
        not isinstance(anchor, list)
        or len(anchor) != 2
        or any(
            isinstance(v, bool)
            or not isinstance(v, (int, float))
            or not math.isfinite(v)
            or not 0 <= v <= 1
            for v in anchor
        )
    ):
        raise ValueError('Camera anchor must be normalized2D')
    camera_cfg = {
        'zoom_start': float(z0),
        'zoom_end': float(z1),
        'anchor': list(anchor),
    }

POSES = {'REST', 'MBP', 'AI', 'E', 'O'}
tracks = {}
fragments = []
sourcepins = {}


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def resolve(p):
    return (configpath.parent / Path(p).expanduser()).resolve()


def verify(a):
    p = resolve(a['path'])
    if not p.is_file() or digest(p) != a['sha256']:
        raise ValueError('Asset SHA mismatch ' + str(p))
    sourcepins[str(p)] = a['sha256']
    return p


for a in cfg['actors']:
    aid = a['actor_id']
    if aid in tracks:
        raise ValueError('Duplicate actor')
    tr = a['track']
    tr = json.loads(resolve(tr).read_text()) if isinstance(tr, str) else tr
    if isinstance(tr.get('fps'), bool) or tr.get('fps') != 24:
        raise ValueError('Track FPS mismatch')
    ps = tr.get('poses')
    bs = tr.get('blink', [False] * NF)
    if not isinstance(ps, list) or len(ps) != NF or any(p not in POSES for p in ps):
        raise ValueError('Exact canonical pose count required')
    if (
        not isinstance(bs, list)
        or len(bs) != NF
        or any(type(b) is not bool for b in bs)
    ):
        raise ValueError('Exact boolean blink count required')
    tracks[aid] = {'poses': ps, 'blink': bs}
    fragments.append((aid, a['fragment']))
merged = {
    k: []
    for k in [
        'bones',
        'sprites',
        'faces',
        'sprite_states',
        'sprite_visibility',
        'sprite_blinks',
    ]
}
for aid, f in fragments:
    for k in merged:
        merged[k].extend(f.get(k, []))
for a in merged['sprites'] + cfg.get('sprites', []) + [cfg['plate']]:
    verify(a)
seen = set()
for b in merged['bones']:
    if b['name'] in seen or (b.get('parent') and b['parent'] not in seen):
        raise ValueError('Bone duplicate/order')
    seen.add(b['name'])
if len({s['name'] for s in merged['sprites']}) != len(merged['sprites']):
    raise ValueError('Duplicate sprite')
preserve_rest = {
    aid: bool(fragment.get('preserve_source_rest', False))
    for aid, fragment in fragments
}
for f in merged['faces']:
    if f['actor'] not in tracks:
        raise ValueError('Unknown face actor')
    for ft in f['features']:
        if ft['kind'] == 'mouth' and (
            ft['name'] not in POSES
            or (preserve_rest[f['actor']] and ft['name'] in ['REST', 'MBP'])
        ):
            raise ValueError('Unsupported procedural mouth for actor')
for sel in merged['sprite_states'] + merged['sprite_visibility']:
    if sel['actor'] not in tracks:
        raise ValueError('Unknown selector actor')
    if sel['sprite'] not in {a['name'] for a in merged['sprites']}:
        raise ValueError('Unknown selector sprite')
for sel in merged['sprite_states']:
    if any(
        v not in POSES or (preserve_rest[sel['actor']] and v in ['REST', 'MBP'])
        for v in sel['states']
    ):
        raise ValueError('Unsupported mouth selector for actor')
gesture_tracks = {}
if 'gesture_tracks' in cfg:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from gestures import validate_compiled
    gesture_tracks = validate_compiled(cfg['gesture_tracks'], seen, NF)
out.mkdir(parents=True, exist_ok=True)
start = time.monotonic()
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
try:
    sc.render.engine = 'BLENDER_EEVEE'
except TypeError:
    sc.render.engine = 'BLENDER_EEVEE_NEXT'
sc.eevee.taa_render_samples = samples
for name in ['use_shadows', 'use_fast_gi', 'use_raytracing']:
    if hasattr(sc.eevee, name):
        setattr(sc.eevee, name, False)
sc.render.resolution_x = 1920
sc.render.resolution_y = 1080
sc.render.resolution_percentage = 100
sc.render.pixel_aspect_x = sc.render.pixel_aspect_y = 1.0
sc.render.fps = 24
sc.frame_start = 1
sc.frame_end = NF
sc.render.use_motion_blur = False
sc.view_settings.view_transform = 'Standard'
bg = cfg.get('background_color', [0.03, 0.03, 0.03])
bg = [v / 255 for v in bg] if any(v > 1 for v in bg) else bg
if len(bg) != 3 or any(
    not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1
    for v in bg
):
    raise ValueError('RGB background must be normalized0..1 or8bit0..255')
if sc.world is None:
    sc.world = bpy.data.worlds.new('RigWorld')
sc.world.use_nodes = True
sc.world.node_tree.nodes['Background'].inputs['Color'].default_value = (*bg[:3], 1)
sc.world.node_tree.nodes['Background'].inputs['Strength'].default_value = 1
# Opaque compositor colour supplies any intentional contain border.
sc.render.film_transparent = False
arm = bpy.data.armatures.new('ActorBones')
rig = bpy.data.objects.new('ActorBones', arm)
sc.collection.objects.link(rig)
bpy.context.view_layer.objects.active = rig
rig.select_set(True)


def xy(p):
    return (p[0] / 1000 - 0.96, 0.54 - p[1] / 1000)


bpy.ops.object.mode_set(mode='EDIT')
for b in merged['bones']:
    n = arm.edit_bones.new(b['name'])
    x, y = xy(b['pivot'])
    n.head = (x, y, 0)
    n.tail = (x, y + 0.08, 0)
    if b.get('parent'):
        n.parent = arm.edit_bones[b['parent']]
bpy.ops.object.mode_set(mode='OBJECT')


def mat(name, image=None, color=(1, 1, 1, 1)):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    if hasattr(m, 'surface_render_method'):
        m.surface_render_method = 'DITHERED'
    n = m.node_tree
    n.nodes.clear()
    em = n.nodes.new('ShaderNodeEmission')
    em.inputs['Color'].default_value = color
    tr = n.nodes.new('ShaderNodeBsdfTransparent')
    mx = n.nodes.new('ShaderNodeMixShader')
    op = n.nodes.new('ShaderNodeOutputMaterial')
    if image:
        tx = n.nodes.new('ShaderNodeTexImage')
        tx.image = image
        tx.interpolation = 'Linear'
        n.links.new(tx.outputs['Color'], em.inputs['Color'])
        n.links.new(tx.outputs['Alpha'], mx.inputs[0])
    else:
        mx.inputs[0].default_value = color[3]
    n.links.new(tr.outputs[0], mx.inputs[1])
    n.links.new(em.outputs[0], mx.inputs[2])
    n.links.new(mx.outputs[0], op.inputs[0])
    return m


def mesh(name, points, z, material, bone=None, uv=False):
    me = bpy.data.meshes.new(name)
    me.from_pydata([(*xy(p), z) for p in points], [], [tuple(range(len(points)))])
    me.update()
    ob = bpy.data.objects.new(name, me)
    sc.collection.objects.link(ob)
    me.materials.append(material)
    if uv:
        u = me.uv_layers.new()
        corners = [(0, 1), (1, 1), (1, 0), (0, 0)]
        for p in me.polygons:
            for li in p.loop_indices:
                u.data[li].uv = corners[me.loops[li].vertex_index]
    if bone:
        g = ob.vertex_groups.new(name=bone)
        g.add(list(range(len(points))), 1, 'REPLACE')
        mod = ob.modifiers.new('OwnedRigidPart', 'ARMATURE')
        mod.object = rig
    return ob


def dense_head(a, image):
    # Only transparent actor head pixels deform; background is never weighted.
    x, y, w, h = a['rect']
    nx, ny = a.get('grid', [172, 96])
    pts = []
    uvs = []
    fs = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            pts.append((x + w * i / nx, y + h * j / ny))
            uvs.append((i / nx, 1 - j / ny))
    for j in range(ny):
        for i in range(nx):
            q = j * (nx + 1) + i
            fs.append((q, q + 1, q + nx + 2, q + nx + 1))
    me = bpy.data.meshes.new(a['name'])
    me.from_pydata([(*xy(v), a.get('z', 0.03)) for v in pts], [], fs)
    me.update()
    ob = bpy.data.objects.new(a['name'], me)
    sc.collection.objects.link(ob)
    me.materials.append(mat(a['name'], image))
    u = me.uv_layers.new()
    for face in me.polygons:
        for li in face.loop_indices:
            u.data[li].uv = uvs[me.loops[li].vertex_index]
    head = ob.vertex_groups.new(name=a['bone'])
    ear = ob.vertex_groups.new(name=a['ear_weight']['bone'])
    ew = a['ear_weight']
    cx, cy = ew['center']
    r0, r1 = ew['radii']
    for i, (px, py) in enumerate(pts):
        # Radii/centre are final canvas pixels after same FULL-source transform.
        d = math.hypot(px - cx, py - cy)
        q = max(0, (d - r0) / (r1 - r0))
        v = (
            1.0
            if d <= r0
            else (
                max(0, (math.exp(-4 * q * q) - math.exp(-4)) / (1 - math.exp(-4)))
                if d < r1
                else 0.0
            )
        )
        head.add([i], 1 - v, 'REPLACE')
        ear.add([i], v, 'REPLACE')
    mod = ob.modifiers.new('HeadOwnedEarOnly', 'ARMATURE')
    mod.object = rig
    return ob


def sprite(a):
    image = bpy.data.images.load(str(verify(a)), check_existing=False)
    image.pack()
    x, y, w, h = a['rect']
    return (
        dense_head(a, image)
        if a.get('ear_weight')
        else mesh(
            a['name'],
            [(x, y), (x + w, y), (x + w, y + h), (x, y + h)],
            a.get('z', 0.01),
            mat(a['name'], image),
            a.get('bone'),
            True,
        )
    )


mesh(
    'ContainedBorder',
    [(0, 0), (1920, 0), (1920, 1080), (0, 1080)],
    -0.3,
    mat('Border', color=(*bg[:3], 1)),
)
sprite(
    dict(
        cfg['plate'],
        name='StationaryPlate',
        rect=cfg['plate'].get('rect', [0, 0, 1920, 1080]),
        z=cfg['plate'].get('z', -0.1),
    )
)
sprites = {a['name']: sprite(a) for a in merged['sprites']}
for a in cfg.get('sprites', []):
    sprite(a)
features = []
for fa in merged['faces']:
    for ft in fa['features']:
        x, y = ft['center']
        rx, ry = ft['radius']
        pts = [
            (x + rx * math.cos(i * math.tau / 32), y + ry * math.sin(i * math.tau / 32))
            for i in range(32)
        ]
        ob = mesh(
            fa['actor'] + '_' + ft['name'],
            pts,
            ft.get('z', 0.15),
            mat(ft['name'], color=tuple(ft['color'])),
            fa['bone'],
        )
        features.append((fa['actor'], ft, ob))
blinkowners = {
    sb['sprite']: aid for aid, f in fragments for sb in f.get('sprite_blinks', [])
}
counts = {aid: {p: 0 for p in POSES} for aid in tracks}
blinkcounts = {aid: 0 for aid in tracks}
appliedblinkcounts = {aid: 0 for aid in tracks}
angles = {}
idle = cfg.get('idle', {})
period = idle.get('period_s', 3)
if (
    isinstance(period, bool)
    or not isinstance(period, (int, float))
    or not math.isfinite(period)
    or period <= 0
):
    raise ValueError('Positive idle period required')
for frame in range(NF):
    t = frame / 24
    for aid, tr in tracks.items():
        counts[aid][tr['poses'][frame]] += 1
        blinkcounts[aid] += int(tr['blink'][frame])
    for b in merged['bones']:
        name = b['name']
        suffix = name.rsplit('__', 1)[-1].lower()
        pb = rig.pose.bones[name]
        amp = (
            idle.get('head_degrees', 1.5)
            if suffix == 'head'
            else (
                idle.get('tail_degrees', 0)
                if suffix == 'tail'
                else idle.get('ear_degrees', 0) if suffix == 'ear' else 0
            )
        )
        if (
            isinstance(amp, bool)
            or not isinstance(amp, (int, float))
            or not math.isfinite(amp)
            or abs(amp) > 15
        ):
            raise ValueError('Idle angle must be finite within15degrees')
        deg = amp * math.sin(t * math.tau / period)
        if name in gesture_tracks and gesture_tracks[name][frame] is not None:
            deg = gesture_tracks[name][frame]
        angles.setdefault(name, []).append(deg)
        pb.rotation_mode = 'QUATERNION'
        m = pb.bone.matrix_local.to_3x3()
        pb.rotation_quaternion = (
            m.inverted() @ Quaternion((0, 0, 1), math.radians(deg)).to_matrix() @ m
        ).to_quaternion()
        pb.keyframe_insert('rotation_quaternion', frame=frame + 1)
    for sel in merged['sprite_states']:
        pose = tracks[sel['actor']]['poses'][frame]
        ob = sprites[sel['sprite']]
        ob.hide_render = pose not in sel['states']
        ob.keyframe_insert('hide_render', frame=frame + 1)
    for sel in merged['sprite_blinks']:
        ob = sprites[sel['sprite']]
        ob.hide_render = not tracks[blinkowners[sel['sprite']]]['blink'][frame]
        ob.keyframe_insert('hide_render', frame=frame + 1)
    for sel in merged['sprite_visibility']:
        pose = tracks[sel['actor']]['poses'][frame]
        if sel['mode'] == 'own_open':
            visible = pose in ['AI', 'E', 'O']
        elif sel['mode'] == 'own_rest':
            visible = pose in ['REST', 'MBP']
        else:
            raise ValueError('Unsupported pose visibility mode')
        ob = sprites[sel['sprite']]
        ob.hide_render = not visible
        ob.keyframe_insert('hide_render', frame=frame + 1)
    for aid, ft, ob in features:
        pose = tracks[aid]['poses'][frame]
        kind = ft['kind']
        visible = (
            pose == ft['name']
            if kind == 'mouth'
            else (
                pose in ['AI', 'E', 'O']
                if kind == 'open_underlay'
                else tracks[aid]['blink'][frame] if kind == 'lid' else False
            )
        )
        ob.hide_render = not visible
        ob.keyframe_insert('hide_render', frame=frame + 1)
    # Actual selected scene objects, not just requested channel flags.
    for aid, fragment in fragments:
        part_on = any(
            not sprites[b['sprite']].hide_render
            for b in fragment.get('sprite_blinks', [])
        )
        lid_on = any(
            owner == aid and feat.get('kind') == 'lid' and not ob.hide_render
            for owner, feat, ob in features
        )
        if tracks[aid]['blink'][frame] and (part_on or lid_on):
            appliedblinkcounts[aid] += 1
camd = bpy.data.cameras.new('FixedCamera')
camd.type = 'ORTHO'
camd.ortho_scale = 1.92
cam = bpy.data.objects.new('FixedCamera', camd)
sc.collection.objects.link(cam)
cam.location = (0, 0, 5)
sc.camera = cam
# Omitted camera keeps the original locked projection and zero camera keyframes.
# A normalized anchor fixes the crop origin; zoom never changes actor pose keys.
if camera_cfg is not None:
    for frame in range(NF):
        u = frame / (NF - 1) if NF > 1 else 0.0
        zoom = (
            camera_cfg['zoom_start']
            + (camera_cfg['zoom_end'] - camera_cfg['zoom_start']) * u
        )
        cw, ch = 1920 / zoom, 1080 / zoom
        ax, ay = camera_cfg['anchor']
        cx = (1920 - cw) * ax + cw / 2
        cy = (1080 - ch) * ay + ch / 2
        cam.location = (*xy((cx, cy)), 5)
        camd.ortho_scale = 1.92 / zoom
        cam.keyframe_insert('location', frame=frame + 1)
        camd.keyframe_insert('ortho_scale', frame=frame + 1)
    for owner in [cam, camd]:
        if owner.animation_data and owner.animation_data.action:
            action = owner.animation_data.action
            if hasattr(action, 'fcurves'):
                curves = list(action.fcurves)
            else:
                curves = []
                for layer in action.layers:
                    for strip in layer.strips:
                        bag = strip.channelbag(owner.animation_data.action_slot)
                        if bag:
                            curves.extend(bag.fcurves)
            for curve in curves:
                for key in curve.keyframe_points:
                    key.interpolation = 'LINEAR'

if hasattr(sc.render.image_settings, 'media_type'):
    sc.render.image_settings.media_type = 'VIDEO'
sc.render.image_settings.file_format = 'FFMPEG'
sc.render.ffmpeg.format = 'MPEG4'
sc.render.ffmpeg.codec = 'H264'
sc.render.ffmpeg.constant_rate_factor = 'HIGH'
sc.render.ffmpeg.audio_codec = 'NONE'
sc.render.filepath = str(out / 'render.mp4')
sc.frame_set(1)
bpy.ops.file.pack_all()
bpy.ops.wm.save_as_mainfile(filepath=str(out / 'scene.blend'))
build_s = time.monotonic() - start
t = time.monotonic()
bpy.ops.render.render(animation=True)
r = {
    'status': 'RENDER_COMPLETE_QUEUE_AND_PICTURE_REVIEW_REQUIRED',
    'canvas': [1920, 1080],
    'fps': 24,
    'frames': NF,
    'audio': False,
    'samples': samples,
    'camera': 'FIXED' if camera_cfg is None else 'OPTIONAL_LINEAR_ZOOM',
    'camera_options': camera_cfg,
    'camera_motion_is_acting': False,
    'plate': 'FIXED',
    'body_root': 'STATIC_FEET_LOCKED_NO_BODY_SWAY_CLAIM',
    'pose_counts': counts,
    'requested_blink_frames': blinkcounts,
    'applied_blink_frames': appliedblinkcounts,
    'blink_count_scope': 'Selected scene objects/lids, not a pixel or performance certificate',
    'pose_aliases': {
        aid: fragment.get('sprite_states', []) for aid, fragment in fragments
    },
    'bone_angle_ranges': {k: [min(v), max(v)] for k, v in angles.items()},
    'source_sha256': sourcepins,
    'config_sha256': digest(configpath),
    'packed_scene': str(out / 'scene.blend'),
    'output': str(out / 'render.mp4'),
    'build_s': build_s,
    'render_s': time.monotonic() - t,
    'limits': [
        '2D inclinations not3Dturn',
        'External exact pose track not verified lip-sync',
        'Visual source quality requires review',
        'Body/paw root fixed; head-only gentleidle unlessexplicitconfig',
        'No new art/audio/music/generation',
    ],
}
if 'gesture_tracks' in cfg:
    r['gesture_tracks'] = gesture_tracks
    r['gesture_scope'] = 'Explicit local-frame 2D inclination; windows override idle; no3D pitch or anatomy certification'
(out / 'scene-audit.json').write_text(json.dumps(r, indent=2) + '\n')
print('RIG_RENDER_DONE', NF)
