"""Runs inside Blender: blender -b --factory-startup -P motion_scene.py -- PLAN.json
PLAN.json (written by stillstage.motion): {W, H, fps, frames, res, out, plate, actors:[{png, base}], camera:[[cx,cy,s]], motion:[[[rot,sx,sy,dx]]]}
The plan is computed outside Blender; this script only builds planes, keys them and renders.
"""
import bpy, sys, json, math

plan = json.load(open(sys.argv[sys.argv.index('--') + 1]))
W, H, FPS, NF = plan['W'], plan['H'], plan['fps'], plan['frames']
S = 1000.0
bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene


def P(px, py):
    return (px / S - W / S / 2, H / S / 2 - py / S)


def plane(img, z, pivot):
    sc.cursor.location = (0, 0, 0)
    bpy.ops.mesh.primitive_plane_add(size=1, location=(0, 0, 0))
    o = bpy.context.active_object
    o.scale = (W / S, H / S, 1)
    bpy.ops.object.transform_apply(scale=True)
    m = bpy.data.materials.new(img)
    m.use_nodes = True
    n = m.node_tree
    n.nodes.clear()
    t = n.nodes.new('ShaderNodeTexImage'); t.image = bpy.data.images.load(img); t.interpolation = 'Cubic'
    e = n.nodes.new('ShaderNodeEmission'); tr = n.nodes.new('ShaderNodeBsdfTransparent')
    mx = n.nodes.new('ShaderNodeMixShader'); ou = n.nodes.new('ShaderNodeOutputMaterial')
    n.links.new(t.outputs['Color'], e.inputs['Color']); n.links.new(t.outputs['Alpha'], mx.inputs[0])
    n.links.new(tr.outputs[0], mx.inputs[1]); n.links.new(e.outputs[0], mx.inputs[2]); n.links.new(mx.outputs[0], ou.inputs[0])
    o.data.materials.append(m)
    sc.cursor.location = (*P(*pivot), 0)
    bpy.ops.object.origin_set(type='ORIGIN_CURSOR')
    o.location.z = z
    return o


plane(plan['plate'], 0, (W / 2, H / 2))
for k, a in enumerate(plan['actors']):
    o = plane(a['png'], 0.01 * (k + 1), a['base'])
    bx = P(a['base'][0], 0)[0]
    for f, (rot, sx, sy, dx) in enumerate(plan['motion'][k], start=1):
        o.rotation_euler = (0, 0, math.radians(rot)); o.scale = (sx, sy, 1); o.location.x = bx + dx / S
        o.keyframe_insert('rotation_euler', frame=f); o.keyframe_insert('scale', frame=f)
        o.keyframe_insert('location', index=0, frame=f)

cam_d = bpy.data.cameras.new('cam'); cam_d.type = 'ORTHO'
cam = bpy.data.objects.new('cam', cam_d); sc.collection.objects.link(cam); sc.camera = cam
for f, (cx, cy, s) in enumerate(plan['camera'], start=1):
    cam.location = (*P(cx, cy), 5); cam_d.ortho_scale = W / S * s
    cam.keyframe_insert('location', frame=f); cam_d.keyframe_insert('ortho_scale', frame=f)

sc.frame_start, sc.frame_end = 1, NF
sc.render.fps = FPS
sc.render.resolution_x, sc.render.resolution_y = plan['res'] * 16 // 9, plan['res']
sc.render.pixel_aspect_x = sc.render.pixel_aspect_y = 1.0
sc.render.engine = 'BLENDER_EEVEE_NEXT' if 'BLENDER_EEVEE_NEXT' in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items.keys() else 'BLENDER_EEVEE'
sc.view_settings.view_transform = 'Standard'
if hasattr(sc.render.image_settings, 'media_type'):
    sc.render.image_settings.media_type = 'VIDEO'
sc.render.image_settings.file_format = 'FFMPEG'
sc.render.ffmpeg.format = 'MPEG4'; sc.render.ffmpeg.codec = 'H264'
sc.render.filepath = plan['out']
bpy.ops.render.render(animation=True)
print('STILLSTAGE_DONE')
