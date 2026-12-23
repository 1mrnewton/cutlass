title: 3D models
description: Bring in a 3D model file (.glb or .gltf), light it, turn it, play its animation and film it with a camera.
tools: media.probe, draft.query, draft.apply, player.look, catalog.search, export.start, export.poll
keywords: 3D model, 3D object, mesh, gltf, turntable, sculpture, blender

A 3D model is a clip: it goes on a video lane, takes keyframes, transitions, effects, blends and masks as a picture does, and is always in 3D. It is lit well with nothing set, so place it and look before you change anything.

1. media.probe the file. type=model answers its duration (how long to place it), its shape as width and height, and its animations: each one's number, name and length. A .glb is one file; a .gltf must have the files it names beside it, and is packed into the project as one .glb. FBX, OBJ, USDZ, STL and Blender files, and models with Draco, meshopt or KTX2 compression, are not read: ask for the model exported again as a plain GLB.
2. One draft.apply: import it (medium video with id and path is enough), then place it on a video lane of its own, over what should be behind it (add_color or a picture on main makes a backdrop). Its clip can be any length. It is fitted to the canvas and fills about 80% of it.
3. player.look at it. Then set_model on the clip: light studio (the default), soft, hard or flat; light_angle and light_height move the light; animation is a number from the probe, or "none"; loop; shadow true sets it on a ground, best with the camera or the model tipped a little so the ground is seen (rotation_x -10 to -20).
4. Stand it: set_position, set_scale, and set_space with on true (rotation_y turns it round, rotation_x tips it, z brings it nearer). Many files face the viewer at 0; a three-quarter view (rotation_y 30, rotation_x -12) shows more of the shape.
5. Move it: set_animation kind loop, animation cutlass-anim-loop-turntable, duration 8000000 turns it round at an even speed, and one that is tipped stays tipped as it goes. For a turn of your own, key_values KFTypeRotationY at its start and end; that swings a tipped model over to its side, so stand it straight (rotation_x 0) first. add_camera over it with a preset such as cutlass-camera-orbit-left or cutlass-camera-push-in moves the view instead; do not use both at once.
6. set_transition, add_effect, set_blend and the rest work as on any clip. A mask on a model is measured on the canvas and stays where it is while the model moves and turns. What needs filmed frames or sound (enhance, Remove BG, relight, stabilize, tracking, clean voice, reverse to a new file) is refused, and so are thickness, bend, crop and turning 3D off.
7. player.look at a few times, then export.start. A model needs a GPU: without one the export is refused and says so.

draft.query "ops import place set_model set_space add_camera set_animation" shows the exact JSON.
