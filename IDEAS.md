# Future Ideas

A collection of potential improvements and features for ARFluidinamics.

## Performance Optimizations

- [ ] **Spatial Hashing** - Accelerate neighbor search from O(n²) to O(n)
- [ ] **Instanced Rendering** - Draw particles faster using GPU instancing
- [ ] **Adaptive Timestep** - Automatically adjust dt based on particle velocities
- [ ] **Level of Detail (LOD)** - Reduce particle resolution when far from camera

## Visual Enhancements

- [ ] **Particle Trails** - Show motion history with fading trails
- [ ] **Depth-based Shading** - Particles closer to camera appear brighter
- [ ] **Reflections** - Simple fake reflections on cube faces
- [ ] **Foam/Bubbles** - Add white particles at high velocity areas
- [ ] **Surface Reconstruction** - Render as smooth water surface (Marching Cubes)

## New Interactions

- [ ] **Obstacles** - Add spheres or boxes inside the container
- [ ] **Multiple Fluids** - Different colored liquids that can mix
- [ ] **Blow Detection** - Use face mesh to detect blowing and push particles
- [ ] **Voice Commands** - "Reset", "Bigger", "Smaller" voice control
- [ ] **Two-finger Stir** - Circular motion to create vortex

## Physics Improvements

- [ ] **Surface Tension** - More realistic water droplet formation
- [ ] **Temperature** - Hot/cold particles with convection currents
- [ ] **Viscosity Modes** - Presets for water, honey, oil, etc.
- [ ] **Compressible Flow** - Gas simulation mode

## Platform & Distribution

- [ ] **Web Version** - Port to WebGPU/WebGL for browser
- [ ] **Mobile AR** - Android/iOS with ARCore/ARKit
- [ ] **PyPI Package** - `pip install arfluidynamics`
- [ ] **Demo Video** - Record and embed GIF in README

## Developer Experience

- [ ] **Benchmark Script** - Compare FPS across different hardware
- [ ] **Configuration Presets** - Save/load parameter profiles
- [ ] **Recording Mode** - Export simulation as video
- [ ] **Debug Visualization** - Show velocity vectors, density heatmap

---

