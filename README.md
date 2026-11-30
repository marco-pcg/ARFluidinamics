# AR Fluid Simulation: Hand-Controlled Particle Physics

> **A particle-based fluid simulation (SPH) rendered in real-time and controlled via Computer Vision and Augmented Reality.**

![Python](https://img.shields.io/badge/Python-3.8%2B-blue) ![MediaPipe](https://img.shields.io/badge/MediaPipe-Vision-orange) ![Taichi](https://img.shields.io/badge/Taichi-Physics%20Engine-black) ![Status](https://img.shields.io/badge/Status-Prototype-green)

## About the Project

This project combines **Computer Vision** and **Computational Fluid Dynamics (CFD)** to create an interactive experience. The system uses the webcam to track the user's hands in 3D and allows direct manipulation of a "virtual container" where a liquid simulates real physical properties (viscosity, pressure, and gravity).

The goal is to demonstrate how natural user interfaces (NUI) can interact with complex GPU-accelerated physical simulations.

## System Architecture

The project operates in a three-layer loop:

1.  **Perception Layer (Input):** Uses **MediaPipe Hands** to extract 21 landmarks from the user's hand.
2.  **Logic Layer (Controller):** Interprets geometric gestures (e.g., Euclidean distance between thumb and index finger) and converts them into simulation parameters (e.g., container dimensions, gravity vector).
3.  **Physics Layer (Core):** Uses **Taichi Lang** to solve *Smoothed Particle Hydrodynamics* (SPH) equations massively in parallel on the GPU.

## Technologies Used

* **Language:** Python 3.x
* **Computer Vision:** Google MediaPipe (Hand and gesture tracking).
* **Physics & Rendering:** Taichi Lang (CUDA/Vulkan acceleration for simulating thousands of particles).
* **Mathematics:** NumPy (Auxiliary linear algebra).

## Controls and Interactions

| Gesture | System Action | Mathematical Logic |
| :--- | :--- | :--- |
| **Pinch** | Expand/Contract the Cube | Euclidean distance between `Landmark[4]` (Thumb) and `Landmark[8]` (Index finger). |
| **Hand Rotation** | Changes gravity | Orientation of the palm's normal vector changes the simulation's `g (x, y)` vector. |
| **Closed Fist** | No action assigned | The app does not currently detect this gesture. |

Press **P** to pause or resume the fluid simulation. Hand tracking and rendering remain active while paused, so you can still reposition or rotate the container. Press **R** to reset the particles and resume the simulation.

## Theoretical Concepts

### SPH (Smoothed Particle Hydrodynamics)
The fluid is not a mesh, but a collection of particles. Each frame, we calculate for each particle $i$:

$$
\rho_i = \sum_j m_j W(r_{ij}, h)
$$

Where density $\rho$ and pressure $P$ result in interaction forces that ensure the fluid behaves like an incompressible liquid.

### Coordinate Mapping
The main challenge is mapping screen space (2D/Pixels) to simulation space (Normalized 0.0 to 1.0). We use a projection matrix to align the virtual cube with the detected position of the user's wrist.

## Installation and Usage

### Prerequisites
* Python 3.8 or higher.
* Dedicated GPU recommended (NVIDIA/AMD) for smooth performance, but runs on CPU.

### Step by Step

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/ar-fluid-simulation.git
    cd ar-fluid-simulation
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Run the project:**
    ```bash
    python main.py
    ```
    
    Or use the modular version:
    ```bash
    python src/main.py
    ```

4.  **Run FluidLab (Parameter Tuner):**
    
    FluidLab is an interactive 3D tool to adjust SPH parameters in real-time:
    ```bash
    python physics/tuner.py
    ```
    
    Or the 2D version:
    ```bash
    python physics/tuner_2d.py
    ```

## Development Roadmap

- [x] **Phase 1: Vision Setup**
    - [x] Implement MediaPipe Hands.
    - [x] Draw virtual "Bounding Box" (Cube) over the hand on webcam.
- [x] **Phase 2: Physics Engine (Taichi)**
    - [x] Implement basic SPH solver (gravity and wall collision only).
    - [x] Render particles using Taichi's GUI system.
- [x] **Phase 3: Integration (AR)**
    - [x] Connect "Bounding Box" coordinates to SPH simulation boundaries.
    - [x] Implement gravity rotation based on wrist orientation.

## Contributing ( in future)

Feel free to open **Issues** or submit **Pull Requests**. The current focus is optimizing particle count (currently stable at 8k particles at 60fps on RTX 3050).

## License

This project is licensed under the MIT License.

---
*Developed with Computational Physics.*