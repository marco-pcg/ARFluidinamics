# Arquitetura do Sistema

O AR Fluidinamics é composto por quatro módulos principais que trabalham em pipeline:

## Visão Geral

```mermaid
flowchart TB
    subgraph Input["Entrada"]
        CAM[Webcam]
    end
    
    subgraph Vision["Visão Computacional"]
        HT[HandTracker]
        MP[MediaPipe<br/>Hand Landmarker]
        HT --> MP
    end
    
    subgraph Control["Controle"]
        HANDLE[Handle Detection]
        GESTURE[Gesture Recognition]
        TRANSFORM[Transform Calculation]
    end
    
    subgraph Physics["Física"]
        SPH[SPH Solver]
        GRID[Spatial Hash Grid]
        KERN[Kernels<br/>Poly6 + Spiky]
        SPH --> GRID
        SPH --> KERN
    end
    
    subgraph Render["Renderização"]
        CUBE[CubeRenderer]
        PART[ParticleRenderer]
        PROJ[3D Projection]
    end
    
    CAM --> HT
    MP --> GESTURE
    GESTURE --> HANDLE
    HANDLE --> TRANSFORM
    TRANSFORM --> CUBE
    TRANSFORM --> SPH
    SPH --> PART
    CUBE --> PROJ
    PART --> PROJ
    PROJ --> Display[Display]
```

---

## Estrutura de Arquivos

```
ARFluidinamics/
├── main.py                    # Loop principal da aplicação
├── vision/
│   └── hand_tracker.py        # Wrapper do MediaPipe
├── physics/
│   ├── sph_solver.py          # Solver SPH básico
│   ├── sph_solver_optimized.py # Solver com Spatial Hashing
│   └── sph_config.json        # Parâmetros da simulação
└── src/ar_fluid/
    └── rendering/
        ├── renderer.py        # Renderização de cubo e partículas
        └── ui_overlay.py      # Interface de usuário
```

---

## Fluxo de Dados

### 1. Entrada (30 FPS)
```python
cap = cv2.VideoCapture(0)
ret, frame = cap.read()  # BGR 640x480
```

### 2. Detecção de Mãos
```python
hand_tracker = HandTracker(max_hands=2)
hands = hand_tracker.detect_all(frame)
# Retorna: List[HandData] com 21 landmarks cada
```

### 3. Controle do Cubo
```python
# Detecta qual handle está sendo segurado
handle_idx = find_closest_handle(wrist_position, handles)

# Calcula rotação baseada no movimento
rotation_x += delta_y * sensitivity
rotation_y += delta_x * sensitivity
```

### 4. Simulação Física
```python
solver = SPHSolverOptimized(num_particles=12000)
solver.set_gravity(0, -9.8, 0)

for _ in range(substeps):  # 30 substeps por frame
    solver.step()

positions = solver.get_positions_numpy()
```

### 5. Renderização
```python
# Projeta partículas 3D → 2D
particles_2d = project_3d_to_2d(positions, center, scale, rot_x, rot_y)

# Desenha com cor baseada em velocidade
for pt, vel in zip(particles_2d, velocities):
    color = interpolate(color_slow, color_fast, vel_magnitude)
    cv2.circle(frame, pt, radius=1, color=color)
```

---

## Parâmetros Configuráveis

Os parâmetros da simulação estão em `physics/sph_config.json`:

| Parâmetro | Valor | Descrição |
|-----------|-------|-----------|
| `num_particles` | 12000 | Quantidade de partículas |
| `dt` | 0.0003 | Timestep da simulação |
| `substeps` | 30 | Substeps por frame |
| `h` | 0.020 | Raio do kernel SPH |
| `k` | 400 | Rigidez da pressão |
| `mu` | 1000 | Viscosidade |
| `rho0` | 1000 | Densidade de repouso |

---

## Dependências

```mermaid
graph LR
    subgraph Core
        MP[mediapipe>=0.10]
        CV[opencv-python]
        TI[taichi]
        NP[numpy]
    end
    
    subgraph Dev
        RU[ruff]
        PT[pytest]
    end
    
    MP --> NP
    CV --> NP
    TI --> NP
```
