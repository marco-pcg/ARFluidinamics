# AR Fluidinamics

**Simulação de fluidos em realidade aumentada com controle gestual em tempo real.**

Este projeto combina **visão computacional**, **física de partículas** e **renderização 3D** para criar uma experiência interativa onde você controla um cubo cheio de fluido usando suas mãos.

---

## O que este projeto faz?

```mermaid
flowchart LR
    A[Webcam] --> B[MediaPipe]
    B --> C[Controle]
    C --> D[SPH Solver]
    D --> E[Renderização]
    E --> F[Display]
```

1. **Captura** frames da webcam em tempo real
2. **Detecta** mãos usando MediaPipe (21 landmarks 3D)
3. **Traduz** gestos em rotação/escala do cubo
4. **Simula** 12.000 partículas de fluido com SPH
5. **Renderiza** partículas com colorização por velocidade

---

## Stack Tecnológico

| Componente | Tecnologia | Descrição |
|------------|------------|-----------|
| Visão | MediaPipe + OpenCV | Rastreamento de mãos em tempo real |
| Física | Taichi | Simulação SPH GPU-acelerada |
| Renderização | OpenCV | Projeção 3D → 2D |
| Otimização | Spatial Hashing | O(n) busca de vizinhos |

---

## Documentação

<div class="grid cards" markdown>

- :material-eye: **[Visão Computacional](computer-vision/index.md)**
  
    Como MediaPipe detecta e rastreia mãos

- :material-waves: **[Simulação SPH](physics/index.md)**
  
    Algoritmo de hidrodinâmica de partículas suavizadas

- :material-cube-outline: **[Renderização](rendering/index.md)**
  
    Projeção 3D e visualização de partículas

- :material-sitemap: **[Arquitetura](architecture.md)**
  
    Visão geral do sistema

</div>

---

## Início Rápido

```bash
# Clone o repositório
git clone https://github.com/medeirosdev/ARFluidinamics.git
cd ARFluidinamics

# Instale dependências
pip install -r requirements.txt

# Baixe o modelo MediaPipe
python scripts/download_models.py

# Execute!
python main.py
```

---

## Referências

Esta documentação é baseada em evidências científicas e técnicas:

- **MediaPipe**: [Google AI - Hand Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
- **SPH**: Müller, M., Charypar, D., & Gross, M. (2003). *Particle-based fluid simulation for interactive applications*
- **Spatial Hashing**: Teschner, M., et al. (2003). *Optimized Spatial Hashing for Collision Detection*
