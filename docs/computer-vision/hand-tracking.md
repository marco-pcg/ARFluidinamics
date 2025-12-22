# Rastreamento de Mãos

Esta página documenta a implementação do rastreamento de mãos no projeto AR Fluidinamics, focando na classe `HandTracker` e suas funcionalidades.

---

## Classe HandTracker

O `HandTracker` é um wrapper sobre o MediaPipe que extrai informações úteis para o controle do cubo:

```python
# vision/hand_tracker.py

@dataclass
class HandData:
    """Dados processados de uma mão detectada."""
    landmarks: List[Tuple[float, float, float]]  # 21 landmarks (x, y, z)
    bounding_box: Tuple[int, int, int, int]      # (x, y, width, height)
    pinch_distance: float                         # Distância polegar-indicador
    palm_normal: Tuple[float, float, float]       # Vetor normal da palma
    wrist_position: Tuple[float, float]           # Posição do pulso em pixels
```

---

## Inicialização

```python
class HandTracker:
    def __init__(
        self, 
        model_path: str = None, 
        max_hands: int = 1,
        detection_confidence: float = 0.5, 
        tracking_confidence: float = 0.5
    ):
        # Encontra o modelo automaticamente
        if model_path is None:
            base_dir = os.path.dirname(os.path.dirname(__file__))
            model_path = os.path.join(base_dir, "models", "hand_landmarker.task")
        
        # Configura o MediaPipe Tasks API
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,  # Modo vídeo (tracking)
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=tracking_confidence,
            min_tracking_confidence=tracking_confidence
        )
        
        self.landmarker = vision.HandLandmarker.create_from_options(options)
        self.frame_timestamp = 0
```

!!! info "Modo VIDEO vs IMAGE"
    O modo `VIDEO` habilita **tracking entre frames**, reduzindo latência. O modo `IMAGE` executa detecção completa em cada frame.

---

## Detecção de Mãos

### Detecção Única

```python
def detect(self, frame: np.ndarray) -> Optional[HandData]:
    """Detecta uma mão (a mais confiante)."""
    
    # MediaPipe espera RGB, OpenCV captura BGR
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    
    # Timestamp incremental para modo VIDEO
    self.frame_timestamp += 33  # ~30 FPS
    results = self.landmarker.detect_for_video(mp_image, self.frame_timestamp)
    
    if not results.hand_landmarks:
        return None
    
    # Processa primeira mão detectada
    return self._process_hand(results.hand_landmarks[0], frame.shape)
```

### Detecção Múltipla

```python
def detect_all(self, frame: np.ndarray) -> List[HandData]:
    """Detecta todas as mãos (até max_hands)."""
    
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
    
    self.frame_timestamp += 33
    results = self.landmarker.detect_for_video(mp_image, self.frame_timestamp)
    
    if not results.hand_landmarks:
        return []
    
    hands = []
    for hand_landmarks in results.hand_landmarks:
        hands.append(self._process_hand(hand_landmarks, frame.shape))
    
    return hands
```

---

## Cálculos Geométricos

### Bounding Box

A bounding box é calculada a partir dos landmarks extremos:

```python
def _get_bounding_box(
    self, 
    landmarks: List[Tuple[float, float, float]],
    width: int, 
    height: int, 
    padding: float = 0.1
) -> Tuple[int, int, int, int]:
    """Calcula caixa delimitadora com padding."""
    
    x_coords = [lm[0] for lm in landmarks]
    y_coords = [lm[1] for lm in landmarks]
    
    min_x, max_x = min(x_coords), max(x_coords)
    min_y, max_y = min(y_coords), max(y_coords)
    
    # Adiciona padding proporcional
    pad_x = (max_x - min_x) * padding
    pad_y = (max_y - min_y) * padding
    
    # Clamp aos limites [0, 1]
    min_x = max(0, min_x - pad_x)
    max_x = min(1, max_x + pad_x)
    min_y = max(0, min_y - pad_y)
    max_y = min(1, max_y + pad_y)
    
    # Converte para pixels
    return (
        int(min_x * width),
        int(min_y * height),
        int((max_x - min_x) * width),
        int((max_y - min_y) * height)
    )
```

```mermaid
graph TD
    subgraph BoundingBox["Bounding Box"]
        A["min_x, min_y"] --- B["max_x, min_y"]
        B --- C["max_x, max_y"]
        C --- D["min_x, max_y"]
        D --- A
        E[("Landmarks")] --> A
        E --> B
        E --> C
        E --> D
    end
```

---

### Distância de Pinça

A **pinça** (pinch) é a distância entre polegar e indicador, usada para detectar gestos de "agarrar":

```python
# Índices dos landmarks
THUMB_TIP = 4   # Ponta do polegar
INDEX_TIP = 8   # Ponta do indicador

def _get_pinch_distance(self, landmarks: List[Tuple[float, float, float]]) -> float:
    """Calcula distância Euclidiana entre polegar e indicador."""
    
    thumb = np.array(landmarks[THUMB_TIP][:2])  # Apenas x, y
    index = np.array(landmarks[INDEX_TIP][:2])
    
    return float(np.linalg.norm(thumb - index))
```

!!! tip "Uso no projeto"
    - **pinch_distance < 0.05**: Mão "fechada", agarrando handle
    - **pinch_distance > 0.10**: Mão aberta, sem interação

```mermaid
graph LR
    T[Polegar<br/>Landmark 4] ---|distância| I[Indicador<br/>Landmark 8]
    
    subgraph Interpretação
        D1["< 0.05 = Pinça"]
        D2["> 0.10 = Aberto"]
    end
```

---

### Vetor Normal da Palma

O **vetor normal** da palma indica a orientação 3D da mão:

```python
# Índices dos landmarks
WRIST = 0        # Pulso
MIDDLE_MCP = 9   # Base do dedo médio
PINKY_MCP = 17   # Base do dedo mínimo

def _get_palm_orientation(self, landmarks: List[Tuple[float, float, float]]) -> Tuple[float, float, float]:
    """Calcula vetor normal da palma usando produto vetorial."""
    
    wrist = np.array(landmarks[WRIST])
    middle_mcp = np.array(landmarks[MIDDLE_MCP])
    pinky_mcp = np.array(landmarks[PINKY_MCP])
    
    # Dois vetores no plano da palma
    v1 = middle_mcp - wrist
    v2 = pinky_mcp - wrist
    
    # Produto vetorial → vetor perpendicular ao plano
    normal = np.cross(v1, v2)
    
    # Normaliza para vetor unitário
    norm = np.linalg.norm(normal)
    if norm > 0:
        normal = normal / norm
    
    return tuple(normal)
```

```mermaid
graph TB
    subgraph Palm["Plano da Palma"]
        W[0: WRIST]
        M[9: MIDDLE_MCP]
        P[17: PINKY_MCP]
        
        W -->|v1| M
        W -->|v2| P
    end
    
    N["Normal = v1 × v2"] --> OUT["Vetor 3D<br/>(nx, ny, nz)"]
```

!!! info "Aplicação"
    O vetor normal pode ser usado para:
    
    - Detectar se a palma está voltada para a câmera
    - Controlar inclinação de objetos 3D
    - Filtrar gestos por orientação

---

## Visualização de Debug

O `HandTracker` inclui método para desenhar landmarks:

```python
def draw_landmarks(self, frame: np.ndarray, hand_data: HandData) -> np.ndarray:
    """Desenha landmarks e conexões no frame."""
    
    h, w, _ = frame.shape
    
    # Desenha cada landmark
    for i, lm in enumerate(hand_data.landmarks):
        x, y = int(lm[0] * w), int(lm[1] * h)
        
        # Verde para pontas importantes, azul para outros
        color = (0, 255, 0) if i in [THUMB_TIP, INDEX_TIP] else (255, 0, 0)
        cv2.circle(frame, (x, y), 5, color, -1)
    
    # Desenha conexões entre landmarks
    for start_idx, end_idx in HAND_CONNECTIONS:
        start = hand_data.landmarks[start_idx]
        end = hand_data.landmarks[end_idx]
        
        start_pt = (int(start[0] * w), int(start[1] * h))
        end_pt = (int(end[0] * w), int(end[1] * h))
        
        cv2.line(frame, start_pt, end_pt, (0, 255, 255), 2)
    
    # Desenha bounding box
    x, y, bw, bh = hand_data.bounding_box
    cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
    
    return frame
```

---

## Conexões da Mão

As conexões definem quais landmarks são conectados visualmente:

```python
HAND_CONNECTIONS = [
    # Polegar
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Indicador
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Médio
    (0, 9), (9, 10), (10, 11), (11, 12),
    # Anelar
    (0, 13), (13, 14), (14, 15), (15, 16),
    # Mínimo
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palma (conecta MCPs)
    (5, 9), (9, 13), (13, 17)
]
```

---

## Performance

| Operação | Tempo (CPU) | Tempo (GPU) |
|----------|-------------|-------------|
| Palm Detection | ~15ms | ~5ms |
| Hand Landmark | ~10ms | ~3ms |
| Pós-processamento | ~1ms | ~1ms |
| **Total (1 mão)** | ~26ms | ~9ms |
| **Total (2 mãos)** | ~36ms | ~12ms |

!!! success "30+ FPS"
    Com GPU, conseguimos processar 2 mãos e ainda manter > 30 FPS para a simulação de fluidos!
