# MediaPipe Hand Landmarker

O **MediaPipe Hand Landmarker** é a solução de machine learning do Google para detecção e rastreamento de mãos em tempo real. Esta página explica em profundidade como ele funciona, com base na documentação oficial do Google.

---

## Arquitetura de Dois Modelos

O Hand Landmarker usa um **pacote de modelos** com dois modelos empacotados: um de **detecção de palma** e um de **detecção de pontos de referência da mão**.

```mermaid
flowchart TB
    subgraph Stage1["Estágio 1: Palm Detection"]
        A[Imagem de entrada] --> B[Modelo de<br/>Detecção de Palma]
        B --> C[Bounding Box<br/>da mão]
    end
    
    subgraph Stage2["Estágio 2: Hand Landmark"]
        D[Imagem cortada<br/>da mão] --> E[Modelo de<br/>Landmarks]
        E --> F[21 Landmarks 3D<br/>+ Mão dominante]
    end
    
    C --> D
    
    subgraph Optimization["Otimização em Vídeo/Streaming"]
        G{Mão<br/>rastreada?}
        G -->|Sim| H[Usa caixa delimitadora<br/>do frame anterior]
        G -->|Não| I[Aciona Palm<br/>Detector novamente]
        H --> D
        I --> B
    end
```

### Como Funciona o Pipeline

De acordo com a documentação oficial:

1. O **modelo de detecção de palmas** localiza as mãos na imagem de entrada
2. O **modelo de detecção de pontos de referência** identifica pontos de referência específicos da mão na imagem cortada
3. No modo de vídeo/streaming, o Hand Landmarker usa a **caixa delimitadora** definida pelo modelo de pontos de referência do frame anterior para localizar as mãos em frames posteriores
4. O modelo de detecção de palmas só é acionado novamente se o modelo de landmarks **não identificar mais a presença de mãos** ou **não conseguir rastrear** as mãos no frame

!!! tip "Eficiência"
    Esta estratégia reduz significativamente o número de vezes que o modelo de detecção de palma é acionado, melhorando a performance em vídeo.

---

## Dados de Treinamento

Segundo a documentação oficial do Google:

!!! quote "Google AI Edge"
    "O modelo foi treinado em aproximadamente **30 mil imagens do mundo real**, além de vários **modelos de mãos sintéticas** renderizados sobre vários planos de fundo."

### Por que dados sintéticos?

Dados sintéticos complementam os reais porque:

- Permitem **ground truth exato** (coordenadas 3D perfeitas)
- Geram **variações controladas** (pose, iluminação)
- São **escaláveis** (milhões de amostras possíveis)

---

## Os 21 Pontos de Referência (Landmarks)

O modelo detecta a localização de **21 coordenadas de juntas da mão**:

```mermaid
graph TB
    subgraph Thumb["Polegar"]
        T1[1: CMC] --> T2[2: MCP]
        T2 --> T3[3: IP]
        T3 --> T4[4: TIP]
    end
    
    subgraph Index["Indicador"]
        I1[5: MCP] --> I2[6: PIP]
        I2 --> I3[7: DIP]
        I3 --> I4[8: TIP]
    end
    
    subgraph Middle["Médio"]
        M1[9: MCP] --> M2[10: PIP]
        M2 --> M3[11: DIP]
        M3 --> M4[12: TIP]
    end
    
    subgraph Ring["Anelar"]
        R1[13: MCP] --> R2[14: PIP]
        R2 --> R3[15: DIP]
        R3 --> R4[16: TIP]
    end
    
    subgraph Pinky["Mínimo"]
        P1[17: MCP] --> P2[18: PIP]
        P2 --> P3[19: DIP]
        P3 --> P4[20: TIP]
    end
    
    W[0: WRIST] --> T1
    W --> I1
    W --> M1
    W --> R1
    W --> P1
```

### Nomenclatura das Articulações

| Sigla | Nome Completo | Descrição |
|-------|---------------|-----------|
| **WRIST** | Wrist | Pulso |
| **CMC** | Carpometacarpal | Articulação carpometacarpal (base do polegar) |
| **MCP** | Metacarpophalangeal | Articulação metacarpofalangeana (base do dedo) |
| **PIP** | Proximal Interphalangeal | Articulação interfalangeana proximal |
| **DIP** | Distal Interphalangeal | Articulação interfalangeana distal |
| **TIP** | Tip | Ponta do dedo |

---

## Saídas do Modelo

O Hand Landmarker retorna as seguintes informações:

| Saída | Descrição |
|-------|-----------|
| **Mão dominante** (handedness) | Indica se é mão esquerda ou direita |
| **Pontos de referência (coordenadas da imagem)** | Landmarks normalizados (x, y de 0-1) |
| **Pontos de referência (coordenadas mundiais)** | Landmarks em coordenadas 3D reais |

### Coordenadas 3D

Cada landmark tem três coordenadas:

```python
landmark = {
    'x': 0.45,   # Normalizado [0, 1], esquerda → direita
    'y': 0.62,   # Normalizado [0, 1], topo → baixo  
    'z': -0.03   # Profundidade relativa ao pulso
}
```

### Interpretando Z (Profundidade)

O valor `z` é **relativo ao pulso** (wrist):

- **z < 0**: Mais perto da câmera que o pulso
- **z > 0**: Mais longe da câmera que o pulso
- **Escala**: Aproximadamente a mesma que `x`

!!! warning "Limitação"
    O `z` é uma **estimativa** baseada no tamanho aparente da mão. Não é tão preciso quanto sensores de profundidade reais (como câmeras ToF).

---

## Opções de Configuração

A tarefa aceita as seguintes opções de configuração:

| Opção | Valores | Padrão | Descrição |
|-------|---------|--------|-----------|
| `running_mode` | IMAGE, VIDEO, LIVE_STREAM | IMAGE | Modo de execução |
| `num_hands` | Qualquer inteiro > 0 | 1 | Número máximo de mãos a detectar |
| `min_hand_detection_confidence` | 0.0 - 1.0 | 0.5 | Confiança mínima para detecção |
| `min_hand_presence_confidence` | 0.0 - 1.0 | 0.5 | Confiança mínima para presença |
| `min_tracking_confidence` | 0.0 - 1.0 | 0.5 | Confiança mínima para tracking |

---

## Modos de Execução

O MediaPipe suporta três modos:

### IMAGE
- Para imagens estáticas individuais
- Executa detecção completa em cada imagem

### VIDEO
- Para frames de vídeo decodificados
- Usa tracking para otimização entre frames

### LIVE_STREAM
- Para feed de vídeo ao vivo
- Assíncrono com callback de resultados
- Mais eficiente para tempo real

---

## Uso no Projeto

No AR Fluidinamics, usamos o MediaPipe através da classe `HandTracker`:

```python
from vision.hand_tracker import HandTracker

# Inicializa com modelo de landmarks (modo VIDEO para tracking)
tracker = HandTracker(
    model_path="models/hand_landmarker.task",
    max_hands=2,                    # Detecta até 2 mãos
    detection_confidence=0.5,       # min_hand_detection_confidence
    tracking_confidence=0.5         # min_tracking_confidence
)

# Detecta mãos no frame
hands = tracker.detect_all(frame)

for hand in hands:
    print(f"Pulso: {hand.wrist_position}")
    print(f"Pinça: {hand.pinch_distance}")
    print(f"21 landmarks: {len(hand.landmarks)}")
```

---

## Download do Modelo

O modelo pode ser baixado diretamente do Google:

```bash
# HandLandmarker (float16)
wget https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task
```

Ou usando o script do projeto:
```bash
python scripts/download_models.py
```

---

## Referências

1. Google AI. *Guia de detecção de pontos de referência manuais*. Disponível em: [ai.google.dev](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker?hl=pt-br)
2. Zhang, F., et al. (2020). *MediaPipe Hands: On-device Real-time Hand Tracking*. [arXiv:2006.10214](https://arxiv.org/abs/2006.10214)
3. Google. *Hand Tracking Model Card*. [Model Card PDF](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Hand%20Tracking%20(Lite_Full)%20with%20Fairness%20Oct%202021.pdf)
