# `social_perception` — Percepção Social Multi-Modal Compensada por Ego-Motion para ROS 2

Pacote C++17 de percepção de pedestres e grupos sociais para robôs móveis diferenciais operando em CPU ($\ge 10\text{ Hz}$), totalmente compatível com o ecossistema **ROS4HRI (REP-155)** (`libhri`, `hri_msgs`) e integrado à camada proxêmica [`nav2_proxemic_layer`](../nav2_proxemic_layer/README.md) e ao controlador local [`nav2_orca_controller`](../nav2_orca_controller/README.md).

O pacote foi projetado especificamente para resolver os desafios clássicos de percepção embarcada em plataformas móveis reais (`slinky_pro`):
1. **Distorção intra-scan e falsos positivos por ego-motion**: compensação exata de movimento durante a varredura do LiDAR via interpolação SLERP no intervalo $[t_{\text{start}}, t_{\text{end}}]$ e inflação anisotrópica da covariância tangencial sob rotação do robô.
2. **Supressão estrutural de paredes e quinas em "L"**: extração recursiva de retas (*Iterative End-Point Fit*) e rejeição de tocos de quina executadas sobre o scan completo *antes* da filtragem por mapa estático (`/map` e `/keepout_filter_mask`).
3. **Fusão sensorial heterogênea assíncrona**: combinação probabilística de um LiDAR 2D horizontal ($z \approx 0.20\text{ m}$), uma câmera RGB superior de grande campo visual ($z \approx 1.50\text{ m}$) e validação de profundidade alinhada 2D em câmera RGB-D frontal ($z \approx 0.30\text{ m}$, sem custo de `PointCloud2`).
4. **Estabilidade numérica estrita e consciência de oclusão**: filtragem via **SR-EKF (*Square-Root Extended Kalman Filter*)**, associação **MHT (*Multiple Hypothesis Tracking*)** pelas $K$-melhores hipóteses de Murty, confirmação cinemática diferenciada por modalidade, *raycasting* polar de oclusão `[OCC]` e detecção sociológica de grupos conversacionais (**F-formations de Kendon**).

---

## Sumário

1. [Arquitetura do Sistema](#1-arquitetura-do-sistema)
2. [Fundamentação Matemática e Algorítmica por Nó](#2-fundamentação-matemática-e-algorítmica-por-nó)
   - [2.1 `lidar_leg_detector_node` — Detecção 2D no LiDAR e Covariância de Ego-Motion](#21-lidar_leg_detector_node--detecção-2d-no-lidar-e-covariância-de-ego-motion)
   - [2.2 `body_detector_2d_node` — Detecção Visual 2D em CPU e Projeção Raio–Solo](#22-body_detector_2d_node--detecção-visual-2d-em-cpu-e-projeção-raiosolo)
   - [2.3 `pedestrian_tracker_node` — SR-EKF, MHT de Murty, Oclusão e F-Formations](#23-pedestrian_tracker_node--sr-ekf-mht-de-murty-oclusão-e-f-formations)
3. [Tópicos ROS 2 e Árvore TF](#3-tópicos-ros-2-e-árvore-tf)
4. [Referência Completa de Parâmetros](#4-referência-completa-de-parâmetros)
5. [Protocolo Passo a Passo de Validação Individual e Tuning com Rosbags](#5-protocolo-passo-a-passo-de-validação-individual-e-tuning-com-rosbags)
6. [Exportação de Modelos ONNX e Testes Unitários](#6-exportação-de-modelos-onnx-e-testes-unitários)
7. [Referências Bibliográficas](#7-referências-bibliográficas)

---

## 1. Arquitetura do Sistema

A camada de percepção é decomposta em **três nós independentes** comunicando-se de forma assíncrona sobre o referencial fixo contínuo `odom` (evitando saltos discretos de localização global do AMCL em `map -> odom` durante o cálculo de velocidades):

```mermaid
flowchart TD
  subgraph Sensores["Sensores Embarcados (slinky_pro)"]
    SCAN["/base_scan_front_filtered<br/>(LiDAR 2D @ 20cm, 10 Hz)"]
    ODOM["/odometry/filtered<br/>(EKF 60 Hz: v_robô, ω_robô)"]
    MAP["/map &amp; /keepout_filter_mask<br/>(OccupancyGrid estático)"]
    RGB["/camera_rgb_top/image_raw<br/>(RGB @ 1.50m)"]
    RGBD["/camera/.../aligned_depth_to_color/image_raw<br/>(Profundidade 2D @ 30cm)"]
    EXT_HRI["Nós ROS4HRI externos opcionais<br/>(hri_face_detect / hri_person_manager)"]
  end

  subgraph N1["1. lidar_leg_detector_node"]
    DESKEW["Sincronismo TF [t_start, t_end]<br/>+ Deskewing SLERP (laser_geometry)"]
    SEG["Segmentação Dietmayer + IEPF<br/>+ Rejeição de Paredes e Quinas 'L'"]
    MAPF["Filtro Pós-Segmentação<br/>(/map + keepout inflados)"]
    TAUBIN["Classificador Taubin SVD<br/>(ou 1D-CNN ONNX) + Pareamento"]
    EGOCOV["Inflação Anisotrópica de<br/>Covariância Tangencial"]
    DESKEW --> SEG --> MAPF --> TAUBIN --> EGOCOV
  end

  subgraph N2["2. body_detector_2d_node"]
    YOLO["Inferência OpenCV DNN CPU<br/>(YOLOv8n opset=12, 320x320 + NMS)"]
    IOU["Associação Temporal 2D IoU<br/>(IDs persistentes REP-155: b0001)"]
    PROJ["Interseção Pinhole Raio-Solo<br/>+ Fallback por Altura Aparente"]
    YOLO --> IOU --> PROJ
  end

  subgraph N3["3. pedestrian_tracker_node"]
    RGBDV["Validador Rápido Mediana 9x9<br/>na Imagem Depth 2D"]
    MHT["Gating Mahalanobis χ² + Húngaro<br/>+ K-Melhores de Murty (MHT)"]
    SREKF["SR-EKF [p_x, p_y, v_x, v_y]<br/>(Cartesiano + Polar Não-Linear)"]
    FSM["Confirmação Diferenciada por<br/>Modalidade + Raycasting [OCC]"]
    GRP["Detector de F-Formations<br/>(O-Space &amp; p-Space de Kendon)"]
    RGBDV --> MHT --> SREKF --> FSM --> GRP
  end

  SCAN --> DESKEW
  ODOM --> EGOCOV
  MAP --> MAPF

  RGB --> YOLO
  PROJ -->|"/humans/bodies/tracked + TF body_&lt;id&gt;"| MHT
  EXT_HRI -->|"libhri (/humans/faces/*, /humans/persons/*)"| MHT

  EGOCOV -->|"/social_perception/lidar_detections"| RGBDV
  RGBD --> RGBDV
  SCAN -->|"Raycasting Polar O(1)"| FSM
  ODOM -->|"ω_robô"| FSM
  MAP -->|"Poda de [OCC] em paredes"| FSM

  GRP -->|"/people (people_msgs/People)"| PROX["nav2_proxemic_layer::ProxemicLayer<br/>&amp; nav2_orca_controller"]
  GRP -->|"/humans/persons/tracked + /humans/groups/tracked"| HRI_OUT["Ecossistema ROS4HRI (REP-155)"]
```

---

## 2. Fundamentação Matemática e Algorítmica por Nó

### 2.1 `lidar_leg_detector_node` — Detecção 2D no LiDAR e Covariância de Ego-Motion

#### A. Sincronismo Temporal Completo $[t_{\text{start}}, t_{\text{end}}]$ e Deskewing Intra-Scan
Em sensores rotativos reais (como o RPLIDAR S2 com driver `sllidar_ros2`), um giro completo dura $\Delta T_{\text{scan}} = (N - 1)\,\Delta t_{\text{beam}} \approx 100\text{ ms}$. O driver estampa `header.stamp` com o instante inicial $t_{\text{start}}$ e publica o pacote ao término da varredura $t_{\text{end}} = t_{\text{start}} + \Delta T_{\text{scan}}$.

Se todos os feixes fossem projetados usando apenas a pose do robô em $t_{\text{start}}$ (ou `TimePointZero`), uma rotação $\omega_{\text{robô}} = 0.8\text{ rad/s}$ produziria uma torção angular de $\Delta\theta \approx 4.6^\circ$ entre o primeiro e o último raio — deslocando paredes estáticas a $5\text{ m}$ em até $0.40\text{ m}$ entre scans consecutivos.

Para eliminar essa distorção sem causar extrapolação futura no TF (dado que o `ekf_filter_node` publica `odom -> base_footprint` a $60\text{ Hz}$, i.e., a cada $16.7\text{ ms}$):
1. O `tf2_ros::MessageFilter` é configurado automaticamente com tolerância temporal assíncrona $\tau_{\text{filter}} = \Delta T_{\text{scan}} + 15\text{ ms}$, retendo o scan de forma não-bloqueante pelos $3\text{ a }20\text{ ms}$ necessários até que $t_{\text{end}}$ ingresse no buffer TF.
2. Em seguida, `laser_geometry::LaserProjection::transformLaserScanToPointCloud` interpola por **SLERP** a transformação rígida $T_{\text{odom} \leftarrow \text{laser}}(t_i)$ no instante individual $t_i = t_{\text{start}} + i\,\Delta t_{\text{beam}}$ de cada feixe $i \in \{0, \dots, N-1\}$.

#### B. Segmentação Adaptativa de Dietmayer, Divisão Recursiva IEPF e Rejeição de Quinas em "L"
> **Decisão arquitetural crítica**: A segmentação geométrica e a extração de paredes ocorrem **sobre o scan completo antes da filtragem pelo mapa estático `/map`**. Filtrar pontos do mapa antes da segmentação fatiaria paredes ligeiramente desalinhadas com o SLAM em pequenos fragmentos de $8\text{–}15\text{ cm}$ nas bordas da máscara de inflação — fragmentos geometricamente idênticos a canelas humanas.

1. **Critério Adaptativo de Salto (Dietmayer et al., 2001)**: Dois pontos válidos consecutivos $\mathbf{p}_{i-1}, \mathbf{p}_i$ (com separação de índice $\Delta\text{idx} \le 2$, impedindo a fusão acidental de duas canelas separadas por feixes `inf`) pertencem ao mesmo segmento inicial se:

$$\|\mathbf{p}_i - \mathbf{p}_{i-1}\|_2 \le c_0 + c_1 \min(r_i, r_{i-1})$$

   onde $c_0$ (`jump_dist_c0`) representa a tolerância espacial basal e $c_1$ (`jump_dist_c1`) compensa o espaçamento linear crescente entre feixes em alcances elevados.

2. **Divisão Poligonal Recursiva IEPF (*Iterative End-Point Fit*)**: Para cada segmento com pontos $`\{\mathbf{p}_a, \dots, \mathbf{p}_b\}`$, traça-se a corda entre $\mathbf{p}_a$ e $\mathbf{p}_b$ e calcula-se o ponto interno de maior distância perpendicular $`d_\perp(\mathbf{p}_{k^*})`$:

$$d_\perp(\mathbf{p}_k) = \frac{|(\mathbf{p}_b - \mathbf{p}_a) \times (\mathbf{p}_k - \mathbf{p}_a)|}{\|\mathbf{p}_b - \mathbf{p}_a\|_2}$$

   Se $`d_\perp(\mathbf{p}_{k^*}) > \varepsilon_{\text{IEPF}}`$ (`iepf_split_threshold`), o segmento é recursivamente bipartido em $k^*$, separando pernas próximas a paredes ou quinas estruturais.

3. **Rejeição de Paredes e Tocos de Quinas em "L" (*L-Corner Stub Rejection*)**:
   - Subsegmentos com comprimento de corda $`L = \|\mathbf{p}_b - \mathbf{p}_a\|_2 \ge L_{\text{wall}}`$ (`wall_line_min_length`) e erro quadrático médio ortogonal $`\text{RMSE}_{\text{line}} \le \varepsilon_{\text{wall}}`$ (`wall_line_max_residual`) são rotulados como **paredes planas** e descartados.
   - Quando `reject_wall_corner_stubs = true`, qualquer subsegmento curto cuja extremidade seja adjacente em índice angular ($`|\Delta\text{idx}| \le M_{\text{idx}}`$) e distância espacial ($`\le d_{\text{corner}}`$) à ponta de uma parede recém-rejeitada é também descartado como **aba/quina estrutural** (ex.: laterais curtas de estantes e pilares).
4. **Filtro Pós-Segmentação por Mapa Estático**: Após a análise estrutural, descarta-se qualquer cluster remanescente onde mais de $35\%$ dos pontos (ou o centroide) caiam dentro de um raio `map_inflation_radius` de células ocupadas em `/map` ($\ge 50$) ou `/keepout_filter_mask` ($\ge 1$).

#### C. Ajuste Algébrico de Círculo de Taubin (SVD) e Classificação

Para cada cluster sobrevivente $`\{\mathbf{p}_k\}_{k=1}^m`$ ($`m \ge 3`$), translada-se para coordenadas centradas na média $`\mathbf{u}_k = \mathbf{p}_k - \bar{\mathbf{p}}`$, $`z_k = u_{x,k}^2 + u_{y,k}^2`$, $`\bar{z} = \frac{1}{m}\sum_{k=1}^m z_k`$. O método algébrico de **Taubin (1991)** minimiza a distância algébrica normalizada pelo gradiente construindo a matriz $`M \in \mathbb{R}^{m \times 3}`$ com linhas $`[z_k - \bar{z},\; u_{x,k},\; u_{y,k}]`$ via decomposição em valores singulares (**SVD**), evitando inversões mal-condicionadas quando os pontos são quase colineares:

- Se $`|A| \le 10^{-7}`$ no vetor singular mínimo $[A, B, C]^T$, o contorno degenera para reta sem causar divisão por zero.
- Caso contrário, o centro e o raio estimados no referencial original são:

$$\mathbf{c} = \bar{\mathbf{p}} - \frac{1}{2A}\begin{bmatrix} B \\ C \end{bmatrix}, \qquad R = \sqrt{\frac{B^2 + C^2}{4A^2} + \bar{z}}$$

com erro radial $`\text{RMSE}_{\text{circ}} = \sqrt{\frac{1}{m}\sum_{k=1}^m (\|\mathbf{p}_k - \mathbf{c}\|_2 - R)^2}`$.

O classificador `geometric_taubin` avalia largura de corda $`W \in [W_{\min}, W_{\max}]`$, raio $`R \in [R_{\min}, R_{\max}]`$, $`\text{RMSE}_{\text{circ}} \le \varepsilon_{\text{circ}}`$ e razão de aspecto na base PCA do cluster, atribuindo uma confiança contínua $`c \in [0, 1]`$ ponderada pela proximidade ao raio antropométrico nominal de uma canela ($`R_{\text{nom}} \approx 0.065\text{ m}`$). Opcionalmente, `classifier_method: "cnn_1d_onnx"` reamostra uma janela polar centrada de tamanho fixo (`cnn_window_size: 48`) normalizada pelo alcance central (estilo *DROW*, Beyer et al., 2017) e executa inferência ONNX em CPU com *fallback* automático para Taubin.

#### D. Pareamento Antropométrico de Pernas e Covariância Anisotrópica de Ego-Motion

1. **Pareamento Guloso Ótimo**: Todos os pares de candidatos $(i, j)$ com distância centro-a-centro $d_{ij} \in [d_{\text{pair,min}}, d_{\text{pair,max}}]$ são ordenados por escore de compatibilidade (favorecendo a separação bipedal típica $`\approx 0.26\text{ m}`$ e altas confianças individuais). Pares formados emitem uma única medição no ponto médio $`\mathbf{p}_{\text{pair}} = \frac{1}{2}(\mathbf{p}_i + \mathbf{p}_j)`$ com desvio-padrão reduzido $`\sigma_{\text{pair}}`$ (`paired_pos_std`); pernas sem par (comuns sob auto-oclusão perfilada) são emitidas individualmente com $`\sigma_{\text{single}} > \sigma_{\text{pair}}`$ (`unpaired_pos_std`) quando `emit_unpaired_legs = true`.

2. **Inflação Anisotrópica Induzida por Ego-Motion**: Pequenos resíduos de sincronismo $\tau_{\text{sync}}$ (`ego_motion_sync_tolerance_s`) entre o relógio serial do LiDAR e a odometria produzem incerteza predominantemente **tangencial** proporcional a $r \cdot |\omega_{\text{robô}}|$. Sendo $`\theta_{\text{beam}} = \text{atan2}(p_y - o_y, p_x - o_x)`$ o azimute da detecção a partir da origem instantânea $\mathbf{o}$ do sensor e $`R(\theta_{\text{beam}})`$ a matriz de rotação 2D:

$$\sigma_r^2 = \sigma_0^2 + (0.012\,r)^2 + (v_{\text{robô}}\,\tau_{\text{sync}})^2, \qquad \sigma_t^2 = \sigma_0^2 + (0.015\,r)^2 + (r\,|\omega_{\text{robô}}|\,\tau_{\text{sync}})^2$$

$$\Sigma_{\text{LiDAR}} = R(\theta_{\text{beam}}) \begin{bmatrix} \sigma_r^2 & 0 \\
0 & \sigma_t^2 \end{bmatrix} R(\theta_{\text{beam}})^T$$

garantida estritamente simétrica positiva-definida (SPD) com autovalores limitados em $`[10^{-4}, 4.0]\text{ m}^2`$.

---

### 2.2 `body_detector_2d_node` — Detecção Visual 2D em CPU e Projeção Raio–Solo

#### A. Inferência ONNX Runtime C++ 1.19.0, Pré-Processamento Letterbox e Persistência REP-155

A inferência é executada via **ONNX Runtime C++ 1.19.0** (empacotado em `third_party/onnxruntime-linux-x64-1.19.0.tgz` e extraído automaticamente no diretório `build/` na primeira compilação via CMake, sem depender de acesso externo à internet nem das limitações do OpenCV 4.5.4 DNN para a cabeça DFL do YOLOv8). Os modelos exportados (`opset=12`, `320x320`) ficam em `models/` e são instalados em `share/social_perception/models/`. Para atingir inferência rápida ($\le 25\text{ ms}$) em CPU sem GPU dedicada:

1. A imagem BGR original $(W_{\text{img}} \times H_{\text{img}})$ é redimensionada isotropicamente (*letterbox*) por escala $s = \min(W_{\text{net}}/W_{\text{img}}, H_{\text{net}}/H_{\text{img}})$ com preenchimento cinza $(114, 114, 114)$ até $320\times 320$, preservando a razão de aspecto humana sem distorção.

2. O decodificador suporta nativamente tanto o tensor transposto do **YOLOv8** ($[1, 84, N]$, sem *objectness* explícita) quanto o layout clássico do **YOLOv5** ($[1, N, 85]$), extraindo caixas da classe `person` (`id = 0`) acima de `conf_threshold` e aplicando *Non-Maximum Suppression* (`nms_threshold`).

3. Um rastreador leve 2D por *Intersection-over-Union* (`iou_match_threshold`) mantém identificadores alfanuméricos persistentes de 5 caracteres (`b0001`, `b0002`, ...) em conformidade com a **REP-155**, publicando `/humans/bodies/tracked` e `/humans/bodies/<id>/roi`.

#### B. Localização 3D Monocular: Interseção Raio–Solo vs Fallback Antropométrico

Seja $`K = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}`$ a matriz intrínseca e $`T_{\text{odom} \leftarrow \text{opt}} = (R_{\text{opt}}, \mathbf{t}_{\text{opt}})`$ a pose extrínseca da câmera montada a $`h_{\text{cam}} \approx 1.50\text{ m}`$. O ponto central inferior da *bounding box* $`(u_{\text{foot}}, v_{\text{foot}}) = (x + w/2,\; y + h)`$ define o raio diretor unitário no referencial de destino:

$$\mathbf{d}_{\text{opt}} = \text{normalize}\!\left(\left[\frac{u_{\text{foot}} - c_x}{f_x},\; \frac{v_{\text{foot}} - c_y}{f_y},\; 1\right]^T\right), \qquad \mathbf{d}_{\text{odom}} = R_{\text{opt}}\,\mathbf{d}_{\text{opt}}$$

- **Modo Primário (`[GROUND]` — pés visíveis na imagem, $v_{\text{foot}} < H_{\text{img}} - m_{\text{borda}}$)**: quando o raio aponta para baixo ($d_{\text{odom}, z} < -10^{-4}$) a partir de $t_{\text{opt}, z} > z_{\text{ground}}$, a interseção exata com o plano do piso $z = z_{\text{ground}}$ ocorre em:

$$\lambda = \frac{z_{\text{ground}} - t_{\text{opt}, z}}{d_{\text{odom}, z}} > 0 \implies \mathbf{p}_{\text{ground}} = \mathbf{t}_{\text{opt}} + \lambda\,\mathbf{d}_{\text{odom}}$$

- **Modo de Fallback (`[PINHOLE-H]` — pedestre próximo com pés cortados na borda inferior, $v_{\text{foot}} \ge H_{\text{img}} - m_{\text{borda}}$)**: a interseção raio-solo subestimaria a distância caso os tornozelos estivessem fora do quadro; portanto, estima-se o alcance horizontal pela altura aparente $h_{\text{px}}$ usando a estatura nominal $H_{\text{nom}}$ (`nominal_person_height_m = 1.68`):

$$r_{\text{est}} = \frac{f_y \, H_{\text{nom}}}{h_{\text{px}}}, \qquad \beta = \text{atan2}(d_{\text{ray}, y}, d_{\text{ray}, x})$$

---

### 2.3 `pedestrian_tracker_node` — SR-EKF, MHT de Murty, Oclusão e F-Formations

#### A. Modelo Dinâmico e Filtro de Kalman Estendido em Raiz Quadrada (SR-EKF)

Cada pedestre possui vetor de estado planar $`\mathbf{x}_k = [p_x, p_y, v_x, v_y]^T`$ em `odom`. Para um intervalo $`\Delta t > 0`$ e fator de amortecimento $`\gamma \in (0, 1]`$ ($`\gamma = 1`$ quando visível; $`\gamma = \text{occluded\_velocity\_damping}`$ quando ocluído):

$$\mathbf{x}_{k|k-1} = F(\Delta t)\,\mathbf{x}_{k-1|k-1}, \qquad F(\Delta t) = \begin{bmatrix} 1 & 0 & \Delta t & 0 \\ 0 & 1 & 0 & \Delta t \\ 0 & 0 & \gamma & 0 \\ 0 & 0 & 0 & \gamma \end{bmatrix}$$

Sob ruído branco de aceleração contínua de variância $\sigma_a^2$ (`accel_noise_std`), cada eixo espacial $(p, v)$ recebe o bloco de covariância de processo:

$$Q_{\text{eixo}}(\Delta t) = \sigma_a^2 \begin{bmatrix} \frac{1}{4}\Delta t^4 & \frac{1}{2}\Delta t^3 \\ \frac{1}{2}\Delta t^3 & \Delta t^2 \end{bmatrix} + \text{diag}(10^{-6}, 10^{-5})$$

Em vez de propagar $`P_k = F P_{k-1} F^T + Q`$ (sujeita à perda de simetria e autovalores negativos por cancelamento catastrófico em ponto flutuante), utiliza-se o **SR-EKF** baseado na biblioteca `mherb/kalman`, propagando diretamente o fator triangular inferior de Cholesky $S_k$ tal que $P_k = S_k S_k^T$, complementado por *clamping* espectral (`ensureBoundedSPD4x4`).

#### B. Modelos de Observação Multi-Modais (Cartesiano + Polar Não-Linear + Validação RGB-D)

1. **Atualização Cartesiana Linear (LiDAR 2D / Pessoas 3D `libhri`)**:

$$\mathbf{z}_{\text{cart}} = \begin{bmatrix} p_x \\
p_y \end{bmatrix} = H_{\text{cart}}\,\mathbf{x} + \mathbf{v}, \qquad H_{\text{cart}} = \begin{bmatrix} 1 & 0 & 0 & 0 \\
0 & 1 & 0 & 0 \end{bmatrix}$$

   Antes da fusão, se `enable_rgbd_validation = true` e o candidato estiver dentro do frustum frontal da RealSense ($z \le 2.5\text{ m}$), projeta-se $(p_x, p_y, 0.30\text{ m})$ na imagem de profundidade alinhada 2D e extrai-se a **mediana de uma janela $9\times 9$ pixels** ($O(1)$, zero processamento de nuvem 3D): se $|d_{\text{mediana}} - d_{\text{esperado}}| \le 0.35\text{ m}$, a confiança do candidato é reforçada e $\Sigma_{\text{LiDAR}}$ reduzida em $25\%$; se a câmera enxergar espaço vazio muito além do candidato ($d_{\text{mediana}} > d_{\text{esperado}} + 0.55\text{ m}$), a confiança é atenuada (suprimindo reflexos espúrios rente ao piso).
2. **Atualização Polar Não-Linear (Corpos/Faces 2D projetados da câmera de $1.50\text{ m}$)**:
   Uma câmera monocular possui altíssima precisão angular ($`\sigma_\beta \approx 0.035\text{ rad} \approx 2^\circ`$), porém maior incerteza radial ($`\sigma_r \approx 0.35\text{ m}`$). Modelar a medição diretamente em coordenadas polares relativas à posição instantânea $`\mathbf{c}_{\text{cam}} = [c_x, c_y]^T`$ da câmera evita distorcer a estimativa radial do LiDAR enquanto trava o azimute e confirma visualmente a identidade humana:

$$h_{\text{polar}}(\mathbf{x}) = \begin{bmatrix} \text{atan2}(\Delta y, \Delta x) \\
\sqrt{\Delta x^2 + \Delta y^2} \end{bmatrix}, \qquad H_{\text{polar}} = \frac{\partial h_{\text{polar}}}{\partial \mathbf{x}} = \begin{bmatrix} -\frac{\Delta y}{r^2} & \frac{\Delta x}{r^2} & 0 & 0 \\
\frac{\Delta x}{r} & \frac{\Delta y}{r} & 0 & 0 \end{bmatrix}$$

com proteção explícita $`r = \max(10^{-2}\text{ m}, \sqrt{\Delta x^2 + \Delta y^2})`$ contra singularidades na origem e resíduo angular normalizado em $`[-\pi, \pi]`$ via `shortestAngularDistance`.

#### C. Gating $\chi^2$, Algoritmo Húngaro e MHT pelas $K$-Melhores Hipóteses de Murty

Dada a inovação $`\boldsymbol{\nu}_{ij} = \mathbf{z}_j - \hat{\mathbf{z}}_i`$ e covariância de inovação $`S_{ij} = H P_{i|i-1} H^T + R_j`$, calcula-se a distância quadrática de Mahalanobis via decomposição LLT segura:

$$d_M^2(i, j) = \boldsymbol{\nu}_{ij}^T \, S_{ij}^{-1} \, \boldsymbol{\nu}_{ij} \le \gamma_{\chi^2}$$

onde $`\gamma_{\chi^2} = 9.2103`$ corresponde ao quantil de $`99\%`$ da distribuição $\chi^2$ com $2$ graus de liberdade. O custo negativo de log-verossimilhança é $`C_{ij} = \frac{1}{2}\big(d_M^2(i, j) + \ln\det(2\pi S_{ij})\big)`$, competindo com um custo explícito de não-atribuição (*dummy/clutter*).

- No modo `gnn`, resolve-se a atribuição global ótima única pelo algoritmo **Húngaro (Kuhn–Munkres)** em $O(N^3)$.
- No modo `mht` (padrão), para cada mundo de hipótese ativo na árvore, o particionador de **Murty (1968)** gera as $K$ melhores atribuições conjuntas sem repetição expandindo restrições de inclusão/exclusão sobre o resolvedor Húngaro. Os mundos filhos têm seus pesos log-posteriori acumulados, normalizados em *log-sum-exp* e podados aos `max_global_hypotheses` melhores (*N-scan pruning*), evitando troca de IDs (*ID-switch*) quando dois pedestres se cruzam em "X".

#### D. Confirmação Diferenciada por Modalidade e Consciência Estrita de Oclusão (`[OCC]`)
```mermaid
stateDiagram-v2
  [*] --> Tentative: Nova medição isolada (> min_birth_separation_m)
  Tentative --> Confirmed: Visão (hits >= hits_to_confirm)\nOU LiDAR com movimento coerente\n(hits >= lidar_only_hits_to_confirm E Δd >= d_min + k_ω|ω_robô|)
  Tentative --> Deleted: Imóvel sem visão > max_tentative_stationary_age_sec\nOU falha visível > max_visible_miss_time_sec
  Confirmed --> Confirmed: Medição associada\n(mantém Confirmed mesmo se parar de andar!)
  Confirmed --> Occluded: Sem medição, hits >= min_confirmed_hits_for_occlusion\nE raycasting detecta obstáculo à frente (r_scan < r_track - margem)
  Occluded --> Confirmed: Re-associado após oclusão (mesmo ID!)
  Confirmed --> Deleted: Sem medição em linha de visada livre > max_visible_miss_time_sec\nOU fora do FOV > max_out_of_fov_time_sec
  Occluded --> Deleted: Tempo > max_occluded_hold_time_sec\nOU entrou em célula ocupada do /map
```

1. **Bloqueio de Obstáculos Estáticos Não Mapeados sem Perder Pedestres Parados**:
   - Pistas suportadas por visão (`body_detector_2d_node` ou `libhri`) confirmam com `hits_to_confirm = 3` mesmo que a pessoa esteja completamente imóvel desde o primeiro instante.
   - Pistas vistas **apenas pelo LiDAR** exigem `lidar_only_hits_to_confirm = 5`, velocidade filtrada $`\ge v_{\min}`$, coerência direcional $`|\angle(\mathbf{v}, \Delta\mathbf{p})| \le \theta_{\max}`$ e deslocamento líquido mínimo adaptativo ao giro do robô:

$$\|\mathbf{p}_k - \mathbf{p}_{\text{birth}}\|_2 \ge d_{\min} + k_\omega |\omega_{\text{robô}}|$$

   - Isso impede que pés de cadeiras/mesas não constantes no `/map` virem falsos pedestres quando o robô gira, enquanto garante que **qualquer pedestre já confirmado permaneça rastreado indefinidamente se decidir parar para conversar**.

2. **Modelo Polar de Oclusão $O(1)$ e Poda contra Paredes**:
   - A cada scan, `LaserOcclusionModel` transforma a posição predita da pista para o frame do LiDAR $`(r_{\text{track}}, \alpha_{\text{track}})`$ e inspeciona o feixe correspondente: se existe retorno válido $`r_{\text{scan}} < r_{\text{track}} - m_{\text{occ}}`$ (`occlusion_margin_m`), há um objeto físico mais próximo bloqueando a linha de visada $`\implies`$ estado **`Occluded` (`[OCC]`)**, retendo o ID por até `max_occluded_hold_time_sec = 3.0s` com amortecimento suave de velocidade.
   - Se a posição predita de uma pista `[OCC]` adentrar uma parede do `/map` (`static_wall_clearance_m`), ela é podada imediatamente.

#### E. Detecção de Grupos Sociais (F-Formations de Kendon)

Pistas confirmadas com baixa diferença vetorial de velocidade ($`\|\mathbf{v}_i - \mathbf{v}_j\|_2 \le 0.45\text{ m/s}`$), proximidade interpessoal ($`\le 1.8\text{ m}`$) e orientações convergentes (face-a-face / em L / lado-a-lado coerente) são agrupadas por componentes conexos. Para cada grupo $G$, estima-se o centro do **O-Space** conversacional projetando um passo à frente da orientação social de cada membro $`k \in G`$:

$$\mathbf{c}_{\text{O-Space}} = \frac{1}{|G|} \sum_{k \in G} \left(\mathbf{p}_k + d_{\text{stride}}\begin{bmatrix}\cos\psi_k \\ \sin\psi_k\end{bmatrix}\right)$$

bem como os raios do *O-Space* (espaço íntimo da conversa que o robô não deve cortar) e do *p-Space* (envelope dos corpos dos participantes), publicados em `/humans/groups/tracked`, `/social_perception/groups` e codificados nas `tags` de `/people` para renderização direta na `ProxemicLayer`.

---

## 3. Tópicos ROS 2 e Árvore TF

### Tópicos Subscritos
| Tópico | Tipo | Consumidor(es) | Descrição |
| :--- | :--- | :--- | :--- |
| `/base_scan_front_filtered` | `sensor_msgs/msg/LaserScan` | `lidar_leg_detector`, `pedestrian_tracker` | Varredura LiDAR 2D horizontal ($\approx 20\text{ cm}$ do piso). |
| `/odometry/filtered` | `nav_msgs/msg/Odometry` | `lidar_leg_detector`, `pedestrian_tracker` | Odometria filtrada EKF ($60\text{ Hz}$) com $v_{\text{robô}}$ e $\omega_{\text{robô}}$. |
| `/map` | `nav_msgs/msg/OccupancyGrid` | `lidar_leg_detector`, `pedestrian_tracker` | Mapa estático global (`Transient Local`). |
| `/keepout_filter_mask` | `nav_msgs/msg/OccupancyGrid` | `lidar_leg_detector`, `pedestrian_tracker` | Máscara opcional de zonas de exclusão. |
| `/camera_rgb_top/image_raw` | `sensor_msgs/msg/Image` | `body_detector_2d` | Imagem RGB da câmera superior ($\approx 1.50\text{ m}$). |
| `/camera_rgb_top/camera_info` | `sensor_msgs/msg/CameraInfo` | `body_detector_2d` | Calibração intrínseca pinhole da câmera superior. |
| `/camera/camera/aligned_depth_to_color/image_raw` | `sensor_msgs/msg/Image` | `pedestrian_tracker` | Imagem 2D de profundidade alinhada da RealSense ($\approx 30\text{ cm}$). |
| `/humans/bodies/*`, `/humans/faces/*` | `hri_msgs/*` + TF | `pedestrian_tracker` (via `libhri`) | Entradas compatíveis com ROS4HRI REP-155. |

### Tópicos Publicados
| Tópico | Tipo | Publicador | Descrição |
| :--- | :--- | :--- | :--- |
| `/social_perception/lidar_detections` | `people_msgs/msg/PositionMeasurementArray` | `lidar_leg_detector` | Candidatos 2D (`lidar_leg_pair` / `lidar_single_leg`) com covariância $2\times 2$. |
| `/social_perception/lidar_markers` | `visualization_msgs/msg/MarkerArray` | `lidar_leg_detector` | Cilindros, rótulos `PAIR`/`LEG` e elipses de covariância $2\sigma$. |
| `/humans/bodies/tracked` | `hri_msgs/msg/IdsList` | `body_detector_2d` | Lista de IDs persistentes REP-155 (`b0001`, ...). |
| `/humans/bodies/<id>/roi` | `hri_msgs/msg/NormalizedRegionOfInterest2D` | `body_detector_2d` | *Bounding box* normalizada $[0, 1]$ de cada corpo detectado. |
| `/social_perception/body_detections_image` | `sensor_msgs/msg/Image` | `body_detector_2d` | Imagem de depuração com caixas, confiança, alcance $r$ e modo `[GROUND]`/`[PINHOLE-H]`. |
| `/social_perception/body_markers` | `visualization_msgs/msg/MarkerArray` | `body_detector_2d` | Raios ópticos 3D e cilindros projetados no solo em `odom`. |
| `/people` | `people_msgs/msg/People` | `pedestrian_tracker` | Saída principal com posição, velocidade, confiabilidade e metadados sociais/grupos. |
| `/humans/persons/tracked` | `hri_msgs/msg/IdsList` | `pedestrian_tracker` | IDs REP-155 de pessoas rastreadas (`p0001`, ...) + sub-tópicos `anonymous`, `location_confidence`, `body_id`. |
| `/humans/candidate_matches` | `hri_msgs/msg/IdsMatch` | `pedestrian_tracker` | Associações probabilísticas `person <-> body/face` para `hri_person_manager`. |
| `/humans/groups/tracked` & `/social_perception/groups` | `hri_msgs/msg/IdsList` & `Group` | `pedestrian_tracker` | Grupos conversacionais ativos e seus membros. |
| `/social_perception/markers` | `visualization_msgs/msg/MarkerArray` | `pedestrian_tracker` | Pedestres confirmados (ciano), ocluídos `[OCC]` (âmbar), vetores velocidade e círculos *O-Space*. |
| `/diagnostics` | `diagnostic_msgs/msg/DiagnosticArray` | Todos os 3 nós | Latência em milissegundos por ciclo e contagens de detecções/hipóteses. |

### Frames TF Publicados
- `odom -> body_<id>` (por `body_detector_2d_node` quando `publish_body_tf: true`)
- `odom -> person_<id>` (por `pedestrian_tracker_node` quando `publish_hri_persons: true`)

---

## 4. Referência Completa de Parâmetros

> Todos os parâmetros possuem `rcl_interfaces/msg/ParameterDescriptor` embarcado no C++ (consultáveis via `ros2 param describe <node> <param>`) e suportam **reconfiguração dinâmica em tempo real** (`ros2 param set`, `rqt_reconfigure` ou `make nav2_config`) exceto onde marcado como *somente-leitura* (tópicos/frames estruturais).

### 4.1 `lidar_leg_detector_node`
| Parâmetro | Tipo | Default (YAML) | Faixa | Descrição e Efeito no Ajuste |
| :--- | :--- | :--- | :--- | :--- |
| `scan_topic` | `string` | `"/base_scan_front_filtered"` | *read-only* | Tópico `LaserScan` de entrada. |
| `odom_topic` | `string` | `"/odometry/filtered"` | *read-only* | Odometria para compensação da covariância de ego-motion. |
| `target_frame` | `string` | `"odom"` | *read-only* | Referencial contínuo usado no deskewing SLERP. |
| `map_topic` | `string` | `"/map"` | *read-only* | Mapa estático global. |
| `keepout_topic` | `string` | `"/keepout_filter_mask"` | *read-only* | Máscara keepout opcional. |
| `detections_topic` | `string` | `"/social_perception/lidar_detections"` | *read-only* | Tópico de saída das medições candidatas. |
| `publish_debug_markers` | `bool` | `true` | — | Ativa publicação de cilindros, rótulos e elipses $2\sigma$ em `/social_perception/lidar_markers`. |
| `min_range` | `double` | `0.10` | `[0.01, 2.0]` m | Ignora retornos espúrios muito próximos à carenagem. |
| `max_range` | `double` | `10.0` | `[1.0, 25.0]` m | Alcance máximo considerado. Reduzir caso surjam ruídos distantes em corredores longos. |
| `use_static_map_filter` | `bool` | `true` | — | Remove clusters que coincidam com paredes/obstáculos do `/map` após a análise IEPF. |
| `map_inflation_radius` | `double` | `0.30` | `[0.0, 1.50]` m | Margem ao redor de células ocupadas do `/map`. Aumentar se paredes mal alinhadas gerarem candidatos; diminuir se pedestres encostados na parede forem ignorados. |
| `segmentation_method` | `string` | `"jump_iepf"` | `jump_iepf \| euclidean` | Algoritmo de segmentação do scan. |
| `jump_dist_c0` | `double` | `0.12` | `[0.02, 1.0]` m | Constante $c_0$ de Dietmayer. Se duas canelas muito juntas fundirem num único bloco largo, reduza para `0.08–0.10`. |
| `jump_dist_c1` | `double` | `0.035` | `[0.0, 0.30]` | Fator angular $c_1$ de Dietmayer para alcances maiores. |
| `euclidean_cluster_dist` | `double` | `0.16` | `[0.03, 1.0]` m | Distância máxima ponto-a-ponto no modo `euclidean`. |
| `iepf_split_threshold` | `double` | `0.06` | `[0.01, 0.50]` m | Limiar $\varepsilon_{\text{IEPF}}$ de quebra em quinas. |
| `wall_line_min_length` | `double` | `0.45` | `[0.10, 3.0]` m | Comprimento mínimo para classificar um segmento retilíneo como parede (segmentos menores isolados de $25\text{–}32\text{ cm}$ como pernas frontais de perto são preservados). |
| `wall_line_max_residual` | `double` | `0.028` | `[0.005, 0.20]` m | RMSE máximo de reta para rejeição de paredes. |
| `reject_wall_corner_stubs` | `bool` | `true` | — | Descarta abas curtas em quinas de $90^\circ$ de estantes e pilares. |
| `wall_corner_index_margin` | `int` | `4` | `[1, 20]` | Margem em índices de feixe para detectar contiguidade com parede. |
| `wall_corner_dist_margin` | `double` | `0.15` | `[0.02, 0.60]` m | Distância espacial máxima até a ponta da parede para rejeitar quina em "L". |
| `min_cluster_points` | `int` | `3` | `[3, 30]` | Mínimo de feixes por canela (`3` detecta até $\sim 6\text{ m}$; `4–5` é mais conservador). |
| `max_cluster_points` | `int` | `350` | `[10, 800]` | Máximo de feixes num cluster candidato (suporta RPLIDAR S2 `DenseBoost` a $< 1\text{ m}$). |
| `classifier_method` | `string` | `"geometric_taubin"` | `geometric_taubin \| cnn_1d_onnx \| naive_cluster` | Classificador de candidatos a perna. |
| `min_leg_width` | `double` | `0.075` | `[0.01, 0.40]` m | Largura mínima da canela/calça. Aumentar ajuda a rejeitar pés finos de cadeiras metálicas (`< 5\text{ cm}`). |
| `max_leg_width` | `double` | `0.32` | `[0.08, 0.80]` m | Largura máxima de uma perna individual (ou frente de calça/tênis de perto). |
| `min_circle_radius` | `double` | `0.025` | `[0.01, 0.30]` m | Raio mínimo no ajuste SVD de Taubin. |
| `max_circle_radius` | `double` | `0.18` | `[0.05, 0.60]` m | Raio máximo no ajuste de Taubin (rejeita superfícies quase planas). |
| `max_circle_rmse` | `double` | `0.035` | `[0.005, 0.20]` m | Erro radial máximo admitido no ajuste circular. |
| `min_leg_confidence` | `double` | `0.45` | `[0.05, 0.99]` | Confiança mínima para publicar o candidato. Elevar (`0.55`) reduz falsos positivos; baixar (`0.35`) aumenta sensibilidade distante. |
| `allow_sim_cylinder_clusters` | `bool` | `false` | — | Habilite (`true`) apenas no Gazebo ao usar atores cilíndricos largos do `pedestrian_sim`. |
| `sim_cylinder_max_width` / `radius` | `double` | `0.50` / `0.28` | — | Limites geométricos extras quando `allow_sim_cylinder_clusters=true`. |
| `cnn_onnx_model_path` | `string` | `""` | — | Caminho do modelo ONNX 1D-CNN opcional. |
| `cnn_window_size` | `int` | `48` | `[16, 256]` | Tamanho da janela polar da 1D-CNN. |
| `cnn_fallback_to_geometric` | `bool` | `true` | — | Cai para `geometric_taubin` caso ONNX 1D-CNN não esteja presente. |
| `enable_leg_pairing` | `bool` | `true` | — | Ativa pareamento bipedal de canelas. |
| `min_leg_pair_dist` | `double` | `0.12` | `[0.03, 0.50]` m | Distância mínima entre duas canelas de uma mesma pessoa. |
| `max_leg_pair_dist` | `double` | `0.50` | `[0.15, 1.00]` m | Abertura máxima de passada entre duas canelas da mesma pessoa. |
| `emit_unpaired_legs` | `bool` | `true` | — | Mantém emissão de pernas únicas (`LEG`) quando uma canela oculta a outra. |
| `paired_pos_std` / `unpaired_pos_std` | `double` | `0.06` / `0.12` | m | Desvio-padrão posicional basal para pares (`PAIR`) e pernas únicas (`LEG`). |
| `ego_motion_sync_tolerance_s` | `double` | `0.035` | `[0.0, 0.25]` s | Fator $\tau_{\text{sync}}$ que governa a abertura tangencial da elipse de covariância durante rotações do robô. |

### 4.2 `body_detector_2d_node`
| Parâmetro | Tipo | Default (YAML) | Faixa | Descrição e Efeito no Ajuste |
| :--- | :--- | :--- | :--- | :--- |
| `image_topic` | `string` | `"/camera_rgb_top/image_raw"` | *read-only* | Imagem de entrada da câmera RGB a $1.50\text{ m}$. |
| `camera_info_topic` | `string` | `"/camera_rgb_top/camera_info"` | *read-only* | Intrínsecos pinhole `K` da câmera superior. |
| `target_frame` / `ground_frame` | `string` | `"odom"` / `"base_footprint"` | *read-only* | Frame de publicação e referência do plano do piso $z_{\text{ground}}$. |
| `target_fps` | `double` | `10.0` | `[1.0, 30.0]` Hz | Limite de taxa de quadros processados em CPU. |
| `publish_body_tf` | `bool` | `true` | — | Publica TF `body_<id>` em `odom` para fusão via `libhri`. |
| `publish_debug_image` | `bool` | `true` | — | Publica `/social_perception/body_detections_image` com caixas e modo de projeção. |
| `publish_debug_markers` | `bool` | `true` | — | Publica raios e cilindros 3D em `/social_perception/body_markers`. |
| `onnx_model_path` | `string` | `"yolov8n.onnx"` | — | Caminho absoluto ou relativo (resolvido em `share/social_perception/models/`) do modelo YOLOv8n/v5n exportado com `opset=12`. |
| `input_width` / `input_height` | `int` | `320` / `320` | `[160, 640]` px | Resolução da rede (`320` $\approx 15\text{–}25\text{ ms}$ em CPU; alinhada automaticamente ao shape estático do ONNX quando fixo). |
| `ort_num_threads` | `int` | `4` | `[1, 16]` | Número de threads intra-op de CPU usadas pelo ONNX Runtime C++. |
| `conf_threshold` | `double` | `0.40` | `[0.10, 0.95]` | Confiança mínima YOLO para classe `person`. |
| `nms_threshold` | `double` | `0.45` | `[0.10, 0.90]` | Limiar IoU do NMS. |
| `use_ground_plane_projection` | `bool` | `false` | — | Se `false` (padrão), usa *bearing* horizontal `(u_center, cy)` imune a *roll/pitch* + `PINHOLE-H` para debug/TF e publica o cone angular no RViz. |
| `nominal_person_height_m` | `double` | `1.68` | `[1.20, 2.10]` m | Altura humana média usada no cálculo `PINHOLE-H` para visualização/TF. |
| `max_detection_range_m` | `double` | `10.0` | `[2.0, 25.0]` m | Alcance máximo aceito para projeção 3D monocular. |
| `bottom_border_margin_px` | `int` | `12` | `[0, 80]` px | Margem inferior em pixels para acionar o *fallback* `[PINHOLE-H]`. |
| `iou_match_threshold` | `double` | `0.25` | `[0.05, 0.85]` | IoU mínimo quadro-a-quadro para preservar o mesmo `body_id`. |
| `max_missed_frames` | `int` | `5` | `[1, 30]` | Quadros tolerados antes de expirar um `body_id` 2D. |

### 4.3 `pedestrian_tracker_node`
| Parâmetro | Tipo | Default (YAML) | Faixa | Descrição e Efeito no Ajuste |
| :--- | :--- | :--- | :--- | :--- |
| `publish_rate_hz` | `double` | `10.0` | `[1.0, 50.0]` Hz | Taxa de predição e publicação de `/people` e marcadores. |
| `enable_libhri` | `bool` | `true` | *read-only* | Habilita fusão polar/cartesiana de corpos, faces e pessoas via `libhri`. |
| `publish_hri_persons` | `bool` | `true` | — | Publica `/humans/persons/tracked` (`false` se usar `hri_person_manager` externo). |
| `default_dominant_side` | `string` | `"right"` | `right \| left` | Convenção social padrão de ultrapassagem. |
| `enable_rgbd_validation` | `bool` | `true` | *read-only* | Valida candidatos frontais próximos via mediana $9\times 9$ na profundidade alinhada RGB-D. |
| `rgbd_max_validation_range` | `double` | `2.50` | `[0.50, 6.0]` m | Distância máxima de atuação da validação RGB-D. |
| `association_method` | `string` | `"mht"` | `mht \| gnn` | `mht` (Murty $K$-best + *N-scan pruning*) ou `gnn` (Húngaro simples). |
| `accel_noise_std` | `double` | `0.75` | `[0.05, 5.0]` $\text{m/s}^2$ | Ruído de processo $\sigma_a$. Aumentar deixa o vetor velocidade mais ágil a curvas bruscas; reduzir suaviza oscilações do vetor amarelo. |
| `occluded_velocity_damping` | `double` | `0.88` | `[0.50, 1.0]` | Amortecimento da velocidade por ciclo enquanto o pedestre está ocluído `[OCC]`. |
| `max_pedestrian_speed` | `double` | `2.60` | `[0.50, 6.0]` m/s | Limite superior físico de velocidade humana no filtro. |
| `stationary_speed_threshold` | `double` | `0.12` | `[0.02, 0.60]` m/s | Abaixo deste valor a pessoa é tratada como parada (preserva última orientação conhecida). |
| `gating_chi2_2dof` | `double` | `9.2103` | `[2.0, 25.0]` | Janela estatística de Mahalanobis (`9.2103` = $99\%$). Aumentar se pedestres rápidos perderem associação (*track break*). |
| `max_global_hypotheses` | `int` | `6` | `[1, 20]` | Número máximo $K$ de hipóteses globais no MHT. |
| `n_scan_pruning` | `int` | `3` | `[1, 10]` | Profundidade *N-scan* da árvore de hipóteses. |
| `hits_to_confirm` | `int` | `3` | `[1, 15]` | Hits necessários para confirmar pista com suporte visual (mesmo parada). |
| `lidar_only_hits_to_confirm` | `int` | `5` | `[2, 25]` | Hits necessários para confirmar pista exclusiva de LiDAR. |
| `min_lidar_displacement_to_confirm` | `double` | `0.30` | `[0.0, 2.0]` m | Deslocamento líquido mínimo desde o nascimento para confirmar pista só de LiDAR. Reduza para `0.18` se quiser confirmar passos curtos fora do campo da câmera; aumente para `0.40` se objetos imóveis não mapeados confirmarem. |
| `turn_displacement_penalty_gain` | `double` | `0.25` | `[0.0, 1.5]` m/(rad/s) | Deslocamento adicional exigido durante giros do robô. |
| `min_lidar_speed_to_confirm` | `double` | `0.20` | `[0.0, 1.5]` m/s | Velocidade mínima exigida para confirmar pista exclusiva de LiDAR. |
| `max_confirm_heading_mismatch_rad` | `double` | `1.15` | `[0.20, 3.14]` rad | Tolerância angular entre vetor velocidade e vetor deslocamento na confirmação por LiDAR. |
| `max_tentative_stationary_age_sec` | `double` | `1.50` | `[0.30, 10.0]` s | Recicla candidatos imóveis exclusivos de LiDAR (ex.: pés de mesa). |
| `min_confirmed_hits_for_occlusion` | `int` | `8` | `[1, 40]` | Maturidade mínima antes de ativar persistência multi-segundo `[OCC]`. |
| `max_visible_miss_time_sec` | `double` | `0.80` | `[0.10, 5.0]` s | Tempo tolerado sem detecção quando a linha de visada está livre. |
| `max_out_of_fov_time_sec` | `double` | `0.60` | `[0.10, 5.0]` s | Tempo tolerado fora do alcance/FOV do sensor. |
| `max_occluded_hold_time_sec` | `double` | `3.00` | `[0.20, 10.0]` s | Tempo máximo mantendo pista `[OCC]` atrás de um obstáculo oclusor. |
| `static_wall_clearance_m` | `double` | `0.12` | `[0.0, 0.80]` m | Elimina imediatamente pistas `[OCC]` cuja predição penetre paredes do `/map`. |
| `min_birth_separation_m` | `double` | `0.45` | `[0.15, 1.50]` m | Distância mínima a pistas ativas para evitar duplicatas de nascimento. |
| `occlusion_margin_m` | `double` | `0.25` | `[0.05, 1.0]` m | Margem radial do *raycasting* para declarar oclusão física. |
| `max_sensor_range` | `double` | `7.50` | `[1.0, 25.0]` m | Alcance máximo do modelo polar de oclusão. |
| `enable_group_detection` | `bool` | `true` | — | Ativa detecção de grupos conversacionais F-formation. |
| `enable_point_cluster_lock` | `bool` | `true` | — | Ativa o módulo *Track-Guided Point-Cluster Lock* na zona pessoal após confirmação da pista. |
| `lock_as_primary_measurement` | `bool` | `true` | — | `true`: cluster euclidiano da zona pessoal é a medição LiDAR primária (suprime `lidar_detections` internas). `false`: atua apenas como *fallback* quando o detector de pernas falhar. |
| `lock_personal_zone_radius` | `double` | `0.50` | `[0.20, 1.20]` m | Raio base da zona pessoal circular de captura em torno da predição do SR-EKF. |
| `lock_uncertainty_expansion_gain` | `double` | `1.0` | `[0.0, 3.0]` | Expansão adaptativa do gate proporcional a $\sigma_{\text{pos}}$ (limitada a $0.85\text{ m}$). |
| `lock_euclidean_cluster_dist` | `double` | `0.35` | `[0.10, 0.80]` m | Distância euclidiana máxima ponto-a-ponto para conectar as duas pernas/contorno em "U". |
| `lock_min_points` | `int` | `3` | `[1, 50]` | Mínimo de pontos para manter o *lock* válido (abaixo disso em visada limpa descarta após $K$ scans). |
| `lock_max_points` | `int` | `500` | `[30, 2000]` | Máximo de pontos (acima disso descarta por provável objeto não-humano/parede). |
| `lock_max_cluster_diameter` | `double` | `0.85` | `[0.30, 1.50]` m | Diâmetro máximo permitido para o cluster conectado na zona pessoal. |
| `lock_max_range` | `double` | `8.50` | `[2.0, 20.0]` m | Alcance máximo até o sensor para manter o *lock*. |
| `lock_invalid_scans_to_discard` | `int` | `2` | `[1, 30]` | Scans consecutivos inválidos (em visada limpa) antes de encerrar a pista. |
| `lock_pos_std` | `double` | `0.07` | `[0.01, 0.40]` m | Desvio-padrão posicional base do centroide voxelizado ($3\text{ cm}$). |
| `publish_lock_debug_markers` | `bool` | `true` | — | Publica pontos capturados, anel da zona pessoal e contagem `[pts]` em `/social_perception/lock_markers`. |
| `allow_monocular_track_birth` | `bool` | `false` | — | Se `false` (padrão), a câmera RGB monocular nunca cria pistas isoladas pela distância 2D estimada (elimina fantasmas). |
| `vision_bearing_gate_margin_rad` | `double` | `0.12` | `[0.02, 0.50]` rad | Margem angular 1D extra em torno da bbox RGB para associação *bearing-only* e busca de clusters LiDAR. |
| `vision_soft_confirm_hits` | `int` | `3` | `[1, 15]` | Hits para confirmação **Soft** (`[SOFT]`) de cluster LiDAR descoberto no cone RGB (mesmo parado a 6–8 m). |
| `vision_soft_timeout_sec` | `double` | `1.00` | `[0.20, 5.0]` s | Tempo máximo que uma pista **Soft** sobrevive sem o cone RGB ativo (descarta objetos estáticos). |
| `vision_hard_min_displacement_m` | `double` | `0.15` | `[0.02, 1.50]` m | Deslocamento líquido mínimo em `odom` (descontando ego-motion) para promover **Soft → Hard** e ativar o `PointClusterLocker`. |
| `vision_hard_min_speed_m_s` | `double` | `0.12` | `[0.02, 1.00]` m/s | Velocidade mínima em `odom` para promover **Soft → Hard**. |

---

## 5. Protocolo Passo a Passo de Validação Individual e Tuning com Rosbags

Para calibrar o sistema de forma científica e determinística antes de fechar a malha de controle no robô real, valide **uma etapa por vez** usando os alvos dedicados do `Makefile`.

> **Atalhos interativos durante qualquer comando `make tune_*`**:
> - **`Espaço`** no terminal: pausa / retoma a bag exatamente no instante desejado (os marcadores permanecem visíveis no RViz).
> - **`Seta Direita`**: avança passo a passo quando pausado.
> - **`Ctrl+C` (apenas 1 vez)** ou **fechar a janela do RViz**: encerra de forma limpa `ros2 bag play`, `rviz2` e todos os nós filhos sem processos órfãos.
> - Em outro terminal, abra `rqt_reconfigure` ou use `ros2 param set` / `ros2 param describe` para ajustar limiares **em tempo real** sem reiniciar a bag!

### Etapa 1 — Validar isoladamente o `lidar_leg_detector_node`
```bash
make tune_lidar <caminho_da_bag>
# (Opcional em câmera lenta: make tune_lidar <caminho_da_bag> BAG_RATE=0.5)
```
- **O que roda**: somente `lidar_leg_detector_node` + `rviz2` + `ros2 bag play`.
- **O que observar no RViz** (display `lidar_social_markers` $\rightarrow$ `/social_perception/lidar_markers`):
  1. Quando o robô gira sem pedestres por perto, paredes e quinas de estantes **não** devem gerar cilindros verdes (`PAIR`) persistentes.
  2. Quando um pedestre caminha, você deve ver cilindros verdes (`PAIR c=...`) no meio das duas canelas (ou âmbar `LEG` quando uma perna esconde a outra lateralmente) cercados pela **elipse de covariância $2\sigma$** (que se alonga tangencialmente apenas durante curvas rápidas do robô).
- **Como ajustar ao vivo**:
  - *Pés finos de cadeiras/mesas aparecendo como `LEG`*: suba `min_leg_width` (`0.075` $\rightarrow$ `0.09`) ou `min_leg_confidence` (`0.45` $\rightarrow$ `0.55`).
  - *Pernas reais distantes falhando*: reduza `min_leg_confidence` para `0.38` ou `min_leg_width` para `0.055`.
  - *Duas pernas da mesma pessoa não pareando em passadas largas*: suba `max_leg_pair_dist` de `0.50` para `0.60`.

### Etapa 2 — Validar isoladamente o `body_detector_2d_node`
```bash
make tune_body <caminho_da_bag>
```
- **O que roda**: somente `body_detector_2d_node` + `rviz2` + `ros2 bag play`.
- **O que observar no RViz**:
  1. Marque o display **`Body Detections 2D Debug`** (`/social_perception/body_detections_image`) ou inspecione o plugin **`Humans`** (`hri_rviz/Humans`): verifique se cada pessoa recebe uma caixa estável `b0001` e observe se o rótulo mostra `[GROUND]` (pés visíveis) ou `[PINHOLE-H]` (pés cortados na base da imagem).
  2. No mapa 3D, observe o display **`body_social_markers`** (`/social_perception/body_markers`): o cilindro translúcido na ponta do raio óptico deve cair próximo aos pontos reais das pernas no `/base_scan_front_filtered`.
- **Como ajustar ao vivo**:
  - *Cilindro 3D caindo sistematicamente mais longe/perto quando a pessoa está muito perto (`[PINHOLE-H]`)*: ajuste `nominal_person_height_m` (ex.: `1.68` $\rightarrow$ `1.72`) ou `bottom_border_margin_px`.
  - *Cilindro `[GROUND]` deslocado radialmente para todas as distâncias*: revise o ângulo de *pitch* da junta `camera_rgb_top_joint` na URDF do robô (`1^\circ$ de erro de *pitch* a $5\text{ m}$ desloca o ponto no solo).
  - *Falsos positivos visuais em pôsteres/reflexos*: suba `conf_threshold` (`0.40` $\rightarrow$ `0.50`).

### Etapa 3 — Validar Fusão e Tracking no `pedestrian_tracker_node`
```bash
make tune_tracker <caminho_da_bag>
# Para testar somente rastreamento com LiDAR (sem câmera):
# make tune_tracker <caminho_da_bag> ENABLE_BODY=false
```
- **O que roda**: `lidar_leg_detector_node` + `body_detector_2d_node` + `pedestrian_tracker_node` + `rviz2` + `ros2 bag play`.
- **O que observar no RViz** (display `social_markers` $\rightarrow$ `/social_perception/markers`):
  1. **Persistência de ID**: cada pedestre recebe um ID único (`p0001`) sem trocar de número ao cruzar com outra pessoa ou ao passar brevemente atrás de um pilar/pessoa (transição ciano $\rightarrow$ âmbar `[OCC]` $\rightarrow$ ciano mantendo `p0001`).
  2. **Pedestre que para de andar**: deve confirmar e **continuar confirmado** com velocidade $\approx 0.0\text{ m/s}$, enquanto objetos fixos fora do mapa nunca devem virar cilindros ciano.
  3. **Vetor amarelo de velocidade**: deve apontar suavemente na direção real de caminhada sem atraso excessivo nem trepidação lateral.
  4. **Grupos conversacionais**: duas ou mais pessoas conversando próximas exibem o anel magenta do *O-Space* no centro da roda de conversa.
- **Como ajustar ao vivo**:
  - *Vetor velocidade lento para responder a mudanças de direção*: suba `accel_noise_std` (`0.75` $\rightarrow$ `1.10`).
  - *Vetor velocidade trêmulo em linha reta*: reduza `accel_noise_std` (`0.75` $\rightarrow$ `0.50`).
  - *Quebra de ID em caminhada rápida*: suba `gating_chi2_2dof` (`9.21` $\rightarrow$ `11.5`).

### Etapa 4 — Validar Pipeline Completo + Zonas Proxêmicas no Costmap
```bash
make tune_bag <caminho_da_bag>
```
- **O que roda**: todos os 3 nós de percepção + `nav2_costmap_2d` isolado carregando `nav2_proxemic_layer::ProxemicLayer` + `rviz2` + `ros2 bag play`.
- **O que observar no RViz** (display `Social Costmap` $\rightarrow$ `/local_costmap/proxemic_grid`):
  - Zonas ovais suaves estendendo-se à frente de pedestres em movimento, deslocamento sutil para o lado dominante (`right`), inversão suave quando parados e preenchimento protetor do *O-Space* em grupos (consulte [`nav2_proxemic_layer/README.md`](../nav2_proxemic_layer/README.md) para os parâmetros matemáticos da camada proxêmica).

---

## 6. Exportação de Modelos ONNX e Testes Unitários

```bash
# Exportar YOLOv8n (opset=12 compatível com OpenCV 4.5.4 DNN CPU):
python3 src/phd/social_perception/scripts/export_models.py --output-dir docs

# Compilar e executar as 3 suítes GTest (17 casos determinísticos sem dependência de GPU/imagens externas):
colcon build --symlink-install --packages-select social_perception --cmake-args -DCMAKE_BUILD_TYPE=Release
colcon test --packages-select social_perception
colcon test-result --test-result-base build/social_perception --verbose
```

---

## 7. Referências Bibliográficas

1. **Dietmayer, K., Sparbert, J., & Streller, D.** (2001). *Model based object classification and object tracking in traffic scenes from range images*. IEEE Intelligent Vehicles Symposium (IV).
2. **Taubin, G.** (1991). *Estimation of planar curves, surfaces, and nonplanar space curves defined by implicit equations with applications to edge and range image segmentation*. IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI), 13(11), 1115–1138.
3. **Beyer, L., Hermans, A., & Leibe, B.** (2017). *DROW: Real-time deep learning-based wheelchair detection in 2-D range data*. IEEE Robotics and Automation Letters (RA-L), 2(2), 585–592.
4. **Bierman, G. J.** (1977). *Factorization Methods for Discrete Sequential Estimation*. Academic Press.
5. **Kuhn, H. W.** (1955). *The Hungarian method for the assignment problem*. Naval Research Logistics Quarterly, 2(1–2), 83–97.
6. **Murty, K. G.** (1968). *An algorithm for ranking all assignments in order of increasing cost*. Operations Research, 16(3), 682–687.
7. **Reid, D.** (1979). *An algorithm for tracking multiple targets*. IEEE Transactions on Automatic Control, 24(6), 843–854.
8. **Kendon, A.** (1990). *Conducting Interaction: Patterns of Behavior in Focused Encounters*. Cambridge University Press.
9. **Mohamed, Y., & Lemaignan, S.** (2021). *ROS for Human-Robot Interaction (ROS4HRI / REP-155)*. IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS).

