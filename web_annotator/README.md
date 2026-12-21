# Manual do Usuário — Editor Web de Mapa Semântico (`web_annotator`)

O **`web_annotator`** é a interface web offline do pacote `social_perception` para anotar semanticamente os mapas 2D do robô (`map.pgm` / `obstacles.pgm` em `robot_data/maps/<map_name>/`), gerando o arquivo `config/semantics/<map_name>/semantics.yaml` no frame métrico `map`.

Esse arquivo é consumido em tempo de execução pelo nó C++17 [`semantic_map_node`](../src/semantic_map_node.cpp) — com *hot-reload* automático a cada ~2 s após salvar — evitando a necessidade de executar YOLO para detecção de objetos estáticos durante a navegação.

---

## 1. Como Iniciar

### Via `Makefile` (recomendado)
Na raiz do workspace:
```bash
make annotate_map MAP_NAME=residentes_1_andar_completo_26_11_26
```
Você também pode alterar a porta padrão (`8765`):
```bash
make annotate_map MAP_NAME=residentes_1_andar_completo_26_11_26 ANNOTATOR_PORT=9000
```
Depois, abra no navegador: `http://127.0.0.1:8765`.

### Execução direta via Python
```bash
/usr/bin/python3 src/phd/social_perception/scripts/semantic_map_annotator.py \
  --workspace-root "$(pwd)" \
  --map-name residentes_1_andar_completo_26_11_26 \
  --port 8765
```
> **Acesso remoto (SSH):** se estiver executando o editor em outra máquina ou no robô, crie um túnel SSH local:
> ```bash
> ssh -L 8765:127.0.0.1:8765 usuario@ip_do_robo
> ```
> e acesse `http://127.0.0.1:8765` no seu navegador local.

---

## 2. Controles da Barra Superior e Atalhos

| Controle / Atalho | Função |
| :--- | :--- |
| **Mapa** (`mapSelect`) | Seleciona o diretório do mapa em `robot_data/maps/`. Mapas que já possuem `semantics.yaml` aparecem marcados com `✓`. |
| **Base** (`map.pgm` / `obstacles.pgm`) | Alterna a imagem de fundo mantendo zoom, pan e edições intactos. Use `obstacles.pgm` (quando disponível) para visualizar obstáculos 3D projetados (mesas, cadeiras, balcões e máquinas) que facilitam o posicionamento de *affordances* e ícones. O vínculo salvo em `semantics.yaml` permanece apontando para `map.yaml`/`map.pgm`. |
| **Desfazer / Refazer** (`Ctrl+Z` / `Ctrl+Y`) | Navega no histórico de até 60 ações de edição. |
| **Grade 1m** | Exibe/oculta a grade métrica de referência (`1 m` ou `5 m` em zoom afastado). |
| **Ajustar Zoom** | Centraliza e enquadra todo o mapa na janela. |
| **Exportar SVG** | Gera e baixa `<map_name>_annotated.svg` com a imagem base incorporada (`image-rendering: pixelated`) e todas as camadas visíveis em formato **vetorial SVG**, preservando nitidez total para artigos e tese. |
| **Salvar YAML** (`Ctrl+S`) | Salva atomicamente em `src/phd/social_perception/config/semantics/<map_name>/semantics.yaml`. |
| **Scroll do mouse** | Zoom centrado no cursor. |
| **Botão do meio** ou **`Espaço` + arrastar** | Pan (deslocamento da câmera). |
| **`Enter`** / **Duplo-clique** | Fecha o polígono em desenho (`Zona` ou `Affordance` em modo polígono). |
| **`Esc`** | Cancela o desenho em andamento. |
| **`Delete` / `Backspace`** | Exclui o elemento selecionado. |

---

## 3. Guia das Ferramentas e Camadas

1. **Selecionar / Editar** (`select`):
   - Clique sobre qualquer elemento para selecioná-lo e editar seus atributos no painel direito (**Propriedades**).
   - Arraste vértices de polígonos, pontas de portais, extremidades de *blind corners*, alças de seta bidirecional, posição de elementos interativos e alças de **rotação** (círculo azul superior) / **escala** (quadrado branco inferior direito) dos ícones `.png`.
2. **Zona (Polígono)** (`zone`):
   - Clique sucessivamente nos vértices ao redor do corredor, hall ou sala e finalize com **duplo-clique** ou **`Enter`**.
   - Se duas zonas se sobrepuserem, o parser prioriza a de **menor área** (útil para zonas aninhadas, como um hall dentro de uma área aberta).
3. **Seta da Zona** (`zone_arrow`):
   - Desenha uma **seta bidirecional** (`◄───►`) indicando o eixo principal de circulação do corredor.
   - Selecione uma zona (ou clique o primeiro ponto dentro dela) e dê 2 cliques para definir `flow_start` e `flow_end`.
4. **Portal Livre (R/U)** (`portal_free`) e **Portal Restrito** (`portal_restricted`):
   - 2 cliques marcando os batentes da porta/passagem (`p1` e `p2`).
   - Verde (`free`): robô pode atravessar sem autorização externa. Vermelho (`restricted`): requer permissão externa.
5. **Blind Corner (L)** (`blind_corner`):
   - 3 cliques: `(1)` ponta do braço 1 (`arm1_end`) → `(2)` vértice da quina (`vertex`) → `(3)` ponta do braço 2 (`arm2_end`).
   - Os dois braços devem acompanhar exatamente as duas paredes que formam o canto cego.
6. **Elemento Interativo** (`interactive`):
   - 1 clique para posicionar um ponto interativo no mapa: verde (`R/U`, robô e usuário), amarelo (`U`, apenas usuário) e opção **Interação crítica (`*`)** com anel vermelho.
7. **Área de Affordance** (`affordance`):
   - **Retângulo rotacionável (3 cliques)**: `(1)` canto inicial → `(2)` canto da mesma aresta → `(3)` profundidade perpendicular.
   - **Polígono livre**: clique nos vértices e feche com duplo-clique ou `Enter`.
   - Categorias disponíveis: `chairs`, `tables`, `vending_machine`, `elevator`, `reception`, `coffee` e `custom`.
8. **Ícone (`.png`)** (`icon`):
   - Escolha um ícone na galeria (11 ícones arquitetônicos inclusos) ou clique em **`+ Upload .png`** para adicionar novos arquivos em `assets/icons/custom/`.
   - Clique no mapa para posicionar e use as alças de escala e rotação (ou os campos `Largura`, `Altura`, `Yaw`, `Opacidade` no painel direito).

As caixas em **Camadas / Legenda** ligam/desligam a visibilidade de cada camada tanto no canvas quanto no arquivo SVG exportado.

---

## 4. Impacto de Cada Parâmetro no Parser (`semantic_map_node`)

O nó `semantic_map_node` avalia continuamente (padrão `10 Hz`) a pose/velocidade do robô (`TF map <- base_footprint` + `/odometry/filtered`) e os pedestres (`/people`) frente ao `semantics.yaml`.

### 4.1 Parâmetros por Elemento (editáveis no `web_annotator`)

| Camada | Parâmetro | O que influencia em tempo de execução |
| :--- | :--- | :--- |
| **Zonas** | `zone_type` | Define `robot_zone_type` e mapeia o predicado `local` em `/social_interfaces/sim/predicates`: `corridor_wide`/`corridor_narrow` → `"corridor"`, `room` → `"room"`, `hall`/`elevator_hall` → `"hall"`, `open` → `"open"`. |
| **Zonas** | `corridor_width_m` | Publicado diretamente no predicado `corridor_width_m` (e em `SemanticContext.corridor_width_m`). Quando fora de qualquer zona, assume `2.50 m`. |
| **Zonas** | `has_flow_arrow`, `flow_start`, `flow_end` | Renderiza a seta bidirecional (`◄───►`) de orientação de fluxo no editor web, no SVG exportado e no RViz (`semantic_zones_flow`). Não altera lógica cinemática diretamente. |
| **Zonas** | `polygon` | Usado em *point-in-polygon* para classificar a zona do robô, zonas de pedestres e fronteiras de transição de corredor. Triangulado por *ear-clipping* no RViz (suporta polígonos côncavos). |
| **Portais** | `portal_type` | Define `portal_restricted` (`true` se `restricted`, `false` se `free`) quando o robô se aproxima do portal. |
| **Portais** | `trigger_radius_m` | Distância máxima do robô ao segmento `[p1, p2]` para disparar `portal_approaching = "true"` (exige ainda heading alinhado dentro de `portal_approach_half_angle_rad`, ou distância ≤ `0.35 m`). |
| **Portais** | `connects_zones` | Lista de IDs de zonas conectadas pelo portal; usada como *fallback* quando um pedestre desaparece/entra em `[OCC]` próximo ao portal para inferir `changed_zone_to`. |
| **Blind Corners** | `vertex`, `arm1_end`, `arm2_end` | Definem as direções unitárias das paredes $\hat{\mathbf{w}}_1, \hat{\mathbf{w}}_2$ e suas normais externas $\hat{\mathbf{n}}_1, \hat{\mathbf{n}}_2$. O alerta `blind_corner_approaching = "true"` só permanece ativo enquanto ao menos um dos braços ainda estiver ocluído do ponto de vista do robô ($\min((\mathbf{p}_r-\mathbf{v})\cdot\hat{\mathbf{n}}_1, (\mathbf{p}_r-\mathbf{v})\cdot\hat{\mathbf{n}}_2) \le \epsilon_{\text{clear}}$). Ao sair na interseção aberta vendo ambas as paredes, o alerta desativa. |
| **Blind Corners** | `alert_radius_m` | Raio de distância até `vertex` para disparar aproximação (com histerese de saída `blind_corner_hysteresis_scale * alert_radius_m`). Também serve de referência para detectar desaparecimento de pedestres em esquina. |
| **Elem. Interativos** | `interaction_mode` | Documenta se a interação é compartilhada (`R/U`) ou exclusiva do humano (`U`). Diferencia cor no RViz (verde vs amarelo). |
| **Elem. Interativos** | `critical` | Quando `true`, desenha `*` + anel vermelho no RViz/SVG e habilita o disparo do predicado `critical_interaction_active = "true"` quando um pedestre ativo entra em `interaction_radius_m`. |
| **Elem. Interativos** | `interaction_radius_m` | Raio circular ao redor de `position` que ativa `critical_interaction_active` para elementos críticos. |
| **Affordances** | `category` | Publicada em `active_affordance_category` e `SemanticContext.active_affordance_categories` quando o *activity space* está ativo, além de definir a cor da área. |
| **Affordances** | `linked_element_id` | Vínculo semântico opcional entre a área de *activity space* e um elemento interativo anotado (preservado no YAML para consumo futuro de planejamento/interação). |
| **Affordances** | `polygon` | Região espacial do *activity space* (expandida por `affordance_polygon_margin_m`). Quando ativada, publica `affordance_active = "true"`, `active_affordance_id` e `active_affordance_dist_m`. |
| **Ícones** | `icon_file`, `width_m`, `height_m`, `yaw_rad`, `opacity` | Controlam exclusivamente a visualização 2D no editor/SVG e no RViz (`render_icons: true` gera wrappers `.dae` texturizados; `false` desenha apenas o retângulo orientado `width_m × height_m` + label para economizar CPU). |

### 4.2 Parâmetros Globais do Nó (`config/social_perception.yaml`)

| Parâmetro (`semantic_map_node`) | Padrão | Efeito no Parser |
| :--- | :---: | :--- |
| `publish_rate_hz` | `10.0` | Frequência de avaliação semântica e publicação de predicados/marcadores dinâmicos. |
| `publish_debug_markers` | `true` | Publica `/social_perception/semantic_markers_static` e `/social_perception/semantic_markers` no RViz. |
| `render_icons` | `false` | `false`: retângulos leves no RViz (baixo uso de CPU). `true`: gera wrappers COLLADA `.dae` em cache (`~/.cache/social_perception/dae_icons/`) e exibe os `.png` no chão. |
| `publish_diagnostics` | `true` | Publica decisões e transições semânticas em `/diagnostics` (usando apenas `OK`/`WARN` para não acionar falha P1 de sensor). |
| `diagnostics_topic` | `"/diagnostics"` | Tópico `diagnostic_msgs/DiagnosticArray` usado para registrar as decisões do parser. |
| `diagnostics_heartbeat_hz` | `1.0` | Frequência do *heartbeat* periódico em `/diagnostics` quando não há mudança de decisão (mudanças são publicadas imediatamente). |
| `blind_corner_approach_half_angle_rad` | `1.2217` (~70°) | Meio-ângulo máximo entre a direção de movimento/heading do robô e o vetor até o vértice do *blind corner*. |
| `blind_corner_min_speed_for_vel_heading_mps` | `0.05` | Velocidade mínima (`m/s`) para usar o vetor velocidade em vez do *yaw* da pose na checagem direcional. |
| `blind_corner_hysteresis_scale` | `1.15` | Multiplica `alert_radius_m` enquanto o mesmo *blind corner* já está ativo, evitando oscilação na borda. |
| `blind_corner_wall_clearance_m` | `0.15` | Folga normal às paredes acima da qual ambas as faces são consideradas visíveis (desliga o alerta ao entrar na interseção aberta). |
| `portal_approach_half_angle_rad` | `1.3090` (~75°) | Meio-ângulo máximo entre a direção do robô e o ponto mais próximo do segmento do portal. |
| `affordance_require_dwell_or_low_speed` | `true` | `true`: só ativa o *activity space* se o pedestre estiver lento/parado ou permanecer `>= affordance_min_dwell_sec`. `false`: ativação puramente espacial imediata. |
| `affordance_max_active_speed_mps` | `0.35` | Limite de velocidade (`m/s`) para considerar que um pedestre está utilizando a área de *affordance*. |
| `affordance_min_dwell_sec` | `0.50` | Tempo mínimo (`s`) de permanência contínua dentro do polígono para ativar a *affordance*. |
| `affordance_polygon_margin_m` | `0.10` | Margem externa (`m`) tolerada ao redor do polígono da *affordance*. |
| `zone_transition_boundary_gate_m` | `2.00` | Distância máxima (`m`) até uma fronteira de zona, portal ou *blind corner* para interpretar oclusão/perda como mudança de corredor. |
| `zone_transition_min_speed_mps` | `0.15` | Velocidade mínima prévia (`m/s`) do pedestre antes da perda/oclusão para extrapolar mudança de zona. |
| `zone_transition_hold_sec` | `3.00` | Duração (`s`) durante a qual o evento `pedestrian_changed_zone` permanece publicado após a transição detectada. |

---

## 5. Tópicos Publicados pelo `semantic_map_node`

- `/social_interfaces/sim/predicates` (`social_signs_msgs/msg/SocialPredicateArray`): predicados planos consumidos pela Behavior Tree (`local`, `robot_zone_id`, `robot_zone_type`, `corridor_width_m`, `blind_corner_approaching`, `blind_corner_id`, `blind_corner_dist_m`, `portal_approaching`, `portal_restricted`, `portal_id`, `portal_dist_m`, `affordance_active`, `active_affordance_id`, `active_affordance_category`, `active_affordance_dist_m`, `critical_interaction_active`, `pedestrian_changed_zone`, `changed_zone_pedestrian_id`, `changed_zone_from`, `changed_zone_to`, `changed_zone_reason`).
- `/social_perception/semantic_context` (`social_signs_msgs/msg/SemanticContext`): versão estruturada com listas completas de *affordances* e transições ativas.
- `/social_perception/semantic_markers_static` (`Transient Local`): todas as camadas estáticas do `semantics.yaml`.
- `/social_perception/semantic_markers` (`Volatile`): destaques dinâmicos em tempo real (`[BLIND CORNER]`, `[ACTIVE SPACE]` e setas `[pXXXX: zone_A -> zone_B]`).
- `/diagnostics` (`diagnostic_msgs/msg/DiagnosticArray`): status unificado `social_perception: semantic_map` em modo híbrido (imediato a cada mudança de decisão + *heartbeat* periódico em `diagnostics_heartbeat_hz`), usando `OK` em operação nominal e `WARN` em alertas ativos (*blind corner*, portal restrito, interação crítica ou latência `> 25 ms`). Nunca publica `ERROR`/`STALE` para não disparar ruptura P1 de sensor em `social_interfaces`.

