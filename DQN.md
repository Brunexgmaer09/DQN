# DQN — Guia de Integracao

Guia baseado na integracao do DQN no Breakout. O DQN se mostrou superior ao PPO neste jogo:
- PPO melhor score: **248** em 24M steps
- DQN melhor score: **676** em menos de 1M steps
- O DQN descobriu sozinho a estrategia do tunel (bola presa atras dos tijolos)

Siga os mesmos passos pra qualquer jogo novo.

---

## Por que DQN e nao PPO?

| | PPO | DQN |
|---|---|---|
| Tipo | on-policy | off-policy (replay buffer) |
| Paralelismo | escala com N envs | single env |
| Sample efficiency | baixa (cada exp usada 1x) | alta (replay reutiliza exp) |
| Melhor pra | espacos de acao continuos | espacos discretos |
| Ideal quando | muita RAM/CPU disponivel | recompensa esparsa |
| Convergencia | rapida em wall-clock | mais lenta mas teto mais alto |

**Regra pratica:** se o seu jogo tem acoes discretas (esq/dir/pular/atirar) e recompensa esparsa (score so muda quando algo acontece), o DQN tende a superar o PPO.

---

## Por que o DQN funcionou tao bem no Breakout?

O **replay buffer** e o segredo. No Breakout, a estrategia do tunel e uma sequencia rara de acoes — a rede precisa descobrir essa sequencia e reforcar ela muitas vezes. O replay buffer guarda essas experiencias raras e as reutiliza dezenas de vezes no treino, enquanto o PPO descarta cada experiencia apos um update.

---

## Requisitos

```bash
# Windows (PowerShell)
pip install torch gymnasium pygame numpy

# WSL (Ubuntu) — opcional, so se quiser rodar no WSL
pip3 install torch gymnasium pygame numpy --break-system-packages
```

O DQN roda bem no Windows diretamente, sem precisar de WSL.

---

## Arquitetura Geral

```
SeuJogo (pygame)
    └── AmbienteSeuJogo (gymnasium.Env)  ← voce implementa
            └── RedeQ (MLP 256x256)      ← rede principal
            └── RedeQ target             ← copia congelada da rede principal
            └── ReplayBuffer             ← memoria circular de experiencias
                    └── Loop DQN (PyTorch puro)
```

---

## Passo 1 — Preparar o Jogo para Receber Acoes da IA

O jogo original usa eventos de teclado. Voce precisa adicionar um metodo que aceite uma acao direta (inteiro) em vez de evento pygame.

**Antes (controle humano):**
```python
def process(self, event):
    if event.type == pygame.KEYDOWN:
        if event.key == pygame.K_LEFT:
            self.velocity.x -= self._speed
        elif event.key == pygame.K_RIGHT:
            self.velocity.x += self._speed
```

**Depois (adicione este metodo, mantenha o original):**
```python
def aplicar_acao(self, acao: int):
    # 0=esquerda  1=parado  2=direita
    if acao == 0:
        self.velocity.x = -self._speed
    elif acao == 2:
        self.velocity.x = self._speed
    else:
        self.velocity.x = 0.0
```

Mantenha o `process()` original intacto — o jogo humano continua funcionando normalmente.

---

## Passo 2 — Criar o Ambiente Gymnasium

Arquivo: `env_seujogo.py`

```python
import os
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")   # sem janela no treino
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")   # sem som no treino

import pygame
import gymnasium as gym
from gymnasium import spaces
import numpy as np

# Importe as constantes e classes do seu jogo aqui

_N_OBS      = 6        # numero de features do vetor de observacao
_STEP_LIMIT = 18_000   # maximo de steps por episodio antes de truncar
_DT         = 1 / 60   # delta time fixo (simula 60fps)


class AmbienteSeuJogo(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, render_mode=None):
        super().__init__()
        pygame.init()
        pygame.display.set_mode((1, 1))   # janela minima pro pygame nao travar

        # Define o espaco de observacao — vetor normalizado entre -1 e 1
        self.observation_space = spaces.Box(
            low=-1.0, high=1.0, shape=(_N_OBS,), dtype=np.float32
        )

        # Define o espaco de acoes — discreto
        self.action_space = spaces.Discrete(3)   # ajuste pra quantas acoes seu jogo tem

        # Instancie aqui os objetos do jogo (paddle, ball, paredes, etc.)
        # ...

        # Registre os callbacks de colisao do seu jogo aqui
        # ...

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        # Reinicie todos os objetos do jogo pro estado inicial
        # ...

        self._health  = 3
        self._steps   = 0

        return self._obs(), {}

    def step(self, acao: int):
        # 1. Aplica a acao no jogo
        self._seu_personagem.aplicar_acao(int(acao))

        # 2. Avanca a simulacao um frame
        self._world.update(_DT)
        self._steps += 1

        recomp    = 0.0
        terminado = False
        truncado  = False

        # 3. Calcula recompensa
        recomp += self._recomp_pendente          # pontos ganhos neste frame
        if self._ball.centery < ALTURA / 2:
            recomp += 0.05                       # shaped reward: bola subindo
        if self._perdeu_vida:
            recomp -= 1.0                        # penalidade por perder vida
        if self._health <= 0:
            terminado = True
        if self._objetivo_completo:
            recomp += 5.0                        # bonus por completar o nivel
            terminado = True
        if self._steps >= _STEP_LIMIT:
            truncado = True

        return self._obs(), recomp, terminado, truncado, {}

    def _obs(self) -> np.ndarray:
        # Retorna vetor de estado normalizado entre -1 e 1
        # Inclua tudo que a rede precisa saber pra tomar uma boa decisao:
        # - posicao e velocidade dos objetos moveis
        # - posicao do personagem/paddle
        # - quantidade de inimigos/tijolos restantes (normalizada)
        return np.array([
            objeto.x / LARGURA * 2 - 1,          # posicao x normalizada
            objeto.y / ALTURA * 2 - 1,           # posicao y normalizada
            objeto.vel_x / VEL_MAX,              # velocidade x normalizada
            objeto.vel_y / VEL_MAX,              # velocidade y normalizada
            personagem.x / LARGURA * 2 - 1,     # posicao do jogador
            itens_restantes / TOTAL_ITENS * 2 - 1,  # progresso normalizado
        ], dtype=np.float32)

    def render(self):
        pass

    def close(self):
        pygame.quit()
```

### Dicas de observacao

Normalize tudo entre -1 e 1:
```python
posicao_x / LARGURA_TELA * 2 - 1   # posicao (0 a LARGURA) → (-1 a 1)
velocidade_x / VEL_MAXIMA           # velocidade (-VEL a VEL) → (-1 a 1)
contagem / TOTAL * 2 - 1            # contagem (0 a TOTAL) → (-1 a 1)
```

**Nao inclua o mapa binario completo** (ex: 108 valores 0/1 pra cada tijolo). Isso polui o espaco de observacao e piora o aprendizado. Use a contagem normalizada no lugar.

### Dicas de funcao de recompensa

| Objetivo | Recompensa sugerida |
|---|---|
| Acao boa (quebrar tijolo, coletar item) | score real do jogo |
| Shaped reward (bola subindo, aproximando do objetivo) | `+0.05` por frame |
| Completar nivel/objetivo | `+5.0` |
| Perder vida / morrer | `-1.0` |
| Step neutro | `0.0` |

**Regra de ouro:** comece simples. Recompensas complexas confundem o agente.

---

## Passo 3 — Script de Treino DQN

Arquivo: `treino_seujogo_dqn.py`

```python
import os, time, csv, argparse, random
import torch
import torch.nn as nn
import numpy as np

from env_seujogo import AmbienteSeuJogo, _N_OBS

# Hiperparametros — valores testados e validados no Breakout
TOTAL_STEPS     = 10_000_000   # total de steps de treino
BUFFER_SIZE     = 100_000      # capacidade do replay buffer
BATCH           = 256          # amostras por update da rede
GAMMA           = 0.99         # desconto de recompensa futura
LR              = 5e-5         # learning rate (1e-4 causa instabilidade em treinos longos)
EPS_INICIO      = 1.0          # epsilon inicial (100% aleatorio)
EPS_FIM         = 0.05         # epsilon final (5% aleatorio — evita colapso por falta de exploracao)
EPS_DECAY_STEPS = 700_000      # steps ate o epsilon atingir EPS_FIM
TARGET_UPDATE   = 5_000        # steps entre sincronizacoes da rede target (2_000 propaga ruido demais)
LEARN_INICIO    = 10_000       # steps antes de comecar a treinar (enche o buffer)
LEARN_FREQ      = 4            # treinar a cada N steps
SAVE_FREQ       = 500_000      # salvar checkpoint a cada N steps


class RedeQ(nn.Module):
    def __init__(self, obs_dim: int, n_acoes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256), nn.ReLU(),
            nn.Linear(256, 256),     nn.ReLU(),
            nn.Linear(256, n_acoes),
        )

    def forward(self, x):
        return self.net(x.float())


class ReplayBuffer:
    def __init__(self, capacidade: int, obs_dim: int, dev: str):
        self.cap    = capacidade
        self.dev    = dev
        self.idx    = 0
        self.tam    = 0
        self.obs    = np.zeros((capacidade, obs_dim), dtype=np.float32)
        self.prox   = np.zeros((capacidade, obs_dim), dtype=np.float32)
        self.acoes  = np.zeros(capacidade, dtype=np.int64)
        self.recomp = np.zeros(capacidade, dtype=np.float32)
        self.dones  = np.zeros(capacidade, dtype=np.float32)

    def add(self, obs, acao, recomp, prox_obs, done):
        self.obs[self.idx]    = obs
        self.prox[self.idx]   = prox_obs
        self.acoes[self.idx]  = acao
        self.recomp[self.idx] = recomp
        self.dones[self.idx]  = float(done)
        self.idx = (self.idx + 1) % self.cap
        self.tam = min(self.tam + 1, self.cap)

    def sample(self, n: int):
        idx = np.random.randint(0, self.tam, size=n)
        return (
            torch.tensor(self.obs[idx],    device=self.dev),
            torch.tensor(self.acoes[idx],  device=self.dev),
            torch.tensor(self.recomp[idx], device=self.dev),
            torch.tensor(self.prox[idx],   device=self.dev),
            torch.tensor(self.dones[idx],  device=self.dev),
        )


def eps_atual(step: int) -> float:
    progresso = min(step / EPS_DECAY_STEPS, 1.0)
    return EPS_INICIO + progresso * (EPS_FIM - EPS_INICIO)


def treinar(caminho_retomar=None):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo: {dev.upper()}")

    os.makedirs("modelos_seujogo_dqn", exist_ok=True)
    os.makedirs("logs/dqn_seujogo", exist_ok=True)

    env     = AmbienteSeuJogo()
    obs_dim = _N_OBS
    n_acoes = env.action_space.n

    # Duas redes identicas: rede_q treina, rede_target fica congelada
    # A target e sincronizada periodicamente — isso estabiliza o treino
    rede_q      = RedeQ(obs_dim, n_acoes).to(dev)
    rede_target = RedeQ(obs_dim, n_acoes).to(dev)
    rede_target.load_state_dict(rede_q.state_dict())
    rede_target.eval()

    opt    = torch.optim.Adam(rede_q.parameters(), lr=LR)
    buffer = ReplayBuffer(BUFFER_SIZE, obs_dim, dev)

    steps_ini = 0
    if caminho_retomar and os.path.exists(caminho_retomar):
        ckpt = torch.load(caminho_retomar, map_location=dev)
        rede_q.load_state_dict(ckpt["modelo"])
        rede_target.load_state_dict(ckpt["modelo"])
        opt.load_state_dict(ckpt["opt"])
        steps_ini = ckpt.get("steps", 0)
        print(f"Retomando: {steps_ini:,} steps")

    obs, _     = env.reset()
    steps      = steps_ini
    prox_save  = steps_ini + SAVE_FREQ
    t_ini      = time.time()
    ep_recomps = []
    ep_r       = 0.0
    melhor_r   = float("-inf")

    csv_f = open("logs/dqn_seujogo/metricas.csv", "w", buffering=1, newline="")
    csv_w = csv.writer(csv_f)
    csv_w.writerow(["steps", "recomp_media", "epsilon", "fps"])

    t_iter  = time.time()
    fps_acc = 0

    while steps < TOTAL_STEPS:
        eps = eps_atual(steps)

        # Epsilon-greedy: explora aleatorio ou usa a rede
        if random.random() < eps:
            acao = env.action_space.sample()
        else:
            with torch.no_grad():
                obs_t = torch.tensor(obs, dtype=torch.float32, device=dev).unsqueeze(0)
                acao  = rede_q(obs_t).argmax(dim=1).item()

        prox_obs, recomp, terminado, truncado, _ = env.step(acao)
        buffer.add(obs, acao, recomp, prox_obs, terminado)
        obs    = prox_obs
        ep_r  += recomp
        steps += 1
        fps_acc += 1

        if terminado or truncado:
            ep_recomps.append(ep_r)
            ep_r   = 0.0
            obs, _ = env.reset()

        # So treina depois de acumular experiencias suficientes no buffer
        if steps >= LEARN_INICIO and steps % LEARN_FREQ == 0:
            obs_b, act_b, rew_b, nxt_b, don_b = buffer.sample(BATCH)

            # Double DQN: rede_q escolhe a acao, rede_target avalia o valor
            with torch.no_grad():
                acoes_prox = rede_q(nxt_b).argmax(dim=1, keepdim=True)
                q_prox     = rede_target(nxt_b).gather(1, acoes_prox).squeeze(1)
                q_alvo     = rew_b + GAMMA * q_prox * (1 - don_b)

            # Atualiza a rede principal
            q_atual = rede_q(obs_b).gather(1, act_b.unsqueeze(1)).squeeze(1)
            loss    = nn.functional.smooth_l1_loss(q_atual, q_alvo)

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(rede_q.parameters(), 10.0)
            opt.step()

        # Sincroniza a rede target periodicamente
        if steps % TARGET_UPDATE == 0:
            rede_target.load_state_dict(rede_q.state_dict())

        if steps % 10_000 == 0:
            elapsed = int(time.time() - t_ini)
            fps     = int(fps_acc / (time.time() - t_iter))
            media_r = sum(ep_recomps[-50:]) / max(len(ep_recomps[-50:]), 1)
            eps_log = eps_atual(steps)

            tag = ""
            if media_r > melhor_r and len(ep_recomps) >= 10:
                melhor_r = media_r
                torch.save(
                    {"modelo": rede_q.state_dict(), "opt": opt.state_dict(), "steps": steps},
                    "modelos_seujogo_dqn/dqn_best.pt",
                )
                tag = "  [BEST]"

            print(
                f"steps={steps:>9,} | recomp_ep={media_r:>7.2f}"
                f" | eps={eps_log:.3f} | fps={fps:>5,} | tempo={elapsed}s{tag}"
            )
            csv_w.writerow([steps, f"{media_r:.4f}", f"{eps_log:.4f}", fps])
            fps_acc = 0
            t_iter  = time.time()

        if steps >= prox_save:
            path = f"modelos_seujogo_dqn/dqn_{steps // 1000}k.pt"
            torch.save(
                {"modelo": rede_q.state_dict(), "opt": opt.state_dict(), "steps": steps},
                path,
            )
            torch.save(
                {"modelo": rede_q.state_dict(), "opt": opt.state_dict(), "steps": steps},
                "modelos_seujogo_dqn/dqn_final.pt",
            )
            print(f"Salvo: {path}")
            prox_save += SAVE_FREQ

    csv_f.close()
    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--retomar", metavar="PT", default=None)
    args = parser.parse_args()
    treinar(caminho_retomar=args.retomar)
```

---

## Passo 4 — Script de Avaliacao (visualizacao)

Arquivo: `avaliar_seujogo.py`

```python
import os, argparse
import torch
import torch.nn as nn
import pygame


class RedeDQN(nn.Module):
    def __init__(self, obs_dim: int, n_acoes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256), nn.ReLU(),
            nn.Linear(256, 256),     nn.ReLU(),
            nn.Linear(256, n_acoes),
        )

    def forward(self, x):
        return self.net(x.float())

    def acao(self, obs_t: torch.Tensor) -> int:
        return self(obs_t).argmax(dim=-1).item()


def avaliar(caminho: str, episodios: int, velocidade: int):
    # Remove modo headless para mostrar a janela
    for var in ("SDL_VIDEODRIVER", "SDL_AUDIODRIVER"):
        if var in os.environ:
            del os.environ[var]

    from env_seujogo import AmbienteSeuJogo, _N_OBS

    ckpt   = torch.load(caminho, map_location="cpu")
    modelo = RedeDQN(obs_dim=_N_OBS, n_acoes=3)   # ajuste n_acoes
    modelo.load_state_dict(ckpt["modelo"])
    modelo.eval()

    env   = AmbienteSeuJogo()
    clock = pygame.time.Clock()

    # Configure a janela real aqui
    screen = pygame.display.set_mode((LARGURA, ALTURA))
    pygame.display.set_caption("IA jogando")
    pygame.mixer.init()

    for ep in range(1, episodios + 1):
        obs, _ = env.reset()
        score  = 0.0

        while True:
            for evt in pygame.event.get():
                if evt.type == pygame.QUIT:
                    env.close()
                    return

            obs_t = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                acao = modelo.acao(obs_t)

            obs, recomp, terminado, truncado, _ = env.step(acao)
            score += recomp

            # Renderize os objetos do jogo aqui
            screen.fill((0, 0, 0))
            for r in env._world.static_rects:
                if not r.is_destroyed:
                    r.render(screen)
            for r in env._world.dynamic_rects:
                if not r.is_destroyed:
                    r.render(screen)
            pygame.display.flip()
            clock.tick(velocidade)

            if terminado or truncado:
                break

        print(f"Episodio {ep:>2} | score: {score:>8.1f}")

    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo",    default="modelos_seujogo_dqn/dqn_best.pt")
    parser.add_argument("--episodios", type=int, default=5)
    parser.add_argument("--velocidade", type=int, default=60)
    args = parser.parse_args()
    avaliar(args.modelo, args.episodios, args.velocidade)
```

---

## Atualizacao — Double DQN (correcao de colapso)

O DQN padrao sofre de **superestimacao de Q-values**: a rede fica confiante demais em acoes ruins, propaga valores errados pela rede target, e destrói o que aprendeu em ciclos repetidos. A solucao e o **Double DQN**, que usa a rede principal para escolher a acao e a rede target apenas para avaliar o valor — eliminando o vies.

### Mudancas aplicadas

| Parametro | Antes | Depois | Por que |
|---|---|---|---|
| `LR` | `1e-4` | `5e-5` | Updates menores = menos instabilidade |
| `TARGET_UPDATE` | `2_000` | `5_000` | Target mais estavel, propaga menos ruido |
| Algoritmo | DQN | **Double DQN** | Elimina superestimacao de Q-values |

### Alteracao no codigo de treino

**Antes (DQN padrao):**
```python
with torch.no_grad():
    q_prox = rede_target(nxt_b).max(dim=1).values
    q_alvo = rew_b + GAMMA * q_prox * (1 - don_b)
```

**Depois (Double DQN):**
```python
with torch.no_grad():
    acoes_prox = rede_q(nxt_b).argmax(dim=1, keepdim=True)   # rede_q escolhe a acao
    q_prox     = rede_target(nxt_b).gather(1, acoes_prox).squeeze(1)  # rede_target avalia
    q_alvo     = rew_b + GAMMA * q_prox * (1 - don_b)
```

A diferenca e sutil mas fundamental: no DQN padrao a mesma rede target escolhe E avalia a acao, criando vies otimista. No Double DQN as responsabilidades sao separadas.

### Quando aplicar essa correcao

Se voce observar o padrao abaixo no seu treino, e sinal de colapso por superestimacao:

```
steps=1,370,000 | recomp=232  [BEST]
steps=1,380,000 | recomp=232
steps=1,390,000 | recomp=225   ← comeca a cair
steps=1,430,000 | recomp=183
steps=1,480,000 | recomp=134   ← colapso confirmado
steps=1,560,000 | recomp=135   ← nao se recupera
```

Aplique as 3 mudancas acima e retome do melhor checkpoint:

```bash
python treino_seujogo_dqn.py --retomar modelos_seujogo_dqn/dqn_best.pt
```

---

## Passo 5 — Ajuste de Hiperparametros

### Epsilon decay (quanto tempo explorar)

| Jogo | EPS_DECAY_STEPS recomendado |
|---|---|
| Simples (paddle, pong) | 500k — 700k |
| Medio (breakout, snake) | 700k — 1.5M |
| Complexo (muitos inimigos) | 2M — 5M |

**Regra:** se o agente ainda nao descobriu a estrategia principal quando o epsilon zerar, aumente. Se ja descobriu antes de zerar, diminua.

### Tamanho do replay buffer

| Situacao | BUFFER_SIZE |
|---|---|
| Episodios curtos (<500 steps) | 50_000 |
| Episodios medios (~2000 steps) | 100_000 |
| Episodios longos (>5000 steps) | 200_000+ |

### Quando o agente nao aprende nada

1. Verifique se a observacao esta normalizada (-1 a 1)
2. Verifique se a recompensa nao esta sempre 0
3. Aumente `LEARN_INICIO` — buffer pequeno no inicio polui o treino
4. Reduza o jogo: observe se o agente pelo menos aprende a nao perder vidas primeiro

### Quando o agente aprende mas estagna

1. Diminua `EPS_FIM` de 0.05 para 0.01 — menos ruido na fase de explotacao
2. Adicione shaped reward — pequena recompensa por comportamento intermediario desejado
3. Aumente `BUFFER_SIZE` — mais diversidade de experiencias

---

## Passo 6 — Grafico ao Vivo durante o Treino

Abre uma janela matplotlib junto com o treino para acompanhar a evolucao da recompensa em tempo real. Nao precisa esperar o treino terminar para ver se a rede esta aprendendo.

### Requisito

```bash
pip install matplotlib
```

### Padrao de implementacao

Adicione no inicio do script de treino (apos os imports):

```python
import matplotlib
matplotlib.use("TkAgg")   # backend que abre janela separada sem travar o loop
import matplotlib.pyplot as plt
```

Inicialize o grafico antes do loop principal:

```python
plt.ion()
fig, (ax_r, ax_e) = plt.subplots(2, 1, figsize=(10, 6))
fig.suptitle("DQN — Treino ao Vivo", fontweight="bold")
fig.patch.set_facecolor("#1a1a1e")
for ax in (ax_r, ax_e):
    ax.set_facecolor("#121216")
    ax.tick_params(colors="#aaaaaa")
    for spine in ax.spines.values():
        spine.set_edgecolor("#444448")

ax_r.set_ylabel("Recomp media (50 ep)", color="#aaaaaa")
ax_e.set_ylabel("Epsilon", color="#aaaaaa")
ax_e.set_xlabel("Steps", color="#aaaaaa")
ax_e.set_ylim(0, 1.05)

log_steps, log_recomp, log_eps = [], [], []
linha_r, = ax_r.plot([], [], color="#dc5037", lw=1.5)
linha_e, = ax_e.plot([], [], color="#5b9bd5", lw=1.5)
```

Dentro do bloco `if steps % 10_000 == 0`, apos calcular `media_r` e `eps_log`, adicione:

```python
log_steps.append(steps)
log_recomp.append(media_r)
log_eps.append(eps_log)

linha_r.set_data(log_steps, log_recomp)
linha_e.set_data(log_steps, log_eps)
ax_r.relim(); ax_r.autoscale_view()
ax_e.relim(); ax_e.autoscale_view()
fig.canvas.flush_events()
plt.pause(0.001)
```

### Dicas de leitura do grafico

| Sinal no grafico | O que significa |
|---|---|
| Recomp subindo constantemente | Rede aprendendo normalmente |
| Recomp estagna e depois cai | Colapso por superestimacao — aplicar Double DQN |
| Recomp oscila muito em torno do mesmo valor | Buffer pequeno ou LR alto |
| Epsilon zerou mas recomp nao subiu | Agente nao aprendeu nada — revisar observacao e recompensa |
| Recomp explode pra cima de repente | Agente descobriu uma estrategia boa — checkpoint salvo |

---

## Comandos Rapidos

```bash
# Treinar (abre grafico automaticamente)
python treino_seujogo_dqn.py

# Retomar treino
python treino_seujogo_dqn.py --retomar modelos_seujogo_dqn/dqn_best.pt

# Ver a IA jogar
python avaliar_seujogo.py --modelo modelos_seujogo_dqn/dqn_best.pt --velocidade 120

# Ver mais rapido
python avaliar_seujogo.py --velocidade 600
```

---

## Resultado no Breakout (referencia)

| Metrica | Valor |
|---|---|
| Steps ate dominar | ~700k |
| Score medio (treino) | ~400 |
| Score maximo (avaliacao) | **676** |
| Estrategia descoberta | tunel (bola presa atras dos tijolos) |
| EPS_DECAY_STEPS usado | 700_000 |
| EPS_FIM usado | 0.01 |
| BUFFER_SIZE usado | 100_000 |

---

## Resumo da Logica do DQN

```
para cada step:
    1. epsilon-greedy: acao aleatoria (eps%) ou melhor acao da rede (1-eps%)
    2. executa acao → recebe (obs, recomp, done)
    3. guarda (obs, acao, recomp, prox_obs, done) no replay buffer

    se steps >= LEARN_INICIO e steps % LEARN_FREQ == 0:
        4. sorteia BATCH experiencias do buffer (nao sequenciais)
        5. Double DQN:
               acao_prox = argmax(Q_rede(prox_obs))        ← rede principal escolhe
               Q-alvo    = recomp + gamma * Q_target(prox_obs, acao_prox)  ← target avalia
        6. calcula loss = smooth_l1(Q_rede(obs, acao), Q-alvo)
        7. backprop e atualiza a rede principal

    se steps % TARGET_UPDATE == 0:
        8. copia pesos da rede principal → rede target

    epsilon decai linearmente de EPS_INICIO ate EPS_FIM ao longo de EPS_DECAY_STEPS
```
