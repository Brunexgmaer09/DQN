import os, time, csv, argparse, random, math
import torch
import torch.nn as nn
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

from env_pendulo import AmbientePendulo, _N_OBS, ANGULO_MAX
import pendulo_core
from pendulo_core import DT

TOTAL_STEPS     = 50_000_000
BUFFER_SIZE     = 500_000
BATCH           = 256
GAMMA           = 0.99
LR              = 5e-5
EPS_INICIO      = 1.0
EPS_FIM         = 0.01
EPS_DECAY_STEPS = 3_000_000
TARGET_UPDATE   = 5_000
LEARN_INICIO    = 10_000
LEARN_FREQ      = 4
SAVE_FREQ       = 500_000

PERTURB_INICIO    = 999_999_999
PERTURB_OMEGA     = 3.0
PERTURB_INTERVALO = 6.0


class RedeQ(nn.Module):
    def __init__(self, obs_dim: int, n_acoes: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 512), nn.ReLU(),
            nn.Linear(512, 512),     nn.ReLU(),
            nn.Linear(512, 512),     nn.ReLU(),
            nn.Linear(512, n_acoes),
        )

    def forward(self, x):
        return self.net(x.float())


class ReplayBuffer:
    def __init__(self, cap: int, obs_dim: int, dev: str):
        self.cap    = cap
        self.dev    = dev
        self.idx    = 0
        self.tam    = 0
        self.obs    = np.zeros((cap, obs_dim), dtype=np.float32)
        self.prox   = np.zeros((cap, obs_dim), dtype=np.float32)
        self.acoes  = np.zeros(cap, dtype=np.int64)
        self.recomp = np.zeros(cap, dtype=np.float32)
        self.dones  = np.zeros(cap, dtype=np.float32)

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
    prog = min(step / EPS_DECAY_STEPS, 1.0)
    return EPS_INICIO + prog * (EPS_FIM - EPS_INICIO)


def treinar(caminho_retomar=None):
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo: {dev.upper()}")

    os.makedirs("modelos_pendulo_dqn", exist_ok=True)
    os.makedirs("logs/dqn_pendulo",    exist_ok=True)

    env     = AmbientePendulo()
    n_acoes = env.action_space.n

    rede_q      = RedeQ(_N_OBS, n_acoes).to(dev)
    rede_target = RedeQ(_N_OBS, n_acoes).to(dev)
    rede_target.load_state_dict(rede_q.state_dict())
    rede_target.eval()

    opt    = torch.optim.Adam(rede_q.parameters(), lr=LR)
    buffer = ReplayBuffer(BUFFER_SIZE, _N_OBS, dev)

    steps_ini = 0
    if caminho_retomar and os.path.exists(caminho_retomar):
        ckpt = torch.load(caminho_retomar, map_location=dev)
        rede_q.load_state_dict(ckpt["modelo"])
        rede_target.load_state_dict(ckpt["modelo"])
        opt.load_state_dict(ckpt["opt"])
        steps_ini = ckpt.get("steps", 0)
        print(f"Retomando: {steps_ini:,} steps")

    plt.ion()
    fig, ax = plt.subplots(figsize=(12, 6))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.set_title("Triple Pendulum DQN", fontsize=14, fontweight="bold", color="black")
    ax.set_ylabel("Scores", fontsize=12, color="black")
    ax.set_xlabel("Time (Hours)", fontsize=12, color="black")
    ax.tick_params(colors="black")
    ax.grid(True, color="#dddddd", linewidth=0.8)
    for spine in ax.spines.values():
        spine.set_edgecolor("#cccccc")
    linha_r, = ax.plot([], [], color="#00bcd4", lw=1.2)
    log_horas, log_recomp = [], []

    obs, _        = env.reset()
    steps         = steps_ini
    prox_save     = steps_ini + SAVE_FREQ
    t_ini         = time.time()
    ep_recomps    = []
    ep_r          = 0.0
    melhor_r      = float("-inf")
    prox_perturb  = PERTURB_INTERVALO

    csv_f = open("logs/dqn_pendulo/metricas.csv", "w", buffering=1, newline="")
    csv_w = csv.writer(csv_f)
    csv_w.writerow(["steps", "recomp_media", "epsilon", "fps"])

    t_iter  = time.time()
    fps_acc = 0

    while steps < TOTAL_STEPS:
        eps = eps_atual(steps)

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

        env.max_angulo = ANGULO_MAX

        if steps >= PERTURB_INICIO:
            prox_perturb -= DT
            if prox_perturb <= 0:
                env._p.omega1 += random.choice([-1, 1]) * PERTURB_OMEGA
                prox_perturb   = PERTURB_INTERVALO + random.uniform(-1.0, 1.0)

        if terminado or truncado:
            ep_recomps.append(ep_r)
            ep_r         = 0.0
            prox_perturb = PERTURB_INTERVALO
            obs, _       = env.reset()

        if steps >= LEARN_INICIO and steps % LEARN_FREQ == 0:
            obs_b, act_b, rew_b, nxt_b, don_b = buffer.sample(BATCH)

            with torch.no_grad():
                acoes_prox = rede_q(nxt_b).argmax(dim=1, keepdim=True)
                q_prox     = rede_target(nxt_b).gather(1, acoes_prox).squeeze(1)
                q_alvo     = rew_b + GAMMA * q_prox * (1 - don_b)

            q_atual = rede_q(obs_b).gather(1, act_b.unsqueeze(1)).squeeze(1)
            loss    = nn.functional.smooth_l1_loss(q_atual, q_alvo)

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(rede_q.parameters(), 10.0)
            opt.step()

        if steps % TARGET_UPDATE == 0:
            rede_target.load_state_dict(rede_q.state_dict())

        if steps % 10_000 == 0:
            elapsed = int(time.time() - t_ini)
            fps     = int(fps_acc / max(time.time() - t_iter, 1e-6))
            media_r = sum(ep_recomps[-50:]) / max(len(ep_recomps[-50:]), 1)
            eps_log = eps_atual(steps)

            tag = ""
            if media_r > melhor_r and len(ep_recomps) >= 10:
                melhor_r = media_r
                torch.save(
                    {"modelo": rede_q.state_dict(), "opt": opt.state_dict(), "steps": steps},
                    "modelos_pendulo_dqn/dqn_best.pt",
                )
                tag = "  [BEST]"

            print(
                f"steps={steps:>9,} | recomp={media_r:>8.2f}"
                f" | eps={eps_log:.3f} | fps={fps:>6,}"
                f" | tempo={elapsed}s{tag}"
            )
            csv_w.writerow([steps, f"{media_r:.4f}", f"{eps_log:.4f}", fps])
            fps_acc = 0
            t_iter  = time.time()

            log_horas.append((time.time() - t_ini) / 3600)
            log_recomp.append(media_r)
            linha_r.set_data(log_horas, log_recomp)
            ax.relim(); ax.autoscale_view()
            fig.canvas.flush_events()
            plt.pause(0.001)

        if steps >= prox_save:
            path = f"modelos_pendulo_dqn/dqn_{steps // 1000}k.pt"
            torch.save(
                {"modelo": rede_q.state_dict(), "opt": opt.state_dict(), "steps": steps},
                path,
            )
            torch.save(
                {"modelo": rede_q.state_dict(), "opt": opt.state_dict(), "steps": steps},
                "modelos_pendulo_dqn/dqn_final.pt",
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
