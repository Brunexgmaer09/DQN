import os, argparse, math, random

for _var in ("SDL_VIDEODRIVER", "SDL_AUDIODRIVER"):
    os.environ.pop(_var, None)

import torch
import torch.nn as nn
import pygame
import sys

PERTURB_OMEGA    = 3.0
PERTURB_INTERVALO = 3.0

from env_pendulo import _N_OBS
from pendulo_core import (
    Pendulo, W, H, X_MAX, L1_PX, L2_PX, L3_PX, DT, FORCA,
    MAX_VX, MAX_OM,
)
from pendulo_jogo import (
    gx, desenhar_arena, desenhar_regua, desenhar_trilho,
    desenhar_carrinho, desenhar_pendulo, desenhar_hud,
    BG, GRAY, ORANGE, SCR_SPAN, ARENA_Y, ARENA_H, TRACK_Y,
)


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

    def acao(self, obs_np) -> int:
        t = torch.tensor(obs_np, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            return self(t).argmax(dim=-1).item()


def _obs(p: Pendulo):
    import numpy as np
    return np.array([
        p.x      / X_MAX,
        p.vx     / MAX_VX,
        math.sin(p.theta1),
        math.cos(p.theta1),
        p.omega1 / MAX_OM,
        math.sin(p.theta2),
        math.cos(p.theta2),
        p.omega2 / MAX_OM,
        math.sin(p.theta3),
        math.cos(p.theta3),
        p.omega3 / MAX_OM,
    ], dtype=np.float32).clip(-1.0, 1.0)


def avaliar(caminho: str, episodios: int, velocidade: int):
    ckpt   = torch.load(caminho, map_location="cpu", weights_only=True)
    modelo = RedeQ(obs_dim=_N_OBS, n_acoes=3)
    modelo.load_state_dict(ckpt["modelo"])
    modelo.eval()

    pygame.init()
    tela  = pygame.display.set_mode((W, H))
    pygame.display.set_caption(f"Triple Pendulo DQN — {caminho}")
    clock = pygame.time.Clock()

    fnt_big  = pygame.font.SysFont("Consolas", 42, bold=True)
    fnt_val  = pygame.font.SysFont("Consolas", 22, bold=True)
    fnt_lbl  = pygame.font.SysFont("Consolas", 12, bold=True)
    fnt_tick = pygame.font.SysFont("Consolas", 13)
    fnt_zero = pygame.font.SysFont("Consolas", 13, bold=True)

    ORANGE_L = (220, 80, 55)
    WHITE    = (238, 238, 238)
    CYAN     = (0, 200, 220)
    RED      = (255, 50, 50)

    p          = Pendulo()
    melhor     = 0.0
    rot_roda   = 0.0
    steps_ckpt = ckpt.get("steps", 0)
    perturbando       = False
    prox_perturb      = PERTURB_INTERVALO
    flash_perturb     = 0.0

    for ep in range(1, episodios + 1):
        p.reiniciar()
        rot_roda      = 0.0
        ep_r          = 0.0
        prox_perturb  = PERTURB_INTERVALO
        modo_manual   = False

        while True:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT:
                    pygame.quit(); sys.exit()
                if ev.type == pygame.KEYDOWN:
                    if ev.key == pygame.K_ESCAPE:
                        pygame.quit(); sys.exit()
                    if ev.key == pygame.K_p:
                        perturbando = not perturbando
                    if ev.key == pygame.K_x:
                        modo_manual = not modo_manual

            if perturbando and p.tempo > 0:
                prox_perturb -= DT
                if prox_perturb <= 0:
                    p.omega1 += random.choice([-1, 1]) * PERTURB_OMEGA
                    prox_perturb  = PERTURB_INTERVALO + random.uniform(-1.0, 1.0)
                    flash_perturb = 0.4

            if flash_perturb > 0:
                flash_perturb -= DT

            if modo_manual:
                teclas = pygame.key.get_pressed()
                if teclas[pygame.K_LEFT]  or teclas[pygame.K_a]: acao = 1
                elif teclas[pygame.K_RIGHT] or teclas[pygame.K_d]: acao = 2
                else: acao = 0
            else:
                acao = modelo.acao(_obs(p))

            p.passo(acao)
            ep_r     += p.recomp
            rot_roda += p.vx * DT * (SCR_SPAN / (2 * X_MAX * 16))

            if p.tempo > melhor:
                melhor = p.tempo

            tela.fill(BG)
            desenhar_arena(tela)
            desenhar_regua(tela, fnt_tick, fnt_zero)
            desenhar_trilho(tela)

            mode_txt = "Humano Jogando..." if modo_manual else "IA jogando"
            mode_cor = CYAN if modo_manual else RED
            mode_srf = fnt_big.render(mode_txt, True, mode_cor)
            tela.blit(mode_srf, (W // 2 - mode_srf.get_width() // 2, ARENA_Y + ARENA_H // 2 - mode_srf.get_height() // 2))

            sx = gx(p.x)
            desenhar_pendulo(tela, sx, p.theta1, p.theta2, p.theta3)
            desenhar_carrinho(tela, sx, rot_roda)
            desenhar_hud(tela, p, melhor, fnt_val, fnt_lbl)

            cor_p = CYAN if perturbando else GRAY
            lbl_p = "PERTURBACAO: ON  [P]" if perturbando else "PERTURBACAO: OFF [P]"
            txt_p = fnt_lbl.render(lbl_p, True, cor_p)
            tela.blit(txt_p, (W - txt_p.get_width() - 16, 10))

            cor_x  = ORANGE_L if modo_manual else GRAY
            lbl_x  = "MANUAL: ON  [X]" if modo_manual else "MANUAL: OFF [X]"
            txt_x  = fnt_lbl.render(lbl_x, True, cor_x)
            tela.blit(txt_x, (W - txt_x.get_width() - 16, 26))

            if flash_perturb > 0:
                txt_f = fnt_val.render("IMPACTO!", True, CYAN)
                tela.blit(txt_f, (W // 2 - txt_f.get_width() // 2, ARENA_Y + 12))

            pygame.display.flip()
            clock.tick(velocidade)

            if p.tempo >= 200.0:
                break

        print(f"Episodio {ep:>2} | tempo={p.tempo:.2f}s | recomp={ep_r:.1f}")

    pygame.quit()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo",     default="modelos_pendulo_dqn/dqn_best.pt")
    parser.add_argument("--episodios",  type=int, default=5)
    parser.add_argument("--velocidade", type=int, default=60)
    args = parser.parse_args()
    avaliar(args.modelo, args.episodios, args.velocidade)
