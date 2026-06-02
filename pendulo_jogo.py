import pygame
import pygame.gfxdraw
import math
import sys

from pendulo_core import (
    Pendulo, W, H, X_MAX, L1_PX, L2_PX, L3_PX, DT, FORCA, m2px,
)

pygame.init()

tela  = pygame.display.set_mode((W, H))
pygame.display.set_caption("Triple Pendulo Invertido")
clock = pygame.time.Clock()

BG        = (32,  32,  36)
ARENA_BG  = (20,  20,  24)
ORANGE    = (220, 80,  55)
WHITE     = (238, 238, 238)
GRAY      = (90,  90,  98)
GRAY_MID  = (60,  60,  66)
TICK_COL  = (160, 160, 168)

ARENA_X, ARENA_Y = 115, 125
ARENA_W, ARENA_H = 1690, 609
ARENA_R          = 39

TRACK_Y  = ARENA_Y + ARENA_H - 125
TRACK_X1 = ARENA_X + 77
TRACK_X2 = ARENA_X + ARENA_W - 77
TRACK_H  = 11
SCR_SPAN = TRACK_X2 - TRACK_X1

RULER_Y  = ARENA_Y + ARENA_H + 39


def gx(x_m):
    return int(W // 2 + x_m * (SCR_SPAN / 2) / X_MAX)


def _circulo(surf, cx, cy, r, cor):
    pygame.gfxdraw.filled_circle(surf, cx, cy, r, cor)
    pygame.gfxdraw.aacircle(surf, cx, cy, r, cor)


def roda(surf, cx, cy, raio, rot):
    _circulo(surf, cx, cy, raio,     WHITE)
    _circulo(surf, cx, cy, raio - 3, (50, 50, 55))
    _circulo(surf, cx, cy, 4,        WHITE)
    for i in range(5):
        a  = i / 5 * math.pi * 2 + rot
        x1 = cx + int(math.cos(a) * 4)
        y1 = cy + int(math.sin(a) * 4)
        x2 = cx + int(math.cos(a) * (raio - 3))
        y2 = cy + int(math.sin(a) * (raio - 3))
        pygame.draw.aaline(surf, (180, 180, 188), (x1, y1), (x2, y2))


def desenhar_carrinho(surf, sx, rot_roda):
    dy = 14
    for wx in [sx - 24, sx + 24]:
        roda(surf, wx, TRACK_Y - dy, 16, rot_roda)
        roda(surf, wx, TRACK_Y + dy, 16, rot_roda)
    _circulo(surf, sx, TRACK_Y, 18, ORANGE)
    _circulo(surf, sx, TRACK_Y, 10, (255, 120, 90))


def desenhar_pendulo(surf, sx, theta1, theta2, theta3):
    j1x = sx + int(math.sin(theta1) * L1_PX)
    j1y = TRACK_Y - int(math.cos(theta1) * L1_PX)
    pygame.draw.aaline(surf, WHITE, (sx, TRACK_Y), (j1x, j1y))
    pygame.draw.aaline(surf, WHITE, (sx, TRACK_Y + 1), (j1x, j1y + 1))
    pygame.draw.aaline(surf, WHITE, (sx + 1, TRACK_Y), (j1x + 1, j1y))
    _circulo(surf, j1x, j1y, 10, ORANGE)
    _circulo(surf, j1x, j1y,  5, (255, 120, 90))

    j2x = j1x + int(math.sin(theta2) * L2_PX)
    j2y = j1y - int(math.cos(theta2) * L2_PX)
    pygame.draw.aaline(surf, WHITE, (j1x, j1y), (j2x, j2y))
    pygame.draw.aaline(surf, WHITE, (j1x, j1y + 1), (j2x, j2y + 1))
    pygame.draw.aaline(surf, WHITE, (j1x + 1, j1y), (j2x + 1, j2y))
    _circulo(surf, j2x, j2y, 12, ORANGE)
    _circulo(surf, j2x, j2y,  6, (255, 120, 90))

    j3x = j2x + int(math.sin(theta3) * L3_PX)
    j3y = j2y - int(math.cos(theta3) * L3_PX)
    pygame.draw.aaline(surf, WHITE, (j2x, j2y), (j3x, j3y))
    pygame.draw.aaline(surf, WHITE, (j2x, j2y + 1), (j3x, j3y + 1))
    pygame.draw.aaline(surf, WHITE, (j2x + 1, j2y), (j3x + 1, j3y))
    _circulo(surf, j3x, j3y, 14, ORANGE)
    _circulo(surf, j3x, j3y,  7, (255, 120, 90))


def desenhar_trilho(surf):
    pygame.draw.rect(surf, WHITE,
                     (TRACK_X1, TRACK_Y - TRACK_H // 2, SCR_SPAN, TRACK_H),
                     border_radius=TRACK_H // 2)


def desenhar_arena(surf):
    pygame.draw.rect(surf, ARENA_BG,
                     (ARENA_X, ARENA_Y, ARENA_W, ARENA_H),
                     border_radius=ARENA_R)
    pygame.draw.rect(surf, ORANGE,
                     (ARENA_X, ARENA_Y, ARENA_W, ARENA_H),
                     3, border_radius=ARENA_R)


def desenhar_regua(surf, fnt_tick, fnt_zero):
    cx    = W // 2
    scale = (SCR_SPAN / 2) / X_MAX
    for offset_dm in range(-30, 31):
        offset_m = offset_dm / 10.0
        sx       = cx + int(offset_m * scale)
        eh_100   = (offset_dm % 10 == 0)
        eh_50    = (offset_dm % 5 == 0)
        eh_zero  = (offset_dm == 0)
        h_tick   = 16 if eh_100 else (10 if eh_50 else 5)
        cor      = ORANGE if eh_zero else (TICK_COL if eh_100 else GRAY_MID)
        pygame.draw.line(surf, cor, (sx, RULER_Y), (sx, RULER_Y + h_tick), 2 if eh_zero else 1)
    for label in (-3, -2, -1, 0, 1, 2, 3):
        sx  = cx + int(label * scale)
        fnt = fnt_zero if label == 0 else fnt_tick
        cor = ORANGE if label == 0 else TICK_COL
        txt = fnt.render(f"{label}m", True, cor)
        surf.blit(txt, (sx - txt.get_width() // 2, RULER_Y + 22))


def desenhar_hud(surf, st, melhor, fnt_val, fnt_lbl):
    painel = pygame.Surface((230, 80), pygame.SRCALPHA)
    painel.fill((15, 15, 18, 200))
    pygame.draw.rect(painel, (*ORANGE, 140), (0, 0, 230, 80), 1, border_radius=10)
    surf.blit(painel, (12, 8))
    surf.blit(fnt_lbl.render("TEMPO",   True, GRAY),   (22, 20))
    surf.blit(fnt_val.render(f"{st.tempo:.2f}s", True, WHITE),  (100, 16))
    surf.blit(fnt_lbl.render("RECORDE", True, GRAY),   (22, 52))
    surf.blit(fnt_val.render(f"{melhor:.2f}s",   True, ORANGE), (112, 48))


def tela_game_over(surf, st, melhor, fnt_big, fnt_val, fnt_lbl):
    overlay = pygame.Surface((W, H), pygame.SRCALPHA)
    overlay.fill((10, 10, 12, 210))
    surf.blit(overlay, (0, 0))
    pw, ph = 420, 160
    px, py = W // 2 - pw // 2, H // 2 - ph // 2
    painel = pygame.Surface((pw, ph), pygame.SRCALPHA)
    painel.fill((20, 20, 24, 230))
    pygame.draw.rect(painel, ORANGE, (0, 0, pw, ph), 2, border_radius=16)
    surf.blit(painel, (px, py))
    for txt, cor, dy in [
        (fnt_big.render("CAIU", True, ORANGE),                    ORANGE, 14),
        (fnt_val.render(f"Tempo   {st.tempo:.2f}s", True, WHITE), WHITE,  68),
        (fnt_val.render(f"Recorde {melhor:.2f}s",   True, ORANGE),ORANGE, 98),
        (fnt_lbl.render("ESPACO para reiniciar",     True, GRAY),  GRAY,  132),
    ]:
        surf.blit(txt, (W // 2 - txt.get_width() // 2, py + dy))


def main():
    fnt_big  = pygame.font.SysFont("Consolas", 42, bold=True)
    fnt_val  = pygame.font.SysFont("Consolas", 22, bold=True)
    fnt_lbl  = pygame.font.SysFont("Consolas", 12, bold=True)
    fnt_tick = pygame.font.SysFont("Consolas", 13)
    fnt_zero = pygame.font.SysFont("Consolas", 13, bold=True)

    pendulo  = Pendulo()
    melhor   = 0.0
    rot_roda = 0.0

    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                pygame.quit(); sys.exit()
            if ev.type == pygame.KEYDOWN:
                if ev.key == pygame.K_SPACE and not pendulo.vivo:
                    pendulo.reiniciar()

        forca = 0.0
        teclas = pygame.key.get_pressed()
        if teclas[pygame.K_LEFT]  or teclas[pygame.K_a]: forca = -FORCA
        if teclas[pygame.K_RIGHT] or teclas[pygame.K_d]: forca =  FORCA

        if pendulo.vivo:
            pendulo.passo(1 if forca < 0 else 2 if forca > 0 else 0)
            if pendulo.tempo > melhor:
                melhor = pendulo.tempo
            rot_roda += pendulo.vx * DT * (SCR_SPAN / (2 * X_MAX * 16))

        tela.fill(BG)
        desenhar_arena(tela)
        desenhar_regua(tela, fnt_tick, fnt_zero)
        desenhar_trilho(tela)

        sx = gx(pendulo.x)
        desenhar_pendulo(tela, sx, pendulo.theta1, pendulo.theta2, pendulo.theta3)
        desenhar_carrinho(tela, sx, rot_roda)
        desenhar_hud(tela, pendulo, melhor, fnt_val, fnt_lbl)

        if not pendulo.vivo:
            tela_game_over(tela, pendulo, melhor, fnt_big, fnt_val, fnt_lbl)

        dica = fnt_lbl.render("A / D  ou  SETAS  para mover", True, GRAY)
        tela.blit(dica, (W // 2 - dica.get_width() // 2, H - 18))

        pygame.display.flip()
        clock.tick(60)


if __name__ == "__main__":
    main()
