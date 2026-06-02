import math
import random
import numpy as np

W, H      = 1920, 1080
G         = 9.8
L1        = 0.8
L2        = 0.8
L3        = 0.8
MASSA_C   = 0.5
MASSA_1   = 0.12
MASSA_2   = 0.09
MASSA_3   = 0.06
FRIC_TRILHO = 0.1
FRIC_PEND   = 0.002
DT        = 1 / 60
FORCA     = 15.0

X_MIN     = -3.0
X_MAX     =  3.0
MAX_VX    = 10.0
MAX_OM    = 15.0

PX_POR_M  = 211
X_CENTRO  = W // 2

BASE_Y    = H - 132
PIV_Y     = BASE_Y - 55
MAX_STEPS = 12000

L1_PX     = 140
L2_PX     = 140
L3_PX     = 140


def m2px(x_m):
    return int(X_CENTRO + x_m * PX_POR_M)


def px2m(x_px):
    return (x_px - X_CENTRO) / PX_POR_M


class Pendulo:
    def __init__(self):
        self.reiniciar()

    def reiniciar(self):
        self.reiniciar_curriculum(0.15)

    def reiniciar_curriculum(self, max_ang: float):
        om_max      = max_ang * 0.3
        self.x      = random.uniform(-1.0, 1.0)
        self.vx     = random.uniform(-0.1, 0.1)
        self.theta1 = math.pi + random.uniform(-max_ang, max_ang)
        self.omega1 = random.uniform(-om_max, om_max)
        self.theta2 = math.pi + random.uniform(-max_ang, max_ang)
        self.omega2 = random.uniform(-om_max, om_max)
        self.theta3 = math.pi + random.uniform(-max_ang, max_ang)
        self.omega3 = random.uniform(-om_max, om_max)
        self.tempo  = 0.0
        self.vivo   = True
        self.recomp = 0.0

    def passo(self, acao):
        forca = 0.0
        if acao == 1:
            forca = -FORCA
        elif acao == 2:
            forca = FORCA

        s1  = math.sin(self.theta1)
        c1  = math.cos(self.theta1)
        s2  = math.sin(self.theta2)
        c2  = math.cos(self.theta2)
        s3  = math.sin(self.theta3)
        c3  = math.cos(self.theta3)
        c12 = math.cos(self.theta1 - self.theta2)
        s12 = math.sin(self.theta1 - self.theta2)
        c13 = math.cos(self.theta1 - self.theta3)
        s13 = math.sin(self.theta1 - self.theta3)
        c23 = math.cos(self.theta2 - self.theta3)
        s23 = math.sin(self.theta2 - self.theta3)

        m123 = MASSA_1 + MASSA_2 + MASSA_3
        m23  = MASSA_2 + MASSA_3

        Mmat = np.array([
            [MASSA_C + m123,        m123*L1*c1,             m23*L2*c2,              MASSA_3*L3*c3          ],
            [m123*L1*c1,            m123*L1**2,             m23*L1*L2*c12,          MASSA_3*L1*L3*c13      ],
            [m23*L2*c2,             m23*L1*L2*c12,          m23*L2**2,              MASSA_3*L2*L3*c23      ],
            [MASSA_3*L3*c3,         MASSA_3*L1*L3*c13,      MASSA_3*L2*L3*c23,      MASSA_3*L3**2          ],
        ], dtype=np.float64)

        fvec = np.array([
            forca - FRIC_TRILHO * self.vx
                + m123*L1*self.omega1**2*s1
                + m23 *L2*self.omega2**2*s2
                + MASSA_3*L3*self.omega3**2*s3,
            m123*G*L1*s1
                - m23*L1*L2*self.omega2**2*s12
                - MASSA_3*L1*L3*self.omega3**2*s13
                - FRIC_PEND*self.omega1,
            m23*G*L2*s2
                + m23*L1*L2*self.omega1**2*s12
                - MASSA_3*L2*L3*self.omega3**2*s23
                - FRIC_PEND*self.omega2,
            MASSA_3*G*L3*s3
                + MASSA_3*L1*L3*self.omega1**2*s13
                + MASSA_3*L2*L3*self.omega2**2*s23
                - FRIC_PEND*self.omega3,
        ], dtype=np.float64)

        try:
            acc = np.linalg.solve(Mmat, fvec)
        except np.linalg.LinAlgError:
            acc = np.zeros(4)

        ax, alp1, alp2, alp3 = acc
        if not np.all(np.isfinite(acc)):
            ax = alp1 = alp2 = alp3 = 0.0

        self.vx     = float(np.clip(self.vx     + ax   * DT, -MAX_VX, MAX_VX))
        self.x     += self.vx * DT
        self.omega1 = float(np.clip(self.omega1 + alp1 * DT, -MAX_OM, MAX_OM))
        self.theta1 += self.omega1 * DT
        self.omega2 = float(np.clip(self.omega2 + alp2 * DT, -MAX_OM, MAX_OM))
        self.theta2 += self.omega2 * DT
        self.omega3 = float(np.clip(self.omega3 + alp3 * DT, -MAX_OM, MAX_OM))
        self.theta3 += self.omega3 * DT
        self.tempo  += DT

        if not all(map(math.isfinite, [
            self.x, self.vx,
            self.theta1, self.omega1,
            self.theta2, self.omega2,
            self.theta3, self.omega3,
        ])):
            self.reiniciar()
            return

        tocou_borda = False
        if self.x < X_MIN:
            self.x  = X_MIN
            self.vx = 0.0
            tocou_borda = True
        if self.x > X_MAX:
            self.x  = X_MAX
            self.vx = 0.0
            tocou_borda = True

        d1 = ((self.theta1 + math.pi) % (2 * math.pi)) - math.pi
        d2 = ((self.theta2 + math.pi) % (2 * math.pi)) - math.pi
        d3 = ((self.theta3 + math.pi) % (2 * math.pi)) - math.pi

        c_d1 = math.cos(d1)
        c_d2 = math.cos(d2)
        c_d3 = math.cos(d3)

        r_ang   = c_d1 + c_d2 + c_d3 + 2.0*(c_d1*c_d2 + c_d1*c_d3 + c_d2*c_d3) + 4.0*c_d1*c_d2*c_d3
        r_omega = -0.005 * (self.omega1**2 + self.omega2**2 + self.omega3**2)
        r_acao  = -0.01  * (forca / FORCA) ** 2
        r_pos   = -3.0   * (self.x / X_MAX) ** 2
        r_zona  = -5.0   if abs(self.x) > X_MAX * 0.7 else 0.0

        self.recomp = r_ang + r_omega + r_acao + r_pos + r_zona
        if tocou_borda:
            self.recomp -= 3.0
