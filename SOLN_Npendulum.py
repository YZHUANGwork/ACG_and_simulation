import numpy as np
import astropy.units as u
import astropy.constants as const
from scipy.integrate import solve_ivp

len_UNIT = u.m
time_UNIT = u.s
mass_UNIT = u.kg
angle_UNIT = u.rad
angvel_UNIT = angle_UNIT / time_UNIT


class NPendulum:
    """
    L = 1/2 m1 v1**2 + 1/2 m2 v2**2 + ...+ 1/2 m_n v_n **2 - (m1 g h1 + m2 g h2+ ...+ m_n g h_n)
    hang at (0,0),
    v_n **2 = x_n dot **2 + y_n dot **2 
    h_n = -l_1 cos θ1-l_2 cos θ2-... l_n cos θn
    
    double pendulum 
    x1 = l1 sin θ1
    y1 = -l1 cos θ1
    
    x2 = l1 sin θ1 +l2 sin θ2
    y2 = -l1 cos θ1- l2 cos θ2
    
    L = 1/2 m1 l1**2 θ1dot **2 + 1/2 m2 (l1**2 θ1dot **2 +l2**2 θ2dot **2 + 2 l1 l2 θ1dot θ2dot cos (θ1-θ2) ) + m1 g l1 cos θ1 + m2 g l2 cos θ2 + m2 g l1 cos θ1
    EL EQN :
    (m1+m2) l1 θ1dotdot + m2 l2 θ2dotdot cos (θ1-θ2) + m2 l2 θ2dot**2 sin (θ1-θ2) + (m1+m2) g sin θ1 = 0
    m2 l2 θ2dotdot + m2 l1 θ1dotdot cos (θ1-θ2) - m2 l1 θ1dot**2 sin (θ1-θ2) + m2 g sin θ2 = 0
     
    triple pendulum 
    x1 = l1 sin θ1
    y1 = -l1 cos θ1
    
    x2 = l1 sin θ1 +l2 sin θ2
    y2 = -l1 cos θ1- l2 cos θ2
    
    x3 = l1 sin θ1 +l2 sin θ2 +l3 sin θ3
    y3 = -l1 cos θ1- l2 cos θ2- l3 cos θ3
    
    L = 1/2 m1 l1**2 θ1dot **2 + 1/2 m2 (l1**2 θ1dot **2 +l2**2 θ2dot **2 + 2 l1 l2 θ1dot θ2dot cos (θ1-θ2) ) + 1/2 m3 (l1**2 θ1dot **2 +l2**2 θ2dot **2 +l3**2 θ3dot **2 + 2 l1 l2 θ1dot θ2dot cos (θ1-θ2)+ 2 l1 l3 θ1dot θ3dot cos (θ1-θ3)+ 2 l2 l3 θ2dot θ3dot cos (θ2-θ3) ) + (m1 + m2 + m3) g l1 cos θ1+ (m2 + m3) g l2 cos θ2+ m3 g l3 cos θ3
    EL EQN :
    
    (m1 + m2 + m3) l1 θ1dotdot +(m1 + m2 + m3) g sin θ1 + (m2+m3) l2 θ2dotdot cos(θ1-θ2) + m3 l3 θ3dotdot cos(θ1-θ3) + m2 l2 θ2dot**2 sin(θ1-θ2) + m3 l2 θ2dot**2 sin(θ1-θ2) + m3 l3 θ3dot**2 sin(θ1-θ3) = 0
    
    (m2 + m3) l2 θ2dotdot +(m2 + m3) g sin θ2 + (m2+m3) l1 θ1dotdot cos(θ1-θ2) + m3 l3 θ3dotdot cos(θ2-θ3) - m2 l1 θ1dot**2 sin(θ1-θ2) - m3 l1 θ1dot**2 sin(θ1-θ2) + m3 l3 θ3dot**2 sin(θ2-θ3) = 0
    
    m3 l3 θ3dotdot + m3 g sin θ3 + m3 l2 θ2dotdot cos(θ2-θ3) + m3 l1 θ1dotdot cos(θ1-θ3) - m3 l2 θ2dot**2 sin(θ2-θ3)- m3 l1 θ1dot**2 sin(θ1-θ3) = 0
    """

    def __init__(self, l, m, g=None, theta0=None, omega0=None):
        self.n = len(l)
        self.l = np.array([li.to_value(len_UNIT) for li in l])
        self.m = np.array([mi.to_value(mass_UNIT) for mi in m])
        self.g = (g.to_value(len_UNIT / time_UNIT ** 2) if g is not None
                  else const.g0.to_value(len_UNIT / time_UNIT ** 2))

        if theta0 is None:
            theta0 = [0.0 * angle_UNIT] * self.n
        if omega0 is None:
            omega0 = [0.0 * angvel_UNIT] * self.n
        self.theta0 = np.array([th.to_value(angle_UNIT) for th in theta0])
        self.omega0 = np.array([om.to_value(angvel_UNIT) for om in omega0])

    def _eom(self, t, y): #el EQN generalized coord theta 1,2,...
        n = self.n
        theta, omega = y[:n], y[n:]

        M = np.zeros((n, n))
        F = np.zeros(n)
        for i in range(n):
            F[i] = -self.g * self.l[i] * np.sin(theta[i]) * np.sum(self.m[i:])
            for j in range(n):
                M[i, j] = self.l[i] * self.l[j] * np.cos(theta[i] - theta[j]) * np.sum(self.m[max(i, j):])
                if i != j:
                    F[i] -= self.l[i] * self.l[j] * np.sin(theta[i] - theta[j]) * omega[j] ** 2 * np.sum(self.m[max(i, j):])

        theta_ddot = np.linalg.solve(M, F)
        return np.concatenate([omega, theta_ddot])

    def trajectory(self, t):
        """
        Integrate with solve_ivp and return the Cartesian trajectory of
        every mass. t: astropy Quantity array of times. Returns x, y:
        ndarrays of shape (n, len(t)), SI meters, origin at the fixed
        pivot, y up.
        """
        t = t.to_value(time_UNIT)
        y0 = np.concatenate([self.theta0, self.omega0])

        sol = solve_ivp(self._eom, (t[0], t[-1]), y0, t_eval=t,
                         method="DOP853", rtol=1e-9, atol=1e-9)
        theta = sol.y[:self.n]

        x = np.cumsum(self.l[:, None] * np.sin(theta), axis=0)
        y = -np.cumsum(self.l[:, None] * np.cos(theta), axis=0)
        return x, y