import numpy as np
import astropy.units as u
import astropy.constants as const

len_UNIT = u.m
time_UNIT = u.s
mass_UNIT = u.kg
angle_UNIT = u.rad
freq_UNIT = u.Hz
dens_UNIT = u.kg / u.m ** 3
vel_UNIT = len_UNIT / time_UNIT
accel_UNIT = len_UNIT / time_UNIT ** 2
omega_UNIT = angle_UNIT / time_UNIT


class OrbitLimits:
    """
    ∇²φ = 0 solve for φ  legendre polynomial , then take derivative to get field vec

    φ ~1/r        = -GM'/|r→- r'→| (M'>0 need minus sign)      = kQ'/|r→- r'→|   (Q'>0 or Q'<0)
               g→ = -∇→ φ                                   E→ = -∇→ φ
               F→ = mg→                                     F→ = qE→


           F_tidal→ = GM' dm/|s→ - r→|² rhat -  GM' dm/s² rhat
           F_g→ = -Gm dm/r²  rhat
    roche two body
    F_g→ + F_tidal→ = 0
    M' /|s→ - r→|² -  M' /s²  - m /r²  =0
    M'*(s - r)^-2 -  M' /s²  + m /r²  =0 with |s→|>>|r→| shat = rhat
    M'*[s(1 - r/s)]^-2 -  M' /s²  - m /r²  =0
    M'/s²*(1 + 2r/s) -  M' /s²  - m /r²  =0
    2rM'/s^3 - m /r² =0
    s = r * (2M'/m)**(1/3)
      = R (2ρ'/ρ)**(1/3) with  M = ∫ dm =∫ ρ dV =∫ ρ r² sinθ dθ dφ = 1/3 * R^3 *2 * 2π * ρ' = 4π/3 * R^3 * ρ

    hill radius -- same tidal-balance idea, but the "m/r²" self-gravity term
    (secondary holding onto itself) is replaced by M_primary/r² (primary
    holding onto its satellite), and the tidal puller is now a THIRD body
    (M_outer, e.g. the Sun) instead of the secondary's companion:
    GM_primary/r² = 2 G M_outer r / r_outer^3  ->  r = r_outer (M_primary/(3 M_outer))^(1/3)
    factor of 3, not 2: the extra +1 comes from the centrifugal term in the
    co-rotating frame, which the pure two-body balance above doesn't have.
    """

    def __init__(self,
                 M_primary=5.972e24 * u.kg, R_primary=6.371e6 * u.m,
                 M_secondary=7.342e22 * u.kg, R_secondary=1.737e6 * u.m,
                 s_cm=3.844e8 * u.m,
                 rho_primary=5514 * dens_UNIT, rho_secondary=3344 * dens_UNIT):

        self.M_primary = M_primary.to_value(mass_UNIT)
        self.R_primary = R_primary.to_value(len_UNIT)
        self.M_secondary = M_secondary.to_value(mass_UNIT)
        self.R_secondary = R_secondary.to_value(len_UNIT)
        self.s_cm = s_cm.to_value(len_UNIT)

        self.rho_primary = rho_primary.to_value(dens_UNIT)
        self.rho_secondary = rho_secondary.to_value(dens_UNIT)

        self.G = const.G.to_value(len_UNIT ** 3 / (mass_UNIT * time_UNIT ** 2))

    def delta_radius(self):
        """https://farside.ph.utexas.edu/teaching/336k/Newton/node111.html"""
        return (15 / 4) * (self.M_secondary / self.M_primary) * (self.R_primary / self.s_cm) ** 3 * self.R_primary

    def roche_limit_rigid(self):
        return self.R_primary * (2 * self.rho_primary / self.rho_secondary) ** (1 / 3)

    def roche_limit_fluid(self):
        return 2.44 * self.R_primary * (self.rho_primary / self.rho_secondary) ** (1 / 3)

    def hill_radius(self, M_outer, r_outer):
        
        """has nothing to do with M_secondary,  M_inner is self.M_primary (the body whose Hill sphere this is).
        M_outer, r_outer: the THIRD body's mass and its distance from
        M_primary (e.g. the Sun, and the Earth-Sun distance)"""
        M_outer_ = M_outer.to_value(mass_UNIT)
        r_outer_ = r_outer.to_value(len_UNIT)
        return r_outer_ * (self.M_primary / (3 * M_outer_)) ** (1 / 3)