import numpy as np
from math import factorial
from scipy.special import genlaguerre, lpmv
import astropy.units as u
import astropy.constants as const

# ── DIMENSIONS ────────────────────────────────────────────────────────────

len_UNIT    = u.nm
energy_UNIT = u.eV
angle_UNIT  = u.rad


class Hydrogen:
    """
    l→  =  xx̂ +  yŷ +  zẑ   
    dl→ = dxx̂ + dyŷ + dzẑ 
        = dsŝ + sdφ φ̂  + dz ẑ        introduce symmetry and simplify calculation, right hand rule r̂ θ̂  φ̂  and  ŝ φ̂  ẑ
        = drr̂ + rdθθ̂ + rsinθdφ φ̂
    
    v→  = dl→/dt 
        = dx/dt x̂ + dy/dt ŷ + dz/dt ẑ
        = ds/dt ŝ + sdφ/dt  φ̂  + dz/dt  ẑ             v_φ→ = sdφ/dt  φ̂  = dφ/dt ẑ ×  s ŝ right hand rule
                                                                        =   ω→    ×  s ŝ angular velocity show up
        = dr/dt r̂ + r dθ/dt θ̂ + rsinθ dφ/dt  φ̂
    
    ∇→ = ∂/∂x x̂ + ∂/∂y ŷ + ∂/∂z ẑ
       = ∂/∂s ŝ + 1/s ∂/∂φ φ̂  + ∂/∂z ẑ
       = ∂/∂r r̂ + 1/r ∂/∂θ θ̂  + 1/r/sinθ ∂/∂φ φ̂
    
    scalar U to vector U  use ∇→U,  project onto basis 
    vector ∇→U to the same scalar U, U(r→) = U(r→₀) + ∫_{r→₀}^{r→} ∇U · dl→ = U(r→₀) + U(r→) - U(r→₀)
    U = U(x,y,z)
    dU = ∂U/∂x dx + ∂U/∂y dy + ∂U/∂z dz = (∂U/∂x x̂ + ∂U/∂y ŷ + ∂U/∂z ẑ)· (dxx̂ + dyŷ + dzẑ) 
                                        = ∇→ U · dl→  
    
    U = U(r,θ,φ)
    dU = ∂U/∂r dr + ∂U/∂θ dθ + ∂U/∂φ dφ = (∇→_r U + ∇→_θ U + ∇→_φ U) · (drr̂ + rdθθ̂ + rsinθdφ φ̂ )
                                        = (∇→_r U) dr + (∇→_θ U) r dθ + (∇→_φ U) rsinθ dφ
                                        
                            match terms in front of dr, dθ, dφ 
                            ∂U/∂r =  ∇→_r U              ∇→_r =  ∂/∂r
                            ∂U/∂θ = r (∇→_θ U)           ∇→_θ = 1/r ∂/∂θ
                            ∂U/∂φ = rsinθ (∇→_φ U)       ∇→_φ = 1/r/sinθ ∂/∂φ
    
    ∇² = ∂²/∂x²  + ∂²/∂y²  + ∂²/∂z²  
       = 1/s∂/∂s (s ∂/∂s)  + 1/s² ∂²/∂φ² + ∂²/∂z²
       = 1/r²∂/∂r (r² ∂/∂r)   + 1/r²/sinθ ∂/∂θ (sinθ ∂/∂θ )+ 1/r²/sin²θ ∂²/∂φ²
    
    ψ(x,y,z)     ψ(r,θ,φ)     
    solve (▧ ∇²+ ▥)ψ =0 second order space , no time 
    separate variable ψ(x,y,z) = X(x)Y(y)Z(z),  ψ(r,θ,φ)  = R(r)Θ(θ)Φ(φ) 
    
    three eqn,  three constants from separate variable, 
                two independent constants,  
    
    """

    def __init__(self,
                 n=2, l=0, m=0,
                 r=np.linspace(1e-4, 30, 3000) * u.nm,
                 x=np.linspace(-20, 20, 400) * u.nm,
                 z=np.linspace(-20, 20, 400) * u.nm):
        """
        Parameters
        ----------
        n, l, m : int    principal, orbital, magnetic quantum numbers
                         must satisfy n>=1, 0<=l<=n-1, -l<=m<=l
        r        : Quantity  1-D radial grid, used by radial_wavefunction
                   / radial_probability_density [length]
        x, z     : Quantity  1-D Cartesian grids spanning the meridian
                   plane y=0 (the plane containing the z axis) [length]
        """
        if n < 1:
            raise ValueError("n must be >= 1")
        if not (0 <= l <= n - 1):
            raise ValueError("need 0 <= l <= n-1")
        if not (-l <= m <= l):
            raise ValueError("need -l <= m <= l")

        self.n, self.l, self.m = int(n), int(l), int(m)

        self.a0 = const.a0.to(len_UNIT)          # Bohr radius
        self.r = r.to(len_UNIT)
        self.x = x.to(len_UNIT)
        self.z = z.to(len_UNIT)

    # ── energy of the level: E_n = -13.6 eV/n² (infinite nuclear mass) ─────
    def energy(self):
        """
        Returns
        -------
        E_n : Quantity, energy_UNIT (negative = bound)
        """
        E1 = -(const.Ryd * const.h * const.c).to(energy_UNIT)   # 13.6 eV
        return (E1 / self.n ** 2).to(energy_UNIT)

    # ── angular part: Y_l^m(θ,φ)──────
    def angular_wavefunction(self, theta, phi):
        """
        Y_l^m(θ,φ) via scipy.special.lpmv (stable across scipy versions,
        unlike scipy.special.sph_harm/sph_harm_y whose call signature has
        changed between releases).

        Parameters
        ----------
        theta : ndarray  polar angle (from +z axis), radians, in [0,π]
        phi   : ndarray  azimuthal angle, radians, in [0,2π)

        Returns
        -------
        Y : ndarray (complex), same shape as theta/phi
        """
        l, m = self.l, self.m
        mm = abs(m)
        norm = np.sqrt((2 * l + 1) / (4 * np.pi)
                        * factorial(l - mm) / factorial(l + mm))
        Y = norm * lpmv(mm, l, np.cos(theta)) * np.exp(1j * mm * phi)
        if m < 0:
            Y = (-1) ** mm * np.conj(Y)
        return Y

    # ── |Y_l^m(θ,φ)|² ──────
    def angular_probability_density(self, theta, phi):
        """|Y_l^m|²"""
        return np.abs(self.angular_wavefunction(theta, phi)) ** 2

    # ── radial part: R_nl(r)────────────────
    def radial_wavefunction(self, r=None):
        """
        R_nl(r) = sqrt{(2/(n a0))³ (n-l-1)!/(2n(n+l)!)} e^{-r/(n a0)}
                  (2r/(n a0))^l L_{n-l-1}^{2l+1}(2r/(n a0))

        Returns
        -------
        R : ndarray, same shape as r, units of len_UNIT^(-3/2)
        """
        r = self.r if r is None else r
        n, l = self.n, self.l
        rv = r.to_value(len_UNIT)
        a0v = self.a0.to_value(len_UNIT)

        rho = 2 * rv / (n * a0v)
        norm = np.sqrt((2 / (n * a0v)) ** 3
                        * factorial(n - l - 1) / (2 * n * factorial(n + l)))
        L = genlaguerre(n - l - 1, 2 * l + 1)(rho)
        return norm * np.exp(-rho / 2) * rho ** l * L

    # ── ψ_nlm(r,θ,φ) = R_nl(r) Y_l^m(θ,φ) ──────────────
    def wavefunction(self, r, theta, phi):
        return self.radial_wavefunction(r) * self.angular_wavefunction(theta, phi)

    # ── |ψ_nlm(r,θ,φ)|²───────────────────
    def probability_density(self, r, theta, phi):
        return np.abs(self.wavefunction(r, theta, phi)) ** 2

    # ── |ψ_nlm|² r² sinθ────
    def probability_density_weighted(self, r, theta, phi):
        rv = r.to_value(len_UNIT)
        return self.probability_density(r, theta, phi) * rv ** 2 * np.sin(theta)

    # ── r² |R_nl(r)|² ──────────────
    def radial_probability_density(self, r=None):
        r = self.r if r is None else r
        rv = r.to_value(len_UNIT)
        R = self.radial_wavefunction(r)
        return rv ** 2 * np.abs(R) ** 2
