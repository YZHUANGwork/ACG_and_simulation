import numpy as np
import astropy.units as u
import astropy.constants as const
from scipy.optimize import brentq, least_squares

len_UNIT = u.m


class MinimumPathFixedEndpoints:
    """
    functional derivative
        J[y] = itgl_{x1}^{x2} F(x, y, y', y'', .... y^(n)) dx ,   y(x1)=y1, y(x2)=y2
        
        #purpose find stationary y(x) for J[y] between x1, x2, 
        same gut as finding local minimum dy(x)/dx = 0,
        #taking derivative and set to 0, δJ[y]/δy(x) = 0 
        #change symbol from ∂ to δ, bc ∂ definition is ∂F/∂y = lim_{h→0} [F(x, y+h, y') − F(x, y, y')] / h
        
        F(x, y, y'), ε small const, δy(x) = εη(x), δy'(x) = εη'(x)
        fix endpoint means η(x1) = 0 η(x2) = 0
        J[y+εη(x)] - J[y] = δJ = ∫_{x1}^{x2} F(x, y(x)+εη(x), y'(x)+εη'(x)) - F(x, y(x), y'(x)) dx
                               
                               = ∫_{x1}^{x2} F(x, y(x), y'(x))
                                              + ∂F(x,y,y')/∂y δy + ∂F(x,y,y')/∂y' δy'
                                              + O(ε^2) - F(x, y(x), y'(x)) dx 
                               #taylor expansion MULTI VARIABLE, 1st order 
                               
                               = ∫_{x1}^{x2} F(x, y(x), y'(x))
                                              + ∂F(x,y,y')/∂y δy + ∂F(x,y,y')/∂y' δy' - F(x, y(x), y'(x)) dx 
                               #drop higher O(ε^2) terms
                               
                               = ∫_{x1}^{x2} ∂F(x,y,y')/∂y (y(x)+εη(x)-y(x)) + ∂F(x,y,y')/∂y' (y'(x)+εη'(x)-y'(x)) dx 
                               = ∫_{x1}^{x2} ε ∂F(x,y,y')/∂y η(x) + ε ∂F(x,y,y')/∂y' dη(x)/dx dx 
                               
                               = ∫_{x1}^{x2} ε ∂F(x,y,y')/∂y η(x) + ε d/dx( ∂F(x,y,y')/∂y' η(x)) - εη(x) d/dx(∂F(x,y,y')/∂y')  dx 
                               
                               = ∫_{x1}^{x2} ε ∂F(x,y,y')/∂y η(x) + ε d/dx[ ∂F(x,y,y')/∂y' η(x)] - εη(x) d/dx(∂F(x,y,y')/∂y')  dx 
                               #integrate by part
                               
                               =  ε[ ∂F(x,y,y')/∂y' η(x)]_{x1}^{x2} + itgl_{x1}^{x2} ε ∂F(x,y,y')/∂y η(x)- εη(x) d/dx(∂F(x,y,y')/∂y')  dx 
                               #Leibniz rule 
                               
                               =∫_{x1}^{x2} ε ∂F(x,y,y')/∂y η(x)- εη(x) d/dx(∂F(x,y,y')/∂y') dx 
                               #fix endpoint means η(x1) = 0 η(x2) = 0 
                               
                               =∫_{x1}^{x2} εη(x)[ ∂F(x,y,y')/∂y - d/dx(∂F(x,y,y')/∂y')] dx 
                            
                            δJ =∫_{x1}^{x2} δy(x) [ ∂F(x,y,y')/∂y - d/dx(∂F(x,y,y')/∂y')] dx 
                               
                            δJ =∫_{x1}^{x2} δy(x) δJ /δy(x) dx 
        
        compare form δJ /δy(x) = ∂F(x,y,y')/∂y - d/dx(∂F(x,y,y')/∂y')
        
        #stationary J[y] means δJ /δy(x) = 0 regardless what x is between x1, x2, 
        same gut as finding local minimum dy(x)/dx = 0 for some point x , now its ∂J[y]/∂y = 0 for some y but for all x
        
        0 = ∂F(x,y,y')/∂y - d/dx(∂F(x,y,y')/∂y')
            
        Heavy Chain over Pulleys:  J[y] = ρg itgl_{x1}^{x2} y * sqrt(1+y'^2) ,
                                constrained to a GIVEN length L
                                -> catenary,  y = a*cosh((x-x0)/a) + c

        Soap film supported by a pair of coaxial rings:   J[y] = 2pi itgl_{x1}^{x2} y * sqrt(1+y'^2) dx,
                               F = y * sqrt(1+y'^2)
                                -> catenoid, y = a*cosh((x-x0)/a)
  
    """

    def __init__(self, bc_left, bc_right, length, g=None):
        """
        bc_left, bc_right: the two fixed-endpoint boundary conditions
        of the variational problem, each a full (x, y) point -- not
        just a y value pinned to x=0/x=D.
        """
        x1, y1 = bc_left
        x2, y2 = bc_right
        self.x_left = x1.to_value(len_UNIT)
        self.y_left = y1.to_value(len_UNIT)
        self.x_right = x2.to_value(len_UNIT)
        self.y_right = y2.to_value(len_UNIT)

        self.D = self.x_right - self.x_left
        if self.D <= 0.0:
            raise ValueError(
                f"bc_right (x={self.x_right:.3f} m) must sit to the "
                f"right of bc_left (x={self.x_left:.3f} m)."
            )

        self.L = length.to_value(len_UNIT)
        self.g = (g.to_value(len_UNIT / u.s ** 2) if g is not None
                  else const.g0.to_value(len_UNIT / u.s ** 2))

        straight = np.hypot(self.D, self.y_right - self.y_left)
        if self.L <= straight:
            raise ValueError(
                f"chain length L={self.L:.3f} m must exceed the "
                f"straight-line distance between the endpoints "
                f"({straight:.3f} m) or it cannot sag into a catenary."
            )

        self.chain_a, self.chain_x0, self.chain_c = self._solve_chain()
        self.foam_a, self.foam_x0 = self._solve_foam()

    # ================= chain (catenary) =================================
    def _solve_chain(self):
        D, L = self.D, self.L
        h = self.y_right - self.y_left
        K = np.sqrt(L ** 2 - h ** 2)  # > D, guaranteed in __init__

        def g_of_a(a):
            return 2.0 * a * np.sinh(D / (2.0 * a)) - K

        # f(a) = 2a sinh(D/2a) decreases monotonically from +inf (a->0+)
        # to D (a->inf); K>D so a bracket always exists. Near a_lo the
        # sinh argument is huge and overflows to +inf, which is still
        # the correct sign for bracketing, so the overflow is harmless.
        a_lo, a_hi = 1e-6 * max(D, 1.0), 1e6 * max(D, 1.0)
        with np.errstate(over='ignore'):
            a = brentq(g_of_a, a_lo, a_hi, xtol=1e-12, rtol=1e-12)

        x0 = D / 2.0 - a * np.arcsinh(h / K)
        c = self.y_left - a * np.cosh(x0 / a)
        return a, x0, c

    def chain_shape(self, x):
        """Catenary y(x): x astropy Quantity (absolute coordinate,
        typically in [x_left, x_right]). Returns ndarray, meters."""
        x_local = x.to_value(len_UNIT) - self.x_left
        return self.chain_c + self.chain_a * np.cosh((x_local - self.chain_x0) / self.chain_a)

    def chain_sag(self):
        """Vertical drop (m) of the chain's lowest point below the
        higher endpoint."""
        x_vertex_local = np.clip(self.chain_x0, 0.0, self.D)
        y_vertex = (self.chain_c
                    + self.chain_a * np.cosh((x_vertex_local - self.chain_x0) / self.chain_a))
        return max(self.y_left, self.y_right) - y_vertex

    # ================= foam (catenoid / soap film) =======================
    def _solve_foam(self):
        D = self.D
        yl, yr = self.y_left, self.y_right
        if yl <= 0.0 or yr <= 0.0:
            raise ValueError(
                "foam_shape needs y_left, y_right > 0 -- they are the "
                "physical radii of the two rings the soap film spans."
            )

        def equations(p):
            a, x0 = p
            if a <= 0.0:
                return [1e6, 1e6]
            return [a * np.cosh(x0 / a) - yl,
                    a * np.cosh((D - x0) / a) - yr]

        a0 = 0.5 * min(yl, yr)
        x0_0 = D * yl / (yl + yr)
        sol = least_squares(
            equations, x0=[a0, x0_0],
            bounds=([1e-9, -np.inf], [np.inf, np.inf]),
            xtol=1e-14, ftol=1e-14, gtol=1e-14,
        )
        a, x0 = sol.x
        resid = np.max(np.abs(equations(sol.x)))
        if resid > 1e-6 * max(yl, yr, 1.0):
            raise ValueError(
                "No smooth catenoid (soap film) spans these two rings: "
                "the span is too large relative to their radii. Past "
                "this 'Goldschmidt limit' the true area-minimizing "
                "surface is two flat disks joined by a vanishing "
                "thread, not a smooth catenoid."
            )
        return a, x0

    def foam_shape(self, x):
        """Catenoid radius y(x): x astropy Quantity (absolute coordinate,
        typically in [x_left, x_right]). Returns ndarray, meters."""
        x_local = x.to_value(len_UNIT) - self.x_left
        return self.foam_a * np.cosh((x_local - self.foam_x0) / self.foam_a)

    def foam_waist(self):
        """(x, y) in absolute coordinates of the catenoid's narrowest
        point (its "waist")."""
        x_waist_local = np.clip(self.foam_x0, 0.0, self.D)
        y_waist = self.foam_a * np.cosh((x_waist_local - self.foam_x0) / self.foam_a)
        return x_waist_local + self.x_left, y_waist