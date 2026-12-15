import numpy as np
import astropy.units as u
import astropy.constants as const

# ── DIMENSIONS ────────────────────────────────────────────────────────────

len_UNIT    = u.nm
time_UNIT   = u.fs
energy_UNIT = u.eV
mass_UNIT   = u.eV
angle_UNIT  = u.rad
ang_k_UNIT      = angle_UNIT/len_UNIT
omega_UNIT  = angle_UNIT/time_UNIT


class WavePacket:
    """
    plane wave: ψ(x) = Amplitude e^(ikx-ωt) #doing free particle only ω(k)=E(k)/ħ = ħk²/2m
    when see e^(i⚫⚪) or sin cos (⚫⚪), 
    can do FT ⚫ ⇔ ⚪  
    
    eg.       FT  k  ⇔  x  with p = hbar k 
              FT  p  ⇔  x
           
    eg.       FT  ω  ⇔  t  with E = hbar ω 
              FT  E  ⇔  t
              
    Definition of Fourier Transform 
    f(⚫) = ∫_{-∞}^{+∞} d⚪ g(⚪) e^(-i⚫⚪) #google Table of Fourier Transform Pairs
    
    write               
    ⚫ = k    
    ⚪ = x
    f = φ
    g = ψ
    
    get φ(k) = ∫_{-∞}^{+∞} dx ψ(x) e^(-ikx)
    want to get ψ(x) = ....φ(k).....
    
    e^(ikx') * φ(k)  =  e^(ikx') * ∫_{-∞}^{+∞} dx ψ(x) e^(-ikx)
    ∫_{-∞}^{+∞} dk e^(ikx') * φ(k) = ∫_{-∞}^{+∞} dk e^(ikx') * ∫_{-∞}^{+∞} dx ψ(x) e^(-ikx) 
                                    = ∫_{-∞}^{+∞} dx ψ(x) ∫_{-∞}^{+∞} dk e^(ikx') * e^(-ikx)   
                                    = ∫_{-∞}^{+∞} dx ψ(x) ∫_{-∞}^{+∞} dk e^{ik(x'-x)}  
                                    
                                    = ∫_{-∞}^{+∞} dx ψ(x) 2 Π δ(x'-x)
                                    # orthogonal 
                                    
                                    = 2 Π ψ(x')
    ψ(x') = 1/(2 Π) * ∫_{-∞}^{+∞} dk e^(ikx') * φ(k)                      
    ψ(x) = 1/(2 Π) *∫_{-∞}^{+∞} dk e^(ikx) * φ(k)
           #replace x' with x
    

    NEED to study        
    wave "PACKET": A PACKET OF PLANE WAVE →gut SUPERPOSE PLANE WAVES →gut many different FREQUENCIES →gut FT
    shape of φ(k) controls the shape of superposed ψ(x)
    
    CHOOSE φ(k) to have GAUSSIAN shape (it can have any kind of shapes, e.g.search Examples of Localized Wave Packets, ``square'' packet )
    →NEED gaussian integral
    
    φ(k) = A e^{-(k-k0)^2/σ^2}
    
    ψ(x) = 1/(2 Π) *∫_{-∞}^{+∞} dk e^(ikx) * A e^{-(k-k0)^2/σ^2}
         = A/(2 Π) *∫_{-∞}^{+∞} dk e^(ikx) e^{-(k-k0)^2/σ^2}
         = A/(2 Π) *∫_{-∞}^{+∞} dk e^(ikx - k^2 /σ^2 + k * 2k0/σ^2 - k0^2/σ^2}
         = e^(-k0^2/σ^2) * A/(2 Π) *∫_{-∞}^{+∞} dk e^(-1/σ^2 * k^2 + (ix + 2k0/σ^2) * k }
         
         = e^(-k0^2/σ^2) * A/(2 Π) * sqrt(Π * σ^2) e^{k0^2/σ^2 -σ^2 x^2/4}
         # use gaussian integral formula sheet a = 1/σ^2, b=ix + 2k0/σ^2, 
                                        b^2/(4a) = [4k0^2/σ^4 -x^2 +4ixk0/σ^2]/ (4/σ^2)= k0^2/σ^2 -σ^2 x^2/4 + ixk0
         
         = A/(2 Π) * sqrt(Π * σ^2) e^{-σ^2 x^2/4 + ixk0 }
         = A/2/sqrt(Π) * σ * e^{-σ^2/4 * x^2 + ik0 * x}
         
         #write in gaussian form
         = A/2/sqrt(Π) * σ * e^{-σ^2/4 * (x- 2ik0/σ^2)^2 - k0^2/σ^2}
         =A/2/sqrt(Π) * σ * e^(-k0^2/σ^2) * e^{-σ^2/4 * (x- 2ik0/σ^2)^2}
         
         #match form 
         = Amplitude * e^{-(x-x0)^2/σ_x^2}
        σ_x = 2/σ 
    
    |ψ(x)|²: probability densify function 
            RELATED TO UNCETAINTY Δx and Δp
                                  
    NEED to study wave "PACKET"(t), FT related to ω,  related to  E,  related to  p,  related to  k
         
    modity      ψ(x)        = 1/(2 Π) *∫_{-∞}^{+∞} dk e^(ikx) * φ(k)
       to       ψ(x,t=0)    = 1/(2 Π) *∫_{-∞}^{+∞} dk e^(ikx) * φ(k,t=0)
            
                ψ(x,t)      = 1/(2 Π) *∫_{-∞}^{+∞} dk e^(ikx) * φ(k,t=0) * e^(-iω(k)t)
    """

    def __init__(self, convert=const.hbar * const.c,
                 m=const.m_e * const.c ** 2,
                 x=np.linspace(-20, 20, 4000) * u.nm,
                 t=0 * u.fs,
                 x0=0 * u.nm,
                 sigma_x=1 * u.nm,
                 k0=5 * u.rad / u.nm):
        """
        Parameters
        ----------
        m       : Quantity  particle rest energy m*c^2 [energy]
        x       : Quantity  spatial grid [length]
        t       : Quantity  the time at which phi(x, t) is evaluated
                  [time]; default 0
        x0      : Quantity  center of the packet at t=0 [length]
        sigma_x : Quantity  position-space standard deviation of |psi|^2
                  at t=0 [length]; sets sigma_k = 1/(2 sigma_x) via the
                  Fourier transform of a Gaussian
        k0      : Quantity  central (carrier) wavenumber [angle/length]
        """
        self.convert = convert.to(u.MeV * u.fm)     # hbar*c, used to move between E and k
        self.hbar_true = (self.convert / const.c).to(u.eV * u.fs)   # true hbar, eV*fs

        self.m = m.to(mass_UNIT)
        self.x = x.to(len_UNIT)
        self.t = t.to(time_UNIT)

        self.x0 = x0.to(len_UNIT)
        self.sigma_x = sigma_x.to(len_UNIT)
        self.k0 = k0.to(ang_k_UNIT)

        # minimum-uncertainty initial state: sigma_x * sigma_k = 1/2
        self.sigma_k = (1 * angle_UNIT) / (2 * self.sigma_x)

        self.phi = None   # psi(x, t), filled in by solve()

    # ── group velocity of the carrier: v_g = hbar*k0/m ─────────────────────
    def group_velocity(self):
        """
        v_g = hbar*k0/m, the speed at which the packet's center moves
        (same v0 used in analytic_solve's moving center x0 + v0*t). Grid-
        independent -- only depends on k0 and m, not on self.x.

        Returns
        -------
        v_g : Quantity, len_UNIT/time_UNIT
        """
        hbar_v = self.hbar_true.to_value(u.eV * u.fs)
        m_v = self.m.to_value(mass_UNIT)
        c_v = const.c.to_value(len_UNIT / time_UNIT)
        k0v = self.k0.to_value(ang_k_UNIT)
        return (hbar_v * k0v * c_v ** 2 / m_v) * (len_UNIT / time_UNIT)

    # ── inverse dispersion: energy from wavenumber, E = hbar^2 k^2/(2m) ───
    def k_to_energy(self, k, V):
        """
        E = (hbar k)^2 / (2m) + V -- the free-particle dispersion relation
        used to advance each plane-wave component in solve().

        Returns
        -------
        E : Quantity, energy_UNIT
        """
        V = V.to(energy_UNIT)
        p = (k * self.convert / angle_UNIT).to(energy_UNIT, equivalencies=u.dimensionless_angles())   # p = hbar k
        return (p ** 2 / (2 * self.m) + V).to(energy_UNIT)

    @staticmethod
    def _time_factor(E, t):
        """exp(-i*omega*t), with omega = E/hbar."""
        omega = (E / const.hbar).to(omega_UNIT, equivalencies=u.dimensionless_angles())
        wt = (omega * t).to_value(angle_UNIT)
        return np.exp(-1j * wt)

    # ── psi(x,0): the initial Gaussian envelope on top of a carrier wave ──
    def psi0(self):
        """
        Returns
        -------
        psi0 : ndarray (complex), shape (len(x),)
        """
        xv = self.x.to_value(len_UNIT)
        x0v = self.x0.to_value(len_UNIT)
        sx = self.sigma_x.to_value(len_UNIT)
        k0v = self.k0.to_value(ang_k_UNIT)

        norm = (2 * np.pi * sx ** 2) ** (-0.25)
        envelope = np.exp(-(xv - x0v) ** 2 / (4 * sx ** 2))
        carrier = np.exp(1j * k0v * xv)
        return norm * envelope * carrier

    # ── numerical Fourier transform: psi(x) -> phi(k) ─────────────────────
    def fourier_transform(self, psi=None):
        """
        FFT psi(x) onto the physical k-grid set by the spatial sampling,
        using the continuum convention psi(x) = (2 pi)^(-1/2) int phi(k)
        e^{ikx} dk  <->  phi(k) = (2 pi)^(-1/2) int psi(x) e^{-ikx} dx.

        Returns
        -------
        k   : Quantity, ang_k_UNIT, shape (len(x),), fftshift-ordered
        phi : ndarray (complex), shape (len(x),), same ordering as k
        """
        psi = self.psi0() if psi is None else psi
        xv = self.x.to_value(len_UNIT)
        dx = xv[1] - xv[0]
        n = len(xv)

        k = 2 * np.pi * np.fft.fftfreq(n, d=dx)                 # rad/len_UNIT
        phi = np.fft.fft(psi) * dx / np.sqrt(2 * np.pi)
        # phase so phi(k) refers to a wave e^{ikx} about x=0, not x=xv[0]
        phi = phi * np.exp(-1j * k * xv[0])

        order = np.argsort(k)
        return k[order] * ang_k_UNIT, phi[order]

    # ── analytic |phi(k)|^2: Gaussian of width sigma_k about k0 ───────────
    def analytic_k_spectrum(self, k):
        """|phi(k)|^2 for the Gaussian envelope, evaluated at k (Quantity)."""
        kv = k.to_value(ang_k_UNIT)
        k0v = self.k0.to_value(ang_k_UNIT)
        sk = self.sigma_k.to_value(ang_k_UNIT)
        norm = 1 / np.sqrt(2 * np.pi * sk ** 2)
        return norm * np.exp(-(kv - k0v) ** 2 / (2 * sk ** 2))

    # ── propagate: FFT -> multiply by free-particle phase -> inverse FFT ──
    def solve(self, t=None):
        """
        psi(x,t) built by decomposing psi(x,0) into plane waves e^{ikx}
        (fourier_transform), advancing each by its own exp(-iE(k)t/hbar)
        (the dispersion relation from k_to_energy), and recombining with
        an inverse FFT.

        Returns
        -------
        phi : ndarray (complex), shape (len(x),), psi(x,t) on self.x
        """
        t = self.t if t is None else t.to(time_UNIT)

        xv = self.x.to_value(len_UNIT)
        dx = xv[1] - xv[0]
        n = len(xv)
        psi0 = self.psi0()

        k_fft = 2 * np.pi * np.fft.fftfreq(n, d=dx) * ang_k_UNIT        # unshifted, matches fft() ordering
        E_k = self.k_to_energy(k_fft, V=0 * u.eV)                   # free-particle dispersion
        phase = self._time_factor(E_k, t)                           # exp(-i E(k) t/hbar), vectorized

        phi_k = np.fft.fft(psi0)
        psi_t = np.fft.ifft(phi_k * phase)

        self.phi = psi_t
        return psi_t

    # ── closed-form benchmark for the same free Gaussian packet ──────────
    def analytic_solve(self, t=None):
        """
        Textbook closed-form solution for a free Gaussian wave packet
        (e.g. Griffiths, Sakurai): with
            alpha(t) = 1 + i hbar t / (2 m sigma_x^2)   (dimensionless)
            v0       = hbar k0 / m                       (group velocity)
        the packet keeps its Gaussian shape, re-centers at x0 + v0 t, and
        its width grows as sigma_x(t) = sigma_x * |alpha(t)|.

        Returns
        -------
        phi : ndarray (complex), shape (len(x),), psi(x,t) on self.x
        """
        t = self.t if t is None else t.to(time_UNIT)

        xv = self.x.to_value(len_UNIT)
        x0v = self.x0.to_value(len_UNIT)
        sx = self.sigma_x.to_value(len_UNIT)
        k0v = self.k0.to_value(ang_k_UNIT)
        tv = t.to_value(time_UNIT)

        hbar_v = self.hbar_true.to_value(u.eV * u.fs)
        m_v = self.m.to_value(mass_UNIT)                 # mc^2, eV
        c_v = const.c.to_value(len_UNIT / time_UNIT)      # nm/fs

        # non-relativistic group velocity v0 = hbar k0 / m = (hbar k0 c^2) / (m c^2)
        v0 = hbar_v * k0v * c_v ** 2 / m_v

        alpha = 1 + 1j * hbar_v * tv / (2 * m_v * sx ** 2 / c_v ** 2)
        xc = x0v + v0 * tv                                 # moving center

        norm = (2 * np.pi * sx ** 2) ** (-0.25) / np.sqrt(alpha)
        gauss = np.exp(-(xv - xc) ** 2 / (4 * sx ** 2 * alpha))
        carrier = np.exp(1j * (k0v * (xv - x0v - 0.5 * v0 * tv)))

        phi = norm * gauss * carrier
        return phi

    # ── position-momentum trade-off: sigma_x(t), sigma_p, and their product
    def uncertainty(self, t=None):
        """
        sigma_p = hbar * sigma_k is constant for a free particle (nothing
        pushes on the momentum distribution); sigma_x(t) grows with time,
        so the uncertainty product sigma_x(t)*sigma_p only moves away
        from, never below, its t=0 minimum of hbar/2.

        Returns
        -------
        sigma_x_t : Quantity, len_UNIT
        sigma_p   : Quantity, energy_UNIT*time_UNIT/len_UNIT (= momentum)
        product   : Quantity, same units as hbar (energy*time)
        ratio     : float, product / (hbar/2) -- 1.0 at t=0, grows after
        """
        t = self.t if t is None else t.to(time_UNIT)

        hbar_v = self.hbar_true.to_value(u.eV * u.fs)
        m_v = self.m.to_value(mass_UNIT)
        c_v = const.c.to_value(len_UNIT / time_UNIT)
        sx = self.sigma_x.to_value(len_UNIT)
        tv = t.to_value(time_UNIT)

        spread = np.sqrt(1 + (hbar_v * tv / (2 * m_v * sx ** 2 / c_v ** 2)) ** 2)
        sigma_x_t = self.sigma_x * spread
        sigma_p = (self.hbar_true * self.sigma_k / (1 * angle_UNIT)).to(
            energy_UNIT * time_UNIT / len_UNIT)

        product = (sigma_x_t * sigma_p).to(u.eV * u.fs)
        ratio = (product / (self.hbar_true / 2)).to_value(u.dimensionless_unscaled)

        return sigma_x_t, sigma_p, product, ratio


class WavePacket2D:
    """
    Free 2D Gaussian wave packet, built from two independent 1D
    WavePacket objects (one along x, one along y).

    The free-particle Hamiltonian in 2D, H = px^2/2m + py^2/2m, has no
    x-y coupling term, so the Schrodinger equation separates exactly:
    any solution can be written psi(x,y,t) = psi_x(x,t) * psi_y(y,t),
    with psi_x and psi_y each independently solving the 1D problem
    already implemented in WavePacket. This class adds no new physics
    -- it is the outer product of two 1D wave packets, one per axis,
    each allowed its own x0/y0, sigma, and k0.
    """

    def __init__(self, convert=const.hbar * const.c,
                 m=const.m_e * const.c ** 2,
                 x=np.linspace(-20, 20, 400) * u.nm,
                 y=np.linspace(-20, 20, 400) * u.nm,
                 t=0 * u.fs,
                 x0=0 * u.nm, y0=0 * u.nm,
                 sigma_x=2 * u.nm, sigma_y=2 * u.nm,
                 k0x=5 * u.rad / u.nm, k0y=0 * u.rad / u.nm):
        """
        Parameters
        ----------
        x, y          : Quantity  spatial grids along each axis [length]
        x0, y0        : Quantity  packet center at t=0 [length]
        sigma_x,sigma_y: Quantity position-space std. dev. along each
                         axis at t=0 [length]
        k0x, k0y      : Quantity  central (carrier) wavenumber along
                         each axis [angle/length]
        """
        # one independent 1D WavePacket per axis -- all the physics
        # (psi0, fourier_transform, solve, uncertainty) is reused as-is
        self.wpx = WavePacket(convert=convert, m=m, x=x, t=t,
                              x0=x0, sigma_x=sigma_x, k0=k0x)
        self.wpy = WavePacket(convert=convert, m=m, x=y, t=t,
                              x0=y0, sigma_x=sigma_y, k0=k0y)

        self.x = self.wpx.x
        self.y = self.wpy.x
        self.t = t.to(time_UNIT)

    # ── psi(x,y,0) = psi_x(x,0) * psi_y(y,0), as a 2D outer product ───────
    def psi0(self):
        """
        Returns
        -------
        psi0 : ndarray (complex), shape (len(x), len(y))
               psi0[i, j] = psi_x(x[i], 0) * psi_y(y[j], 0)
        """
        return np.outer(self.wpx.psi0(), self.wpy.psi0())

    # ── propagate each axis independently, then recombine ─────────────────
    def solve(self, t=None):
        """
        psi(x,y,t) = psi_x(x,t) * psi_y(y,t); each factor is advanced
        by the 1D WavePacket.solve() (FFT -> dispersion phase -> iFFT)
        along its own axis, so the 2D packet moves/spreads along x and
        y independently, exactly like two uncoupled 1D problems.

        Returns
        -------
        psi : ndarray (complex), shape (len(x), len(y))
        """
        psix_t = self.wpx.solve(t)
        psiy_t = self.wpy.solve(t)
        return np.outer(psix_t, psiy_t)

    # ── phi(x,y,0) = phi_x(kx) * phi_y(ky), as a 2D outer product ──────────
    def fourier_transform(self):
        """
        FT2D[psi_x(x)*psi_y(y)](kx,ky) = FT1D[psi_x](kx) * FT1D[psi_y](ky)
        -- exact, by the same separability as psi0()/solve(): a 2D
        Fourier transform of a product f(x)g(y) always factors into the
        product of the two 1D transforms.

        Returns
        -------
        kx, ky : Quantity, ang_k_UNIT, shape (len(x),), (len(y),)
        phi    : ndarray (complex), shape (len(x), len(y))
               phi[i, j] = phi_x(kx[i]) * phi_y(ky[j])
        """
        kx, phix = self.wpx.fourier_transform()
        ky, phiy = self.wpy.fourier_transform()
        return kx, ky, np.outer(phix, phiy)

    # ── |psi(x,y)|^2: the 2D probability density (what the contour shows) ─
    def probability_density(self, psi=None):
        """|psi(x,y)|^2 on the (x,y) grid; defaults to the t=0 packet."""
        psi = self.psi0() if psi is None else psi
        return np.abs(psi) ** 2