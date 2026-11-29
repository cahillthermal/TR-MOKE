"""
tr_moke_model.py
================
Physical model of the non-linear response of a ferromagnetic thin film transducer
in a Time-Resolved Magneto-Optic Kerr Effect (TR-MOKE) experiment.

Physical Assumptions:
- Thin metal film on a substrate with finite thermal conductivity and volumetric heat capacity.
- Heat flow is predominately one-dimensional and governed by the substrate thermal effusivity:
      e_s = sqrt(k_s * C_v,s)
- Film cools to the substrate via interfacial thermal conductance G.
- Default substrate properties are sapphire: k_s = 35 W/(m*K), C_v,s = 3.1 MJ/(m^3*K).
- Magnetization M(T) follows a power law below Curie temperature T_c:
      M(T) = M_0 * [1 - (T / T_c)^gamma]   (Bloch law, default gamma = 3/2)
      or M_0 * (1 - T / T_c)^gamma
  and drops to 0 for T >= T_c.
- Probe pulse is weak (negligible heating) and samples Kerr rotation theta_K proportional to M(T).
- Laser repetition rate (f_rep = 80 MHz) and pump modulation (f_mod = 10 MHz)
  with lock-in detection at f_mod.
"""

from dataclasses import dataclass
from typing import Literal, Optional, Tuple, Union
import numpy as np
from scipy.special import erf, wofz
from scipy.optimize import brentq


@dataclass
class TRMOKEModel:
    """
    Time-Resolved Magneto-Optic Kerr Effect (TR-MOKE) model for a ferromagnetic thin film.

    Parameters:
    -----------
    d_film : float
        Thickness of the metal film in meters. Default: 20 nm (20e-9 m).
    G_interface : float
        Thermal conductance per unit area between film and substrate in W/(m^2*K).
        Default: 100 MW/(m^2*K) (100e6 W/(m^2*K)).
    C_v : float
        Volumetric heat capacity of the metal film in J/(m^3*K).
        Default: 3 J/(cm^3*K) = 3e6 J/(m^3*K).
    T_c : float
        Curie temperature of the ferromagnetic film in Kelvin. Default: 330 K.
    T_0 : float
        Base temperature of the sample in Kelvin. Default: 300 K.
    mag_exponent : float
        Exponent describing the temperature dependence of magnetization below T_c.
        Default: 1.5 (3/2, Bloch power law).
    f_mod : float
        Modulation frequency of the pump beam in Hertz. Default: 10 MHz (10e6 Hz).
    f_rep : float
        Repetition rate of the pulsed laser in Hertz. Default: 80 MHz (80e6 Hz).
    absorptance : float
        Fraction of incident pump energy absorbed by the film. Default: 0.30 (30%).
    M_0 : float
        Saturation magnetization at T = 0 K in arbitrary units. Default: 1.0.
    mag_model : str
        Functional form for M(T) below T_c:
        - 'bloch': M(T) = M_0 * (1 - (T/T_c)^gamma) (default, gamma = 1.5)
        - 'critical': M(T) = M_0 * (1 - T/T_c)^gamma
        Default: 'bloch'.
    pulse_width_sigma : float
        Gaussian pulse width sigma (in seconds) for instrument response convolution.
        Set to 0 for ideal instantaneous step response. Default: 1.5e-12 (1.5 ps).
    substrate_k : float or None
        Thermal conductivity of the substrate in W/(m*K).
        Default: 35.0 W/(m*K) (sapphire). Set to np.inf or None for infinite heat sink.
    substrate_Cv : float or None
        Volumetric heat capacity of the substrate in J/(m^3*K).
        Default: 3.1 MJ/(m^3*K) = 3.1e6 J/(m^3*K) (sapphire). Set to np.inf or None for infinite heat sink.
    """

    d_film: float = 20e-9
    G_interface: float = 100e6
    C_v: float = 3e6
    T_c: float = 330.0
    T_0: float = 300.0
    mag_exponent: float = 1.5
    f_mod: float = 10e6
    f_rep: float = 80e6
    absorptance: float = 0.30
    M_0: float = 1.0
    mag_model: Literal["bloch", "critical"] = "bloch"
    pulse_width_sigma: float = 1.5e-12
    accum_ratio: float = 0.20
    thermal_phase_lag: float = 35.0
    w_pump: float = 10e-6
    w_probe: float = 10e-6
    n_spatial_nodes: int = 50
    substrate_k: Optional[float] = 35.0
    substrate_Cv: Optional[float] = 3.1e6

    @property
    def C_film(self) -> float:
        """Areal heat capacity of the metal film (J / (m^2 * K))."""
        return self.C_v * self.d_film

    @property
    def effusivity_substrate(self) -> float:
        """
        Thermal effusivity of the substrate in J / (m^2 * K * s^0.5).
        Governs 1D heat flow into the semi-infinite substrate:
            e_s = sqrt(k_sub * C_v_sub)
        For sapphire (default):
            k_sub = 35 W/(m*K), C_v_sub = 3.1 MJ/(m^3*K) = 3.1e6 J/(m^3*K)
            e_s = sqrt(35 * 3.1e6) = 10,416.33 J/(m^2 * K * s^0.5).
        Returns np.inf if substrate_k or substrate_Cv is infinite or None.
        """
        if self.substrate_k is None or self.substrate_Cv is None:
            return np.inf
        if np.isinf(self.substrate_k) or np.isinf(self.substrate_Cv):
            return np.inf
        return float(np.sqrt(self.substrate_k * self.substrate_Cv))

    @property
    def substrate_effusivity(self) -> float:
        """Alias for effusivity_substrate."""
        return self.effusivity_substrate

    def _substrate_roots(self) -> Tuple[complex, complex]:
        r"""
        Characteristic roots p1, p2 for 1D heat diffusion from the thin film
        into a semi-infinite substrate across interfacial conductance G.
            u^2 + (G / e_s) * u + (G / C_film) = 0
            u = sqrt(s)
            p1, p2 = (alpha \mp sqrt(alpha^2 - 4*beta)) / 2
        where alpha = G / e_s and beta = G / C_film = 1 / tau_thermal.
        """
        e_s = self.effusivity_substrate
        if np.isinf(e_s):
            return 0.0 + 0j, (1.0 / self.tau_thermal) + 0j
        alpha = self.G_interface / e_s
        beta = 1.0 / self.tau_thermal
        disc = alpha**2 - 4.0 * beta
        sqrt_disc = np.sqrt(disc + 0j)
        p1 = (alpha - sqrt_disc) / 2.0
        p2 = (alpha + sqrt_disc) / 2.0
        return p1, p2

    def thermal_decay_kernel(self, t: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Exact normalized 1D thermal impulse response h(t) = Delta_T(t) / Delta_T_jump
        of the metal film on a substrate with finite effusivity e_s across interface conductance G.

        Analytical form in Laplace domain:
            bar{T}(s) / Delta_T_jump = (u + alpha) / [u * (u^2 + alpha*u + beta)]
        where u = sqrt(s), alpha = G / e_s, beta = G / C_film.

        Time-domain solution:
            h(t) = Re{ [p2 * w(i*p1*sqrt(t)) - p1 * w(i*p2*sqrt(t))] / (p2 - p1) }
        where w(z) = exp(-z^2) * erfc(-i*z) is the Faddeeva function.

        When e_s -> infty, h(t) reduces exactly to exp(-t / tau_thermal).
        """
        e_s = self.effusivity_substrate
        t_arr = np.asarray(t, dtype=float)
        is_scalar = np.isscalar(t)

        if np.isinf(e_s):
            h = np.where(t_arr >= 0.0, np.exp(-t_arr / self.tau_thermal), 0.0)
            if is_scalar:
                return float(h.item())
            return h

        p1, p2 = self._substrate_roots()
        h = np.zeros_like(t_arr, dtype=float)
        pos = t_arr > 0.0

        if np.any(pos):
            t_pos = t_arr[pos]
            sqrt_t = np.sqrt(t_pos)
            z1 = 1j * p1 * sqrt_t
            z2 = 1j * p2 * sqrt_t
            w1 = wofz(z1)
            w2 = wofz(z2)
            diff_p = p2 - p1
            if abs(diff_p) > 1e-12:
                val = (p2 * w1 - p1 * w2) / diff_p
            else:
                val = (1.0 - 2.0 * (p1**2) * t_pos) * w1 + (2.0 * p1 * sqrt_t) / np.sqrt(np.pi)
            h[pos] = np.real(val)

        h[t_arr == 0.0] = 1.0
        h[t_arr < 0.0] = 0.0

        if is_scalar:
            return float(h.item())
        return h

    @property
    def tau_thermal(self) -> float:
        """
        Characteristic thermal decay time constant tau_th = C_film / G_interface (seconds).
        For 20 nm film, C_v = 3 J/(cm^3*K), G = 100 MW/(m^2*K):
            C_film = 0.06 J/(m^2*K)
            tau_th = 0.06 / 1e8 = 600 ps.
        """
        return self.C_film / self.G_interface

    @property
    def tau_rep(self) -> float:
        """Time between laser pulses (seconds): 1 / f_rep (12.5 ns for 80 MHz)."""
        return 1.0 / self.f_rep

    @property
    def T_mod(self) -> float:
        """Period of the pump modulation (seconds): 1 / f_mod (100 ns for 10 MHz)."""
        return 1.0 / self.f_mod

    @property
    def pulses_per_mod_cycle(self) -> int:
        """Number of laser pulses in one pump modulation period: f_rep / f_mod (8 for 80/10)."""
        return int(round(self.f_rep / self.f_mod))

    @property
    def delta_T_curie(self) -> float:
        """Temperature rise needed to reach Curie temperature from base temperature (K)."""
        return max(0.0, self.T_c - self.T_0)

    @property
    def critical_absorbed_fluence(self) -> float:
        """
        Minimum absorbed energy per unit area (J/m^2) to reach T_c from T_0 in a single pulse:
            F_abs,crit = C_film * (T_c - T_0)
        """
        return self.C_film * self.delta_T_curie

    @property
    def critical_incident_fluence(self) -> float:
        """
        Minimum incident pump energy per unit area (J/m^2) to reach T_c from T_0 in a single pulse:
            F_crit = F_abs,crit / absorptance
        """
        return self.critical_absorbed_fluence / self.absorptance

    @property
    def M_base(self) -> float:
        """Magnetization at base temperature T_0."""
        return float(self.magnetization(self.T_0))

    def magnetization(self, T: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Compute the spontaneous magnetization M(T) at temperature T.

        Parameters:
        -----------
        T : float or np.ndarray
            Temperature in Kelvin.

        Returns:
        --------
        M : float or np.ndarray
            Spontaneous magnetization in units of M_0. Zero for T >= T_c.
        """
        T_arr = np.asarray(T, dtype=float)
        M = np.zeros_like(T_arr)
        mask = (T_arr >= 0.0) & (T_arr < self.T_c)

        if self.mag_model == "bloch":
            # Bloch T^alpha law: M(T) = M_0 * (1 - (T / T_c)^alpha)
            M[mask] = self.M_0 * (1.0 - (T_arr[mask] / self.T_c) ** self.mag_exponent)
        elif self.mag_model == "critical":
            # Scaling form: M(T) = M_0 * (1 - T / T_c)^alpha
            M[mask] = self.M_0 * ((1.0 - T_arr[mask] / self.T_c) ** self.mag_exponent)
        else:
            raise ValueError(f"Unknown mag_model: {self.mag_model}")

        if np.isscalar(T):
            return float(M.item())
        return M

    def dM_dT(self, T: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Derivative of magnetization with respect to temperature dM/dT.
        Used for analyzing linear response limits.
        """
        T_arr = np.asarray(T, dtype=float)
        dM = np.zeros_like(T_arr)
        mask = (T_arr >= 0.0) & (T_arr < self.T_c)

        if self.mag_model == "bloch":
            dM[mask] = -self.M_0 * (self.mag_exponent / self.T_c) * (T_arr[mask] / self.T_c) ** (self.mag_exponent - 1.0)
        elif self.mag_model == "critical":
            dM[mask] = -self.M_0 * (self.mag_exponent / self.T_c) * ((1.0 - T_arr[mask] / self.T_c) ** (self.mag_exponent - 1.0))

        if np.isscalar(T):
            return float(dM.item())
        return dM

    def pulse_temperature_jump(self, incident_fluence: float) -> float:
        """
        Calculate instantaneous temperature rise Delta_T_jump (K) from one pump pulse.
            Delta_T_jump = (absorptance * F_incident) / C_film
        """
        absorbed_fluence = self.absorptance * incident_fluence
        return absorbed_fluence / self.C_film

    def duration_above_curie(self, incident_fluence: float) -> float:
        """
        Time (seconds) during which the film temperature remains above T_c
        following a single pump pulse of given incident fluence.
        If Delta_T_jump <= T_c - T_0, returns 0.0.
        For an infinite heat sink:
            t_above = tau_th * ln( Delta_T_jump / (T_c - T_0) )
        For a substrate with finite effusivity, solves h(t) = (T_c - T_0) / Delta_T_jump.
        """
        delta_T_jump = self.pulse_temperature_jump(incident_fluence)
        if delta_T_jump <= self.delta_T_curie or self.delta_T_curie == 0:
            return 0.0

        if np.isinf(self.effusivity_substrate):
            return self.tau_thermal * np.log(delta_T_jump / self.delta_T_curie)

        target_ratio = self.delta_T_curie / delta_T_jump
        t_est = (self.C_film / (self.effusivity_substrate * target_ratio)) ** 2 / np.pi
        t_max = max(10.0 * self.tau_thermal, 4.0 * t_est)
        while self.thermal_decay_kernel(t_max) > target_ratio:
            t_max *= 2.0

        t_above = brentq(lambda t: self.thermal_decay_kernel(t) - target_ratio, 0.0, t_max)
        return float(t_above)

    def single_pulse_thermal_profile(
        self,
        t_delay: np.ndarray,
        incident_fluence: float,
        use_convolution: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Compute temperature rise Delta_T(t_d) and absolute temperature T(t_d) for a single pulse,
        incorporating 1D substrate heat flow governed by thermal effusivity.

        Parameters:
        -----------
        t_delay : np.ndarray
            Probe delay times in seconds (e.g. from -20 ps to 4 ns).
        incident_fluence : float
            Pump pulse energy per unit area in J/m^2.
        use_convolution : bool
            If True and pulse_width_sigma > 0, convolves thermal decay with Gaussian pulse.
            If False or pulse_width_sigma == 0, uses Heaviside step response.

        Returns:
        --------
        delta_T : np.ndarray
            Temperature rise relative to base temperature (K).
        T : np.ndarray
            Absolute temperature T_0 + delta_T (K).
        """
        delta_T_jump = self.pulse_temperature_jump(incident_fluence)
        tau = self.tau_thermal
        sigma = self.pulse_width_sigma
        e_s = self.effusivity_substrate

        if use_convolution and sigma > 0:
            # Analytical convolution of exponential decay H(t)*exp(-t/tau) with Gaussian pulse
            # G(t) = 1/(sqrt(2*pi)*sigma) * exp(-t^2 / (2*sigma^2))
            # Integral: 1/2 * exp((sigma^2 / (2*tau^2)) - (t / tau)) * [1 + erf((t - sigma^2/tau) / (sqrt(2)*sigma))]
            arg_exp = (sigma**2 / (2.0 * tau**2)) - (t_delay / tau)
            arg_erf = (t_delay - (sigma**2 / tau)) / (np.sqrt(2.0) * sigma)

            # Prevent overflow for large negative delay
            delta_T_exp = 0.5 * delta_T_jump * np.exp(np.clip(arg_exp, -100.0, 100.0)) * (1.0 + erf(arg_erf))
            delta_T_exp[t_delay < -5.0 * sigma] = 0.0

            if np.isinf(e_s):
                delta_T = delta_T_exp
            else:
                # With substrate effusivity, h(t) deviates from exp(-t/tau) for t > 0.
                # Because pulse width sigma (1.5 ps) << tau_thermal (600 ps), the convolution
                # over the fast optical cross-correlation matches the smooth erf rise,
                # transitioning into the exact substrate decay kernel h(t).
                t_pos_clipped = np.maximum(0.0, t_delay)
                h_pos = self.thermal_decay_kernel(t_pos_clipped)
                exp_decay_pos = np.exp(-t_pos_clipped / tau)
                ratio = np.where(exp_decay_pos > 1e-30, h_pos / exp_decay_pos, 1.0)
                delta_T = delta_T_exp * ratio
                mask_post = t_delay > 5.0 * sigma
                delta_T[mask_post] = delta_T_jump * h_pos[mask_post]
        else:
            delta_T = np.where(t_delay >= 0.0, delta_T_jump * self.thermal_decay_kernel(t_delay), 0.0)

        T = self.T_0 + delta_T
        return delta_T, T

    def single_pulse_moke_response(
        self,
        t_delay: np.ndarray,
        incident_fluence: float,
        use_convolution: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute instantaneous MOKE signals as a function of probe delay for a single pulse.

        Returns:
        --------
        M : np.ndarray
            Magnetization M(t_d).
        delta_M : np.ndarray
            Kerr signal change Delta_M(t_d) = M(t_d) - M(T_0).
        fractional_delta_M : np.ndarray
            Normalized Kerr signal change: (M(t_d) - M(T_0)) / M(T_0).
        """
        _, T = self.single_pulse_thermal_profile(t_delay, incident_fluence, use_convolution)
        M = self.magnetization(T)
        m_base = self.M_base
        delta_M = M - m_base
        fractional_delta_M = delta_M / (m_base if m_base != 0 else 1.0)
        return M, delta_M, fractional_delta_M

    def periodic_lockin_response(
        self,
        t_delay: np.ndarray,
        incident_fluence: float,
        modulation_type: Literal["square", "sine"] = "square",
        harmonic: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Simulate the periodic steady-state response of the film under modulated pump pulses
        and calculate the lock-in amplifier in-phase (X) and out-of-phase (Y) signals
        at modulation frequency f_mod as a function of delay time t_d.

        Parameters:
        -----------
        t_delay : np.ndarray
            Probe delay times in seconds.
        incident_fluence : float
            Peak incident pump pulse energy per unit area in J/m^2.
        modulation_type : 'square' or 'sine'
            Pump modulation waveform envelope at f_mod.
        harmonic : int
            Lock-in detection harmonic (default 1 = fundamental f_mod).

        Returns:
        --------
        V_in : np.ndarray
            In-phase lock-in signal X(t_d).
        V_out : np.ndarray
            Out-of-phase lock-in signal Y(t_d).
        V_amp : np.ndarray
            Lock-in amplitude R(t_d) = sqrt(X^2 + Y^2).
        """
        n_pulses = self.pulses_per_mod_cycle
        tau_rep = self.tau_rep
        t_mod = self.T_mod
        tau_th = self.tau_thermal
        m_base = self.M_base

        # Calculate pump modulation factor for each pulse k in [0, n_pulses - 1]
        pulse_indices = np.arange(n_pulses)
        t_pulse = pulse_indices * tau_rep

        if modulation_type == "square":
            # 50% duty cycle square wave: ON for first half, OFF for second half
            mod_weights = np.where(pulse_indices < n_pulses // 2, 1.0, 0.0)
        elif modulation_type == "sine":
            # Raised cosine envelope between 0 and 1
            mod_weights = 0.5 * (1.0 + np.cos(2.0 * np.pi * self.f_mod * t_pulse))
        else:
            raise ValueError(f"Unknown modulation_type: {modulation_type}")

        delta_T_jump = self.pulse_temperature_jump(incident_fluence)
        e_s = self.effusivity_substrate

        # Precompute the accumulated background temperature rise before each pulse k:
        if np.isinf(e_s):
            # Infinite substrate: pure exponential decay
            decay_per_pulse = np.exp(-tau_rep / tau_th)
            decay_cycle = np.exp(-t_mod / tau_th)
            cycle_denom = max(1e-15, 1.0 - decay_cycle)
            T_accum = np.zeros(n_pulses)
            for k in range(n_pulses):
                acc = 0.0
                for j in range(1, n_pulses + 1):
                    prev_idx = (k - j) % n_pulses
                    acc += mod_weights[prev_idx] * delta_T_jump * (decay_per_pulse ** j)
                T_accum[k] = acc / cycle_denom
        else:
            # Finite effusivity substrate: sum inter-pulse accumulation across the pulses of one modulation cycle
            j_arr = np.arange(1, n_pulses + 1)
            t_past = j_arr * tau_rep
            h_past = self.thermal_decay_kernel(t_past)
            T_accum = np.zeros(n_pulses)
            for k in range(n_pulses):
                prev_indices = (k - j_arr) % n_pulses
                T_accum[k] = np.sum(mod_weights[prev_indices] * delta_T_jump * h_past)

        # Baseline temperature oscillation at modulation frequency:
        # In real TDTR / TR-MOKE, periodic pump modulation deposits average power
        # that produces a baseline temperature wave at f_mod with thermal phase lag psi:
        psi = np.radians(self.thermal_phase_lag)
        T_mod_baseline = self.accum_ratio * delta_T_jump * (1.0 + np.cos(2.0 * np.pi * self.f_mod * t_pulse - psi))

        t_delay_arr = np.atleast_1d(np.asarray(t_delay, dtype=float))
        omega_ref = 2.0 * np.pi * self.f_mod * harmonic

        # Decay factor of accumulated background over delay t_d:
        if np.isinf(e_s):
            decay_ratio = np.where(t_delay_arr >= 0.0, np.exp(-t_delay_arr / tau_th), 1.0)
        else:
            decay_ratio = np.where(
                t_delay_arr >= 0.0,
                self.thermal_decay_kernel(tau_rep + t_delay_arr) / max(1e-15, float(self.thermal_decay_kernel(tau_rep))),
                1.0,
            )

        M_samples = np.zeros((n_pulses, len(t_delay_arr)), dtype=float)
        for k in range(n_pulses):
            dT_k, _ = self.single_pulse_thermal_profile(
                t_delay_arr, incident_fluence * mod_weights[k], use_convolution=True
            )
            accum_at_td = T_accum[k] * decay_ratio
            T_total = self.T_0 + T_mod_baseline[k] + accum_at_td + dT_k
            M_samples[k, :] = self.magnetization(T_total)

        delta_M_k = M_samples - m_base
        ref_cos = np.cos(omega_ref * t_pulse)
        ref_sin = np.sin(omega_ref * t_pulse)

        V_in = (2.0 / n_pulses) * np.tensordot(ref_cos, delta_M_k, axes=(0, 0))
        V_out = (2.0 / n_pulses) * np.tensordot(ref_sin, delta_M_k, axes=(0, 0))
        V_amp = np.sqrt(V_in**2 + V_out**2)

        if np.isscalar(t_delay):
            return float(V_in[0]), float(V_out[0]), float(V_amp[0])
        return V_in, V_out, V_amp

    def calibrated_lockin_response(
        self,
        t_delay: np.ndarray,
        incident_fluence: float,
        calib_fluence: float = 1.0,
        modulation_type: Literal["square", "sine"] = "square",
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Calculates the lock-in in-phase V_in and out-of-phase V_out signals using the experimental
        calibration protocol where the reference phase phi_0 is set at low fluence (linear regime)
        to make V_out smooth through zero delay (i.e. zero step at t_d = 0).

        Parameters:
        -----------
        t_delay : np.ndarray
            Probe delay times in seconds.
        incident_fluence : float
            Pump pulse energy per unit area in J/m^2.
        calib_fluence : float
            Low reference fluence used to determine reference phase (default 1.0 J/m^2).
        modulation_type : 'square' or 'sine'

        Returns:
        --------
        V_in : np.ndarray
            Calibrated in-phase signal.
        V_out : np.ndarray
            Calibrated out-of-phase signal.
        phi_0 : float
            Calibrated lock-in phase angle in radians.
        """
        # Determine calibration phase from linear reference
        idx_neg = np.argmin(np.abs(t_delay - (-10e-12)))
        idx_pos = np.argmin(np.abs(t_delay - (+20e-12)))

        X_ref, Y_ref, _ = self.periodic_lockin_response(t_delay, calib_fluence, modulation_type=modulation_type)
        dX = X_ref[idx_pos] - X_ref[idx_neg]
        dY = Y_ref[idx_pos] - Y_ref[idx_neg]
        phi_0 = float(np.arctan2(dY, dX))

        # Evaluate at target fluence and rotate by calibrated phase phi_0
        X, Y, _ = self.periodic_lockin_response(t_delay, incident_fluence, modulation_type=modulation_type)
        V_in = X * np.cos(phi_0) + Y * np.sin(phi_0)
        V_out = -X * np.sin(phi_0) + Y * np.cos(phi_0)

        return V_in, V_out, phi_0

    def spatial_quadrature_nodes_and_weights(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculates the Gauss-Legendre quadrature nodes x_n and weights w_n for
        the Gaussian spatial average over normalized beam profile x in [0, 1].
        For concentric Gaussian beams with 1/e^2 radii w_pump and w_probe:
            r = w_probe * sqrt(-ln(x) / 2)
            F(r) = F_peak * x^( (w_probe / w_pump)^2 )
            Weight = dx
        """
        # Gauss-Legendre nodes and weights mapped to [0, 1]
        nodes, weights = np.polynomial.legendre.leggauss(self.n_spatial_nodes)
        x_nodes = 0.5 * (nodes + 1.0)
        x_weights = 0.5 * weights
        return x_nodes, x_weights

    def spatially_averaged_single_pulse_thermal(
        self,
        t_delay: np.ndarray,
        incident_peak_fluence: float,
        use_convolution: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculates probe-weighted spatial average of temperature rise <Delta_T(t_d)>
        and absolute temperature <T(t_d)>:
            <T(t_d)> = int_0^infty T(r, t_d) * I_probe(r) * 2*pi*r dr
        """
        x_nodes, x_weights = self.spatial_quadrature_nodes_and_weights()
        gamma = (self.w_probe / self.w_pump) ** 2

        avg_delta_T = np.zeros_like(t_delay, dtype=float)
        for x, w in zip(x_nodes, x_weights):
            f_local = incident_peak_fluence * (x ** gamma)
            dT_local, _ = self.single_pulse_thermal_profile(t_delay, f_local, use_convolution)
            avg_delta_T += w * dT_local

        avg_T = self.T_0 + avg_delta_T
        return avg_delta_T, avg_T

    def spatially_averaged_moke_response(
        self,
        t_delay: np.ndarray,
        incident_peak_fluence: float,
        use_convolution: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Calculates probe-weighted spatial average of the TR-MOKE response:
            <M(t_d)> = int_0^infty M(T(r, t_d)) * I_probe(r) * 2*pi*r dr
            <Delta_M(t_d)> = <M(t_d)> - M(T_0)
        """
        x_nodes, x_weights = self.spatial_quadrature_nodes_and_weights()
        gamma = (self.w_probe / self.w_pump) ** 2
        m_base = self.M_base

        avg_M = np.zeros_like(t_delay, dtype=float)
        for x, w in zip(x_nodes, x_weights):
            f_local = incident_peak_fluence * (x ** gamma)
            M_local, _, _ = self.single_pulse_moke_response(t_delay, f_local, use_convolution)
            avg_M += w * M_local

        avg_delta_M = avg_M - m_base
        avg_frac_delta_M = avg_delta_M / (m_base if m_base != 0 else 1.0)
        return avg_M, avg_delta_M, avg_frac_delta_M

    def spatially_averaged_periodic_lockin(
        self,
        t_delay: np.ndarray,
        incident_peak_fluence: float,
        modulation_type: Literal["square", "sine"] = "square",
        harmonic: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Probe-weighted spatial average of the raw periodic lock-in response <X(t_d)> and <Y(t_d)>.
        """
        x_nodes, x_weights = self.spatial_quadrature_nodes_and_weights()
        gamma = (self.w_probe / self.w_pump) ** 2

        avg_Vin = np.zeros_like(t_delay, dtype=float)
        avg_Vout = np.zeros_like(t_delay, dtype=float)

        for x, w in zip(x_nodes, x_weights):
            f_local = incident_peak_fluence * (x ** gamma)
            vin, vout, _ = self.periodic_lockin_response(
                t_delay, f_local, modulation_type=modulation_type, harmonic=harmonic
            )
            avg_Vin += w * vin
            avg_Vout += w * vout

        avg_Vamp = np.sqrt(avg_Vin**2 + avg_Vout**2)
        return avg_Vin, avg_Vout, avg_Vamp

    def spatially_averaged_calibrated_lockin(
        self,
        t_delay: np.ndarray,
        incident_peak_fluence: float,
        calib_fluence: float = 1.0,
        modulation_type: Literal["square", "sine"] = "square",
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """
        Probe-weighted spatial average of lock-in signals V_in and V_out under experimental
        calibration, where reference phase phi_0 is calibrated at low fluence (calib_fluence)
        to make spatially-averaged V_out smooth across delay zero.
        """
        idx_neg = np.argmin(np.abs(t_delay - (-10e-12)))
        idx_pos = np.argmin(np.abs(t_delay - (+20e-12)))

        # Calibrate phase at low fluence using spatially-averaged signal
        X_ref, Y_ref, _ = self.spatially_averaged_periodic_lockin(
            t_delay, calib_fluence, modulation_type=modulation_type
        )
        dX = X_ref[idx_pos] - X_ref[idx_neg]
        dY = Y_ref[idx_pos] - Y_ref[idx_neg]
        phi_0 = float(np.arctan2(dY, dX))

        # Rotate spatially-averaged signal at target fluence
        X, Y, _ = self.spatially_averaged_periodic_lockin(
            t_delay, incident_peak_fluence, modulation_type=modulation_type
        )
        V_in = X * np.cos(phi_0) + Y * np.sin(phi_0)
        V_out = -X * np.sin(phi_0) + Y * np.cos(phi_0)

        return V_in, V_out, phi_0

    def summary_dict(self) -> dict:
        """Return a dictionary of all key physical parameters and derived quantities."""
        e_s = self.effusivity_substrate
        sub_eff_str = f"{e_s:.1f} J/(m^2*K*s^0.5)" if not np.isinf(e_s) else "Infinite"
        sub_k_str = f"{self.substrate_k:.1f} W/(m*K)" if self.substrate_k is not None and not np.isinf(self.substrate_k) else "Infinite"
        sub_Cv_str = f"{self.substrate_Cv / 1e6:.2f} MJ/(m^3*K)" if self.substrate_Cv is not None and not np.isinf(self.substrate_Cv) else "Infinite"

        return {
            "Film thickness d": f"{self.d_film * 1e9:.1f} nm",
            "Interface conductance G": f"{self.G_interface / 1e6:.1f} MW/(m^2*K)",
            "Volumetric heat capacity C_v": f"{self.C_v / 1e6:.2f} J/(cm^3*K)",
            "Areal heat capacity C_film": f"{self.C_film * 1e3:.2f} mJ/(m^2*K)",
            "Thermal decay time tau_th": f"{self.tau_thermal * 1e12:.1f} ps ({self.tau_thermal * 1e9:.3f} ns)",
            "Substrate thermal conductivity k_sub": sub_k_str,
            "Substrate heat capacity C_v,sub": sub_Cv_str,
            "Substrate thermal effusivity e_s": sub_eff_str,
            "Base temperature T_0": f"{self.T_0:.1f} K",
            "Curie temperature T_c": f"{self.T_c:.1f} K",
            "Delta T to reach Curie (T_c - T_0)": f"{self.delta_T_curie:.1f} K",
            "Magnetization exponent": f"{self.mag_exponent:.2f}",
            "Magnetization model": self.mag_model,
            "Pump absorptance": f"{self.absorptance * 100:.1f} %",
            "Critical absorbed fluence": f"{self.critical_absorbed_fluence:.3f} J/m^2 ({self.critical_absorbed_fluence * 0.1:.4f} mJ/cm^2)",
            "Critical incident fluence": f"{self.critical_incident_fluence:.3f} J/m^2 ({self.critical_incident_fluence * 0.1:.4f} mJ/cm^2)",
            "Laser repetition rate f_rep": f"{self.f_rep / 1e6:.1f} MHz (pulse interval {self.tau_rep * 1e9:.1f} ns)",
            "Pump modulation frequency f_mod": f"{self.f_mod / 1e6:.1f} MHz (period {self.T_mod * 1e9:.1f} ns)",
            "Pulses per modulation cycle": self.pulses_per_mod_cycle,
            "Pump 1/e^2 radius w_pump": f"{self.w_pump * 1e6:.1f} um",
            "Probe 1/e^2 radius w_probe": f"{self.w_probe * 1e6:.1f} um",
        }
