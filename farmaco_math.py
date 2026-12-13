# =====================================================================
# farmaco_math.py — Motor Matemático PK (37 modelos IV) y PD/Isobolas (113 métodos)
# Retrocompatible con TIVA Flow Flutter (Google Play Store) + Propofol y Sevoflurano
# =====================================================================
from typing import List, Dict, Any, Tuple, Union
import numpy as np
from scipy.optimize import root_scalar

# =====================================================================
# CELDA 5: ECUACIONES BASE DE FARMACODINAMIA (PD) Y SINERGIA
# =====================================================================
from typing import Union
import numpy as np
from scipy.optimize import root_scalar


class FarmacoMatematica:
    """Clase con métodos puramente matemáticos. Cero dependencias de la Interfaz."""

    @staticmethod
    def hill(c: Union[float, np.ndarray], c50: float, gamma: float, e0: float = 0.0, emax: float = 100.0) -> Union[float, np.ndarray]:
        c_safe = np.clip(c, 0.0, None) if isinstance(c, np.ndarray) else max(0.0, c)
        return e0 + (emax - e0) * (c_safe**gamma) / (c50**gamma + c_safe**gamma)

    @staticmethod
    def greco_prob(cs: Union[float, np.ndarray], cr: Union[float, np.ndarray], ec_s: float, ec_r: float, alpha: float, n: float, invert: bool = False, as_percent: bool = True) -> Union[float, np.ndarray]:
        u = (cs / ec_s) + (cr / ec_r) + alpha * (cs / ec_s) * (cr / ec_r)
        p = (u**n) / (u**n + 1.0)
        if invert:
            p = 1.0 - p
        return p * 100.0 if as_percent else p

    @staticmethod
    def greco_iso_cs(cr: Union[float, np.ndarray], ec_s: float, ec_r: float, alpha: float, n: float, target_prob: float, invert: bool = False) -> Union[float, np.ndarray]:
        p = 1.0 - target_prob if invert else target_prob
        if p <= 0 or p >= 1:
            return np.full_like(cr, np.nan) if isinstance(cr, np.ndarray) else np.nan
        k = (p / (1.0 - p))**(1.0 / n)
        den = 1.0 + alpha * (cr / ec_r)
        cs = ec_s * (k - cr / ec_r) / den
        if isinstance(cs, np.ndarray):
            cs[cs < 0] = np.nan
            cs[den == 0] = np.nan
        else:
            if cs < 0 or den == 0:
                return np.nan
        return cs

    @staticmethod
    def manyam_prob(cs: Union[float, np.ndarray], cr: Union[float, np.ndarray], b0: float, b1: float, b2: float, b3: float, as_percent: bool = True) -> Union[float, np.ndarray]:
        x = np.clip(b0 - b1 * cs - b2 * cr - b3 * cs * cr, -50.0, 50.0)
        p = 1.0 / (1.0 + np.exp(x))
        return p * 100.0 if as_percent else p

    @staticmethod
    def manyam_iso_cs(cr: Union[float, np.ndarray], b0: float, b1: float, b2: float, b3: float, target_prob: float) -> Union[float, np.ndarray]:
        if target_prob <= 0 or target_prob >= 1:
            return np.full_like(cr, np.nan) if isinstance(cr, np.ndarray) else np.nan
        logit_term = np.log((1.0 - target_prob) / target_prob)
        den = b1 + b3 * cr
        cs = (b0 - b2 * cr - logit_term) / den
        if isinstance(cs, np.ndarray):
            cs[cs < 0] = np.nan
            cs[den == 0] = np.nan
        else:
            if cs < 0 or den == 0:
                return np.nan
        return cs

    @staticmethod
    def vereecke_prob(cs: Union[float, np.ndarray], cr: Union[float, np.ndarray], c50_s: float, c50_f: float, gamma_o: float, gamma: float, as_percent: bool = True) -> Union[float, np.ndarray]:
        u = (cs / c50_s) * (1.0 + (cr / c50_f)**gamma_o)
        p = (u**gamma) / (1.0 + u**gamma)
        return p * 100.0 if as_percent else p

    @staticmethod
    def vereecke_iso_cs(cr: Union[float, np.ndarray], c50_s: float, c50_f: float, gamma_o: float, gamma: float, target_prob: float) -> Union[float, np.ndarray]:
        if target_prob <= 0 or target_prob >= 1:
            return np.full_like(cr, np.nan) if isinstance(cr, np.ndarray) else np.nan
        u_req = (target_prob / (1.0 - target_prob))**(1.0 / gamma)
        return u_req * c50_s / (1.0 + (cr / c50_f)**gamma_o)

    @staticmethod
    def wang_2026_triple_prob(
        c_prop: Union[float, np.ndarray],
        c_fent: Union[float, np.ndarray],
        c_sevo: Union[float, np.ndarray],
        as_percent: bool = True
    ) -> Union[float, np.ndarray]:
        """Modelo NLMAZ triple completo (Wang et al., J Formos Med Assoc 2026, Eqs. 6, 9, 10; Tabla 2 p. 4).
        Probabilidad de no-reactividad (ΔANI < 20%) a inserción de LMA para Propofol (ug/ml), Fentanilo (ng/ml) y Sevoflurano (%).
        Nota: usa β_U,fs = -1.41 (Tabla 2 p. 4, verificado contra Fig. 2C p. 5; corrige typo '-1.14' del texto p. 3).
        """
        cp = np.clip(np.asarray(c_prop, dtype=float), 0.0, None)
        cf = np.clip(np.asarray(c_fent, dtype=float), 0.0, None)
        cs = np.clip(np.asarray(c_sevo, dtype=float), 0.0, None)
        is_scalar = (
            np.ndim(c_prop) == 0 and np.ndim(c_fent) == 0 and np.ndim(c_sevo) == 0
        )

        up = cp / 9.77
        uf = cf / 2.58
        us = cs / 4.29
        u = up + uf + us
        u_safe = np.where(u > 0.0, u, 1.0)
        x = up / u_safe
        y = uf / u_safe
        z = us / u_safe

        n = (
            1.98 * x + 1.98 * y + 1.76 * z
            + 1.44 * x * y + 1.79 * x * z + 1.94 * y * z
            + 0.20 * x * y * (x - y) + 0.17 * x * z * (x - z) + 1.91 * y * z * (y - z)
            + 9.57 * x * y * z
        )
        logU50 = (1.0 - x) * (1.0 - y) * (1.0 - z) * (
            -0.06 * x - 1.35 * y - 0.21 * z
            - 0.78 * x * y - 1.35 * x * z - 1.41 * y * z
            - 0.59 * x * y * (x - y) - 1.04 * x * z * (x - z) - 1.73 * y * z * (y - z)
            - 1.34 * x * y * z
        )
        U50 = 10.0 ** logU50
        ratio = np.where(u > 0.0, u / np.maximum(U50, 1e-12), 0.0)
        rn = np.where(u > 0.0, np.power(ratio, np.maximum(n, 0.05)), 0.0)
        p = np.where(u > 0.0, rn / (1.0 + rn), 0.0)
        out = p * 100.0 if as_percent else p
        return float(out) if is_scalar else out

    @staticmethod
    def wang_2026_prob(cm: Union[float, np.ndarray], cf: Union[float, np.ndarray], c50_m: float, as_percent: bool = True) -> Union[float, np.ndarray]:
        """Evaluación par exacta derivada del modelo NLMAZ completo de Wang 2026 (c50_m=9.77 -> Propofol+Fentanilo; c50_m=4.29 -> Sevoflurano+Fentanilo)."""
        if abs(float(c50_m) - 4.29) < 0.5:
            return FarmacoMatematica.wang_2026_triple_prob(0.0, cf, cm, as_percent=as_percent)
        return FarmacoMatematica.wang_2026_triple_prob(cm, cf, 0.0, as_percent=as_percent)

    @staticmethod
    def wang_2026_iso_cm(cf: Union[float, np.ndarray], c50_m: float, target_prob: float) -> Union[float, np.ndarray]:
        if target_prob <= 0 or target_prob >= 1:
            return np.full_like(cf, np.nan, dtype=float) if isinstance(cf, np.ndarray) else np.nan

        hi_bound = 120.0 if abs(float(c50_m) - 4.29) >= 0.5 else 30.0

        def _solve_scalar(val: float) -> float:
            val_s = max(0.0, float(val))
            f0 = float(FarmacoMatematica.wang_2026_prob(0.0, val_s, c50_m, False) - target_prob)
            if f0 >= 0.0:
                return 0.0
            f_hi = float(FarmacoMatematica.wang_2026_prob(hi_bound, val_s, c50_m, False) - target_prob)
            if f_hi <= 0.0:
                return np.nan
            try:
                return root_scalar(
                    lambda cm: float(FarmacoMatematica.wang_2026_prob(cm, val_s, c50_m, False) - target_prob),
                    bracket=[0.0, hi_bound],
                    method='brentq'
                ).root
            except Exception:
                return np.nan

        if isinstance(cf, np.ndarray):
            return np.array([_solve_scalar(v) for v in cf.ravel()], dtype=float).reshape(cf.shape)
        return _solve_scalar(cf)

    @staticmethod
    def wang_2026_triple_iso_cprop(c_fent: Union[float, np.ndarray], c_sevo: Union[float, np.ndarray], target_prob: float) -> Union[float, np.ndarray]:
        """Resuelve Ce Propofol requerido dada (Ce Fentanilo, etSEV %) para alcanzar target_prob en Wang 2026 triple."""
        if target_prob <= 0 or target_prob >= 1:
            return np.full_like(c_fent, np.nan, dtype=float) if isinstance(c_fent, np.ndarray) else np.nan

        cf_arr, cs_arr = np.broadcast_arrays(np.asarray(c_fent, dtype=float), np.asarray(c_sevo, dtype=float))
        is_scalar = (np.ndim(c_fent) == 0 and np.ndim(c_sevo) == 0)

        def _solve_one(vf: float, vs: float) -> float:
            vf_s, vs_s = max(0.0, float(vf)), max(0.0, float(vs))
            f0 = FarmacoMatematica.wang_2026_triple_prob(0.0, vf_s, vs_s, False) - target_prob
            if f0 >= 0.0:
                return 0.0
            f_hi = FarmacoMatematica.wang_2026_triple_prob(120.0, vf_s, vs_s, False) - target_prob
            if f_hi <= 0.0:
                return np.nan
            try:
                return root_scalar(
                    lambda cp: FarmacoMatematica.wang_2026_triple_prob(cp, vf_s, vs_s, False) - target_prob,
                    bracket=[0.0, 120.0],
                    method='brentq'
                ).root
            except Exception:
                return np.nan

        res = np.array([_solve_one(vf, vs) for vf, vs in zip(cf_arr.ravel(), cs_arr.ravel())], dtype=float).reshape(cf_arr.shape)
        return float(res) if is_scalar else res

    @staticmethod
    def wang_2026_triple_iso_csevo(c_prop: Union[float, np.ndarray], c_fent: Union[float, np.ndarray], target_prob: float) -> Union[float, np.ndarray]:
        """Resuelve etSEV (%) requerido dada (Ce Propofol, Ce Fentanilo) para trazar los isoplanos 3D (Fig. 1 Wang 2026)."""
        if target_prob <= 0 or target_prob >= 1:
            return np.full_like(c_prop, np.nan, dtype=float) if isinstance(c_prop, np.ndarray) else np.nan

        cp_arr, cf_arr = np.broadcast_arrays(np.asarray(c_prop, dtype=float), np.asarray(c_fent, dtype=float))
        is_scalar = (np.ndim(c_prop) == 0 and np.ndim(c_fent) == 0)

        def _solve_one(vp: float, vf: float) -> float:
            vp_s, vf_s = max(0.0, float(vp)), max(0.0, float(vf))
            f0 = FarmacoMatematica.wang_2026_triple_prob(vp_s, vf_s, 0.0, False) - target_prob
            if f0 >= 0.0:
                return np.nan
            f_hi = FarmacoMatematica.wang_2026_triple_prob(vp_s, vf_s, 15.0, False) - target_prob
            if f_hi <= 0.0:
                return np.nan
            try:
                return root_scalar(
                    lambda cs: FarmacoMatematica.wang_2026_triple_prob(vp_s, vf_s, cs, False) - target_prob,
                    bracket=[0.0, 15.0],
                    method='brentq'
                ).root
            except Exception:
                return np.nan

        res = np.array([_solve_one(vp, vf) for vp, vf in zip(cp_arr.ravel(), cf_arr.ravel())], dtype=float).reshape(cp_arr.shape)
        return float(res) if is_scalar else res

    @staticmethod
    def hannivoort_2016_ptol(
        c_sevo: Union[float, np.ndarray],
        c_prop: Union[float, np.ndarray],
        c_remi: Union[float, np.ndarray],
        as_percent: bool = True
    ) -> Union[float, np.ndarray]:
        """Modelo triple Greco reducido (Hannivoort et al., BJA 2016; 116(5):624-631, Tabla 1 p. 626, Eqs. 1 y 8).
        Probabilidad de tolerancia a la laringoscopia (PTOL) para Sevoflurano (%), Propofol (ug/ml) y Remifentanilo (ng/ml).
        Ce50_SEVO=2.59%, Ce50_PROP=7.58 ug/ml, Ce50_REMI=1.36 ng/ml, gamma=5.22, gamma_o=1.
        """
        cs = np.clip(np.asarray(c_sevo, dtype=float), 0.0, None)
        cp = np.clip(np.asarray(c_prop, dtype=float), 0.0, None)
        cr = np.clip(np.asarray(c_remi, dtype=float), 0.0, None)
        is_scalar = (np.ndim(c_sevo) == 0 and np.ndim(c_prop) == 0 and np.ndim(c_remi) == 0)

        u = (cs / 2.59 + cp / 7.58) * (1.0 + cr / 1.36)
        ug = np.power(u, 5.22)
        p = ug / (1.0 + ug)
        out = p * 100.0 if as_percent else p
        return float(out) if is_scalar else out

    @staticmethod
    def hannivoort_2016_nsri(
        c_sevo: Union[float, np.ndarray],
        c_prop: Union[float, np.ndarray],
        c_remi: Union[float, np.ndarray]
    ) -> Union[float, np.ndarray]:
        """Noxious Stimulation Response Index (NSRI, 0-100; Hannivoort et al., BJA 2016, Eq. 7 p. 627, s=0.63093).
        Equivalente exacto: NSRI = 100 / (1 + (PTOL/(1-PTOL))^s) = 100 / (1 + U^(5.22 * 0.63093)).
        """
        cs = np.clip(np.asarray(c_sevo, dtype=float), 0.0, None)
        cp = np.clip(np.asarray(c_prop, dtype=float), 0.0, None)
        cr = np.clip(np.asarray(c_remi, dtype=float), 0.0, None)
        is_scalar = (np.ndim(c_sevo) == 0 and np.ndim(c_prop) == 0 and np.ndim(c_remi) == 0)

        u = (cs / 2.59 + cp / 7.58) * (1.0 + cr / 1.36)
        out = 100.0 / (1.0 + np.power(u, 5.22 * 0.63093))
        return float(out) if is_scalar else out

    @staticmethod
    def hannivoort_2016_iso_cprop(
        c_sevo: Union[float, np.ndarray],
        c_remi: Union[float, np.ndarray],
        target_ptol: float
    ) -> Union[float, np.ndarray]:
        """Resuelve analíticamente Ce Propofol (ug/ml) para alcanzar target_ptol (0-1) dados etSEV (%) y Ce Remi (ng/ml)."""
        if target_ptol <= 0.0 or target_ptol >= 1.0:
            return np.full_like(c_remi, np.nan, dtype=float) if isinstance(c_remi, np.ndarray) else np.nan
        cs = np.clip(np.asarray(c_sevo, dtype=float), 0.0, None)
        cr = np.clip(np.asarray(c_remi, dtype=float), 0.0, None)
        is_scalar = (np.ndim(c_sevo) == 0 and np.ndim(c_remi) == 0)

        u_req = (target_ptol / (1.0 - target_ptol)) ** (1.0 / 5.22)
        cp = 7.58 * (u_req / (1.0 + cr / 1.36) - cs / 2.59)
        cp = np.where(cp < 0.0, np.nan, cp)
        return float(cp) if is_scalar else cp

    @staticmethod
    def hannivoort_2016_iso_csevo(
        c_prop: Union[float, np.ndarray],
        c_remi: Union[float, np.ndarray],
        target_ptol: float
    ) -> Union[float, np.ndarray]:
        """Resuelve analíticamente etSEV (%) para alcanzar target_ptol (0-1) dados Ce Propofol (ug/ml) y Ce Remi (ng/ml)."""
        if target_ptol <= 0.0 or target_ptol >= 1.0:
            return np.full_like(c_remi, np.nan, dtype=float) if isinstance(c_remi, np.ndarray) else np.nan
        cp = np.clip(np.asarray(c_prop, dtype=float), 0.0, None)
        cr = np.clip(np.asarray(c_remi, dtype=float), 0.0, None)
        is_scalar = (np.ndim(c_prop) == 0 and np.ndim(c_remi) == 0)

        u_req = (target_ptol / (1.0 - target_ptol)) ** (1.0 / 5.22)
        cs = 2.59 * (u_req / (1.0 + cr / 1.36) - cp / 7.58)
        cs = np.where(cs < 0.0, np.nan, cs)
        return float(cs) if is_scalar else cs

    @staticmethod
    def bouillon_2004_prob(c_prop: Union[float, np.ndarray], c_remi: Union[float, np.ndarray], efecto: str = 'Laringoscopia', as_percent: bool = True) -> Union[float, np.ndarray]:
        c50_remi, c50_prop, gamma_remi, gamma_prop = 1.07, 8.04, 0.97, 5.1
        i_pre = 0.60 if efecto == 'LOC' else 1.05
        c_prop_safe = np.clip(c_prop, 1e-6, None) if isinstance(c_prop, np.ndarray) else max(1e-6, c_prop)
        c_remi_safe = np.clip(c_remi, 1e-6, None) if isinstance(c_remi, np.ndarray) else max(1e-6, c_remi)
        num_remi = c_remi_safe ** gamma_remi
        den_remi = num_remi + (c50_remi * i_pre) ** gamma_remi
        i_post = i_pre * (1.0 - (num_remi / den_remi))
        c50_efectiva = c50_prop * i_post
        num_prop = c_prop_safe ** gamma_prop
        p_no_respuesta = num_prop / (num_prop + (c50_efectiva ** gamma_prop))
        return p_no_respuesta * 100.0 if as_percent else p_no_respuesta

    @staticmethod
    def bouillon_2004_iso_cprop(c_remi: Union[float, np.ndarray], target_prob: float, efecto: str = 'Laringoscopia') -> Union[float, np.ndarray]:
        if target_prob <= 0 or target_prob >= 1:
            return np.full_like(c_remi, np.nan) if isinstance(c_remi, np.ndarray) else np.nan
        c50_remi, c50_prop, gamma_remi, gamma_prop = 1.07, 8.04, 0.97, 5.1
        i_pre = 0.60 if efecto == 'LOC' else 1.05
        c_remi_safe = np.clip(c_remi, 1e-6, None) if isinstance(c_remi, np.ndarray) else max(1e-6, c_remi)
        num_remi = c_remi_safe ** gamma_remi
        den_remi = num_remi + (c50_remi * i_pre) ** gamma_remi
        i_post = i_pre * (1.0 - (num_remi / den_remi))
        term = (target_prob / (1.0 - target_prob)) ** (1.0 / gamma_prop)
        return (c50_prop * i_post) * term

    @staticmethod
    def bouillon_2004_bis(c_prop: Union[float, np.ndarray], c_remi: Union[float, np.ndarray], e0: float = 97.4, emax: float = 97.4, c50_prop: float = 4.47, c50_remi: float = 19.3, gamma: float = 1.43) -> Union[float, np.ndarray]:
        c_prop_safe = np.clip(c_prop, 0.0, None) if isinstance(c_prop, np.ndarray) else max(0.0, c_prop)
        c_remi_safe = np.clip(c_remi, 0.0, None) if isinstance(c_remi, np.ndarray) else max(0.0, c_remi)
        u = (c_prop_safe / c50_prop) + (c_remi_safe / c50_remi)
        return e0 - emax * ((u ** gamma) / (1.0 + (u ** gamma)))

    @staticmethod
    def bouillon_2004_bis_iso_cprop(c_remi: Union[float, np.ndarray], target_bis: float, e0: float = 97.4, emax: float = 97.4, c50_prop: float = 4.47, c50_remi: float = 19.3, gamma: float = 1.43) -> Union[float, np.ndarray]:
        if target_bis <= (e0 - emax) or target_bis >= e0:
            return np.full_like(c_remi, np.nan) if isinstance(c_remi, np.ndarray) else np.nan
        effect_ratio = (e0 - target_bis) / emax
        u_req = (effect_ratio / (1.0 - effect_ratio)) ** (1.0 / gamma)
        c_remi_safe = np.clip(c_remi, 0.0, None) if isinstance(c_remi, np.ndarray) else max(0.0, c_remi)
        c_prop = c50_prop * (u_req - (c_remi_safe / c50_remi))
        if isinstance(c_prop, np.ndarray):
            c_prop[c_prop < 0] = np.nan
        else:
            if c_prop < 0:
                return np.nan
        return c_prop

    @staticmethod
    def jeleazcov_2008_iso_opioide_opioide(c_principal: Union[float, np.ndarray], target_bis: float, farmaco_principal: str) -> Union[float, np.ndarray]:
        """Resuelve Ce del co-opioide (Remifentanilo si principal=Fentanilo, o Fentanilo si principal=Remifentanilo) para target_bis en Jeleazcov 2008 (Propofol=0)."""
        if target_bis <= 9.8 or target_bis >= 94.0:
            return np.full_like(c_principal, np.nan, dtype=float) if isinstance(c_principal, np.ndarray) else np.nan

        ec50_princ = 7.8 if farmaco_principal == 'Fentanilo' else 19.6
        ec50_co = 19.6 if farmaco_principal == 'Fentanilo' else 7.8
        e_ratio = (94.0 - target_bis) / (target_bis - 9.8)
        c_eff_req = e_ratio ** (1.0 / 1.27)

        c_p = np.clip(c_principal, 0.0, None) if isinstance(c_principal, np.ndarray) else max(0.0, float(c_principal))
        c_co = ec50_co * (c_eff_req - (c_p / ec50_princ))

        if isinstance(c_co, np.ndarray):
            c_co = np.asarray(c_co, dtype=float)
            c_co[c_co < 0] = np.nan
            return c_co
        return np.nan if c_co < 0 else float(c_co)

    @staticmethod
    def kazama_1998_prob(c_prop: Union[float, np.ndarray], c_fent: Union[float, np.ndarray], efecto: str, as_percent: bool = True) -> Union[float, np.ndarray]:
        params = {
            'Disminución PAS 15%': (3.6, 9.7, 1.5, 1.5),
            'Disminución PAS 30%': (8.1, 20.5, 3.1, 1.6),
            'Disminución PAS 40%': (17.7, 195.1, 41.5, 8.5),
            'Disminución FC 15%': (14.4, 3.5, 1.65, 3.3),
            'Disminución FC 30%': (20.5, 6.7, 1.2, 4.6),
            'Respuesta Somática': (13.8, 9.7, 6.8, 2.63),
            'Supresión Aumento PAS 15%': (27.7, 5.3, 3.7, 1.7)
        }
        if efecto not in params:
            return np.full_like(c_prop, np.nan) if isinstance(c_prop, np.ndarray) else np.nan
        ec_s, ec_r, alpha, n = params[efecto]
        return FarmacoMatematica.greco_prob(c_prop, c_fent, ec_s, ec_r, alpha, n, invert=False, as_percent=as_percent)

    @staticmethod
    def kazama_1998_iso_cprop(c_fent: Union[float, np.ndarray], target_prob: float, efecto: str) -> Union[float, np.ndarray]:
        params = {
            'Disminución PAS 15%': (3.6, 9.7, 1.5, 1.5),
            'Disminución PAS 30%': (8.1, 20.5, 3.1, 1.6),
            'Disminución PAS 40%': (17.7, 195.1, 41.5, 8.5),
            'Disminución FC 15%': (14.4, 3.5, 1.65, 3.3),
            'Disminución FC 30%': (20.5, 6.7, 1.2, 4.6),
            'Respuesta Somática': (13.8, 9.7, 6.8, 2.63),
            'Supresión Aumento PAS 15%': (27.7, 5.3, 3.7, 1.7)
        }
        if efecto not in params or target_prob <= 0 or target_prob >= 1:
            return np.full_like(c_fent, np.nan) if isinstance(c_fent, np.ndarray) else np.nan
        ec_s, ec_r, alpha, n = params[efecto]
        return FarmacoMatematica.greco_iso_cs(c_fent, ec_s, ec_r, alpha, n, target_prob, invert=False)

    @staticmethod
    def katoh_prob(c_sevo: Union[float, np.ndarray], c_fent: Union[float, np.ndarray], efecto: str, as_percent: bool = True) -> Union[float, np.ndarray]:
        if efecto == 'LOC 1998': base_50, base_95, c50_fent, gamma_fent, max_red = 0.62, 0.71, 7.3, 1.2, 1.0
        elif efecto == 'Somática 1998': base_50, base_95, c50_fent, gamma_fent, max_red = 1.84, 2.21, 1.8, 1.0, 0.80
        elif efecto == 'Somática 1999': base_50, base_95, c50_fent, gamma_fent, max_red = 1.85, 2.28, 1.8, 1.0, 0.80
        elif efecto == 'Simpática 1999': base_50, base_95, c50_fent, gamma_fent, max_red = 4.15, 6.26, 0.78, 1.5, 0.95
        else: return np.full_like(c_sevo, np.nan) if isinstance(c_sevo, np.ndarray) else np.nan
        fr = (max_red * c_fent**gamma_fent) / (c50_fent**gamma_fent + c_fent**gamma_fent)
        u50 = np.clip(base_50 * (1.0 - fr), 1e-5, None) if isinstance(base_50 * (1.0 - fr), np.ndarray) else max(1e-5, base_50 * (1.0 - fr))
        ratio = np.clip((base_95 * (1.0 - fr)) / u50, 1.01, None) if isinstance((base_95 * (1.0 - fr)) / u50, np.ndarray) else max(1.01, (base_95 * (1.0 - fr)) / u50)
        gamma = np.log(19.0) / np.log(ratio)
        p = (c_sevo**gamma) / (c_sevo**gamma + u50**gamma)
        return p * 100.0 if as_percent else p

    @staticmethod
    def katoh_iso_csevo(c_fent: Union[float, np.ndarray], target_prob: float, efecto: str) -> Union[float, np.ndarray]:
        if target_prob <= 0 or target_prob >= 1:
            return np.full_like(c_fent, np.nan) if isinstance(c_fent, np.ndarray) else np.nan
        if efecto == 'LOC 1998': base_50, base_95, c50_fent, gamma_fent, max_red = 0.62, 0.71, 7.3, 1.2, 1.0
        elif efecto == 'Somática 1998': base_50, base_95, c50_fent, gamma_fent, max_red = 1.84, 2.21, 1.8, 1.0, 0.80
        elif efecto == 'Somática 1999': base_50, base_95, c50_fent, gamma_fent, max_red = 1.85, 2.28, 1.8, 1.0, 0.80
        elif efecto == 'Simpática 1999': base_50, base_95, c50_fent, gamma_fent, max_red = 4.15, 6.26, 0.78, 1.5, 0.95
        else: return np.full_like(c_fent, np.nan) if isinstance(c_fent, np.ndarray) else np.nan
        fr = (max_red * c_fent**gamma_fent) / (c50_fent**gamma_fent + c_fent**gamma_fent)
        u50 = np.clip(base_50 * (1.0 - fr), 1e-5, None) if isinstance(base_50 * (1.0 - fr), np.ndarray) else max(1e-5, base_50 * (1.0 - fr))
        ratio = np.clip((base_95 * (1.0 - fr)) / u50, 1.01, None) if isinstance((base_95 * (1.0 - fr)) / u50, np.ndarray) else max(1.01, (base_95 * (1.0 - fr)) / u50)
        k = (target_prob / (1.0 - target_prob))**(1.0 / (np.log(19.0) / np.log(ratio)))
        return u50 * k

    @staticmethod
    def estimar_bis_global(etsev: float, ce_remi: float) -> float:
        return 100.0 / (((etsev / 2.37) + (ce_remi / 38.02) + 0.52 * (etsev / 2.37) * (ce_remi / 38.02))**1.12 + 1.0)

    @staticmethod
    def estimar_heyse_completo(etsev: Union[float, np.ndarray], ce_remi: Union[float, np.ndarray]) -> dict:
        def calc_efecto(ce_s, ce_r, e0, c50_s, c50_r, gamma):
            ce_s_safe = np.clip(ce_s, 0.0, None) if isinstance(ce_s, np.ndarray) else max(0.0, ce_s)
            ce_r_safe = np.clip(ce_r, 0.0, None) if isinstance(ce_r, np.ndarray) else max(0.0, ce_r)
            u = (ce_s_safe / c50_s) + (ce_r_safe / c50_r)
            return e0 - e0 * ((u**gamma) / (1.0 + u**gamma))

        return {
            'BIS_pre': calc_efecto(etsev, ce_remi, 89.5, 1.99, 27.3, 1.88),
            'BIS_post': calc_efecto(etsev, ce_remi, 89.5, 2.29, 27.3, 1.88),
            'SE_pre': calc_efecto(etsev, ce_remi, 97.1, 1.82, 16.2, 1.87),
            'SE_post': calc_efecto(etsev, ce_remi, 97.1, 2.13, 16.2, 1.87),
            'RE_pre': calc_efecto(etsev, ce_remi, 103.0, 1.88, 18.2, 2.08),
            'RE_post': calc_efecto(etsev, ce_remi, 103.0, 2.24, 18.2, 2.08)
        }

    @staticmethod
    def ketamina_pd(c: Union[float, np.ndarray], efecto: str) -> Union[float, np.ndarray]:
        if efecto == 'Analgesia Nociception Index (ANI) (Navarrete 2025)':
            return FarmacoMatematica.hill(c, 188.0, 12.5, 31.4, 100.0)
        elif efecto == 'Frecuencia Mediana EEG (Schüttler 1987)':
            return FarmacoMatematica.hill(c, 2000.0, 3.8, 8.7, 1.1)
        elif efecto == 'Presión Arterial Sistólica (Abuhelwa 2022)':
            return FarmacoMatematica.hill(c, 468.0, 2.04, 97.1, 148.7)
        elif efecto == 'Frecuencia Cardíaca (Abuhelwa 2022)':
            return FarmacoMatematica.hill(c, 7580.0, 1.0, 72.7, 220.0)
        elif efecto == 'Intensidad Disociativa (Olofsen 2022)':
            return FarmacoMatematica.hill(c, 242.48, 5.33, 0.0, 100.0)
        elif efecto == 'Factor de Tolerancia al Estimulo Mecanico (Olofsen 2022)':
            c_safe = np.clip(c, 0.0, None) if isinstance(c, np.ndarray) else max(0.0, c)
            return 1.0 + (c_safe / 242.48)**1.31
        elif efecto == 'Intensidad Disociativa (Kamp 2021)':
            return FarmacoMatematica.hill(c, 190.4, 4.59, 0.0, 100.0)
        elif efecto == 'Factor de Tolerancia al Estimulo Mecanico (Kamp 2021)':
            c_safe = np.clip(c, 0.0, None) if isinstance(c, np.ndarray) else max(0.0, c)
            return 1.0 + (c_safe / 190.4)**4.59
        return np.full_like(c, np.nan) if isinstance(c, np.ndarray) else np.nan

    @staticmethod
    def heyse_2014_prob(c_sevo: Union[float, np.ndarray], c_remi: Union[float, np.ndarray], e0: float, c50_sevo: float, c50_remi: float, gamma: float) -> Union[float, np.ndarray]:
        u = (c_sevo / c50_sevo) + (c_remi / c50_remi)
        return e0 - e0 * ((u**gamma) / (1.0 + u**gamma))

    @staticmethod
    def heyse_2014_iso_csevo(c_remi: Union[float, np.ndarray], target_effect: float, e0: float, c50_sevo: float, c50_remi: float, gamma: float) -> Union[float, np.ndarray]:
        if target_effect <= 0 or target_effect >= e0:
            return np.full_like(c_remi, np.nan) if isinstance(c_remi, np.ndarray) else np.nan
        u_req = ((e0 - target_effect) / target_effect) ** (1.0 / gamma)
        c_sevo = c50_sevo * (u_req - (c_remi / c50_remi))
        if isinstance(c_sevo, np.ndarray):
            c_sevo[c_sevo < 0] = np.nan
        else:
            if c_sevo < 0:
                return np.nan
        return c_sevo

    @staticmethod
    def jonkman_remi_principal_prob(ce_ket: Union[float, np.ndarray], ce_remi: Union[float, np.ndarray], as_percent: bool = True) -> Union[float, np.ndarray]:
        ce_remi_safe = np.clip(ce_remi, 0.0, None) if isinstance(ce_remi, np.ndarray) else max(0.0, ce_remi)
        ce_ket_safe = np.clip(ce_ket, 0.0, None) if isinstance(ce_ket, np.ndarray) else max(0.0, ce_ket)
        y1 = 1.0 / (1.0 + (ce_remi_safe / 1.24)**8.44)
        c50_2_dyn = 0.46 * (1.0 + (ce_ket_safe / 254.0)**1.0)
        y2 = 1.0 / (1.0 + (ce_remi_safe / c50_2_dyn)**4.37)
        p = 0.61 * y1 + 0.39 * y2
        return p * 100.0 if as_percent else p

    @staticmethod
    def jonkman_keta_principal_prob(ce_remi: Union[float, np.ndarray], ce_ket: Union[float, np.ndarray], as_percent: bool = True) -> Union[float, np.ndarray]:
        return FarmacoMatematica.jonkman_remi_principal_prob(ce_ket, ce_remi, as_percent)

    @staticmethod
    def jonkman_remi_principal_iso_ket(ce_remi: Union[float, np.ndarray], target_prob: float) -> Union[float, np.ndarray]:
        if target_prob <= 0 or target_prob >= 1:
            return np.full_like(ce_remi, np.nan, dtype=float) if isinstance(ce_remi, np.ndarray) else np.nan

        def _solve_scalar(val: float) -> float:
            val_s = max(0.0, float(val))
            f0 = float(FarmacoMatematica.jonkman_remi_principal_prob(0.0, val_s, False) - target_prob)
            if f0 >= 0.0:
                return 0.0  # Ventilación ya preservada sin Ketamina
            f_hi = float(FarmacoMatematica.jonkman_remi_principal_prob(50000.0, val_s, False) - target_prob)
            if f_hi < 0.0:
                return np.nan  # Imposible rescatar a la meta con esta Ce de Remifentanilo
            try:
                return root_scalar(
                    lambda x: float(FarmacoMatematica.jonkman_remi_principal_prob(x, val_s, False) - target_prob),
                    bracket=[0.0, 50000.0],
                    method='brentq'
                ).root
            except Exception:
                return np.nan

        if isinstance(ce_remi, np.ndarray):
            return np.array([_solve_scalar(v) for v in ce_remi.ravel()], dtype=float).reshape(ce_remi.shape)
        return _solve_scalar(ce_remi)

    @staticmethod
    def jonkman_keta_principal_iso_remi(ce_ket: Union[float, np.ndarray], target_prob: float) -> Union[float, np.ndarray]:
        if target_prob <= 0 or target_prob >= 1:
            return np.full_like(ce_ket, np.nan, dtype=float) if isinstance(ce_ket, np.ndarray) else np.nan

        def _solve_scalar(val: float) -> float:
            val_s = max(0.0, float(val))
            f0 = float(FarmacoMatematica.jonkman_remi_principal_prob(val_s, 0.0, False) - target_prob)
            if f0 < 0.0:
                return np.nan
            f_hi = float(FarmacoMatematica.jonkman_remi_principal_prob(val_s, 50.0, False) - target_prob)
            if f_hi > 0.0:
                return np.nan
            try:
                return root_scalar(
                    lambda x: float(FarmacoMatematica.jonkman_remi_principal_prob(val_s, x, False) - target_prob),
                    bracket=[0.0, 50.0],
                    method='brentq'
                ).root
            except Exception:
                return np.nan

        if isinstance(ce_ket, np.ndarray):
            return np.array([_solve_scalar(v) for v in ce_ket.ravel()], dtype=float).reshape(ce_ket.shape)
        return _solve_scalar(ce_ket)

    @staticmethod
    def hui_1995_prob(c_prop: Union[float, np.ndarray], c_ket: Union[float, np.ndarray], efecto: str = 'LOC', as_percent: bool = True) -> Union[float, np.ndarray]:
        if 'Eléctrico' in efecto: c50_prop, c50_ket, gamma = 4.0, 1000.0, 5.33
        else: c50_prop, c50_ket, gamma = 2.4, 600.0, 4.75
        c_prop_safe = np.clip(c_prop, 0.0, None) if isinstance(c_prop, np.ndarray) else max(0.0, c_prop)
        c_ket_safe = np.clip(c_ket, 0.0, None) if isinstance(c_ket, np.ndarray) else max(0.0, c_ket)
        u = (c_prop_safe / c50_prop) + (c_ket_safe / c50_ket)
        p = (u**gamma) / (1.0 + u**gamma)
        return p * 100.0 if as_percent else p

    @staticmethod
    def hui_1995_iso_cx(c_known: Union[float, np.ndarray], target_prob: float, efecto: str = 'LOC', solve_for: str = 'prop') -> Union[float, np.ndarray]:
        if target_prob <= 0 or target_prob >= 1:
            return np.full_like(c_known, np.nan) if isinstance(c_known, np.ndarray) else np.nan
        if 'Eléctrico' in efecto: c50_prop, c50_ket, gamma = 4.0, 1000.0, 5.33
        else: c50_prop, c50_ket, gamma = 2.4, 600.0, 4.75
        u_req = (target_prob / (1.0 - target_prob)) ** (1.0 / gamma)
        c_known_safe = np.clip(c_known, 0.0, None) if isinstance(c_known, np.ndarray) else max(0.0, c_known)

        if solve_for == 'prop':
            res = c50_prop * (u_req - (c_known_safe / c50_ket))
        else:
            res = c50_ket * (u_req - (c_known_safe / c50_prop))

        if isinstance(res, np.ndarray):
            res[res < 0] = np.nan
        else:
            if res < 0:
                return np.nan
        return res

    @staticmethod
    def coulter_2014_prob(c_prop: Union[float, np.ndarray], c_ket: Union[float, np.ndarray], efecto: str = 'CHWSS', as_percent: bool = True) -> Union[float, np.ndarray]:
        if 'Electrico' in efecto or 'Eléctrico' in efecto: c50_prop, c50_ket, gamma = 3.10, 640.0, 5.4
        else: c50_prop, c50_ket, gamma = 1.54, 440.0, 5.3
        c_prop_safe = np.clip(c_prop, 0.0, None) if isinstance(c_prop, np.ndarray) else max(0.0, c_prop)
        c_ket_safe = np.clip(c_ket, 0.0, None) if isinstance(c_ket, np.ndarray) else max(0.0, c_ket)
        u = (c_prop_safe / c50_prop) + (c_ket_safe / c50_ket)
        p = (u**gamma) / (1.0 + u**gamma)
        return p * 100.0 if as_percent else p

    @staticmethod
    def coulter_2014_iso_cx(c_known: Union[float, np.ndarray], target_prob: float, efecto: str = 'CHWSS', solve_for: str = 'prop') -> Union[float, np.ndarray]:
        if target_prob <= 0 or target_prob >= 1:
            return np.full_like(c_known, np.nan) if isinstance(c_known, np.ndarray) else np.nan
        if 'Electrico' in efecto or 'Eléctrico' in efecto: c50_prop, c50_ket, gamma = 3.10, 640.0, 5.4
        else: c50_prop, c50_ket, gamma = 1.54, 440.0, 5.3
        u_req = (target_prob / (1.0 - target_prob)) ** (1.0 / gamma)
        c_known_safe = np.clip(c_known, 0.0, None) if isinstance(c_known, np.ndarray) else max(0.0, c_known)

        if solve_for == 'prop':
            res = c50_prop * (u_req - (c_known_safe / c50_ket))
        else:
            res = c50_ket * (u_req - (c_known_safe / c50_prop))

        if isinstance(res, np.ndarray):
            res[res < 0] = np.nan
        else:
            if res < 0:
                return np.nan
        return res

    @staticmethod
    def hamp_2018_iso_csevo(c_ket: Union[float, np.ndarray], target_prob: float) -> Union[float, np.ndarray]:
        if abs(target_prob - 0.50) > 1e-5:
            return np.full_like(c_ket, np.nan) if isinstance(c_ket, np.ndarray) else np.nan
        c_ket_safe = np.clip(c_ket, 0.0, None) if isinstance(c_ket, np.ndarray) else max(0.0, c_ket)
        res = 2.2 - (2.28 * (c_ket_safe / (758.0 + c_ket_safe)))
        if isinstance(res, np.ndarray):
            res[res < 0] = np.nan
        else:
            if res < 0:
                return np.nan
        return res

    @staticmethod
    def herd_2008_prob_despertar(c_e: Union[float, np.ndarray], as_percent: bool = True) -> Union[float, np.ndarray]:
        ce_mg_l = np.clip(c_e, 0.0, None) / 1000.0
        logit_p0 = np.log(0.0247 / (1.0 - 0.0247))
        logit_p = np.clip(logit_p0 + 7.19 * ce_mg_l, -50.0, 50.0)
        p_despertar = 1.0 / (1.0 + np.exp(logit_p))
        return p_despertar * 100.0 if as_percent else p_despertar

    @staticmethod
    def herd_2008_sedacion(c_e: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        ce_mg_l = np.clip(c_e, 0.0, None) / 1000.0
        c_pow = ce_mg_l ** 3.71
        ec50_pow = 0.56 ** 3.71
        num = 0.94 * c_pow
        den = ec50_pow + c_pow
        frac = np.where(den == 0, 0.0, num / den)
        return 5.0 * (1.0 - frac)

    @staticmethod
    def kuizenga_2019_c50(farmaco: str, ce_remi: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        if farmaco == 'Propofol': c50_base, t1, t2 = 1.63, -0.135, 0.816
        elif farmaco == 'Sevoflurano': c50_base, t1, t2 = 1.22, 0.0, 0.0
        else: return np.full_like(ce_remi, np.nan) if isinstance(ce_remi, np.ndarray) else np.nan

        is_array = isinstance(ce_remi, np.ndarray)
        ce_r = np.clip(ce_remi, 0.0, 4.0) if is_array else max(0.0, min(4.0, ce_remi))

        if is_array:
            INT = np.zeros_like(ce_r)
            m1 = ce_r <= 2.0
            m2 = ce_r > 2.0
            INT[m1] = (ce_r[m1] / 2.0) * t1
            INT[m2] = t1 + ((ce_r[m2] - 2.0) / 2.0) * (t1 * t2)
            return c50_base * (1.0 + INT)
        else:
            if ce_r <= 2.0: INT = (ce_r / 2.0) * t1
            else: INT = t1 + ((ce_r - 2.0) / 2.0) * (t1 * t2)
            return c50_base * (1.0 + INT)

    @staticmethod
    def kuizenga_2019_prob(c_hyp: Union[float, np.ndarray], farmaco: str, efecto: str, ce_remi: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        c50_adj = FarmacoMatematica.kuizenga_2019_c50(farmaco, ce_remi)
        if farmaco == 'Propofol': gamma, e0, emax = 3.41, 85.1, 63.1
        elif farmaco == 'Sevoflurano': gamma, e0, emax = 3.23, 85.1, 67.2
        else: return np.nan

        c_safe = np.clip(c_hyp, 0.0, None) if isinstance(c_hyp, np.ndarray) else max(0.0, c_hyp)
        return e0 - emax * ((c_safe**gamma) / (c50_adj**gamma + c_safe**gamma))

    @staticmethod
    def kuizenga_2019_iso_c(farmaco: str, efecto: str, ce_remi: Union[float, np.ndarray], target_psi: float) -> Union[float, np.ndarray]:
        c50_adj = FarmacoMatematica.kuizenga_2019_c50(farmaco, ce_remi)
        if farmaco == 'Propofol': gamma, e0, emax = 3.41, 85.1, 63.1
        elif farmaco == 'Sevoflurano': gamma, e0, emax = 3.23, 85.1, 67.2
        else: return np.full_like(ce_remi, np.nan) if isinstance(ce_remi, np.ndarray) else np.nan

        if target_psi >= e0 or target_psi <= (e0 - emax):
            return np.full_like(ce_remi, np.nan) if isinstance(ce_remi, np.ndarray) else np.nan

        e_ratio = (e0 - target_psi) / emax
        k = (e_ratio / (1.0 - e_ratio)) ** (1.0 / gamma)
        return c50_adj * k

    @staticmethod
    def shen_2026_prob(c_prop: Union[float, np.ndarray], c_ket: Union[float, np.ndarray], as_percent: bool = True) -> Union[float, np.ndarray]:
        base50, emax_red, c50_ket, gamma_k, gamma_p = 3.84, 0.50, 224.0, 4.13, 9.80
        c_prop_safe = np.clip(c_prop, 0.0, None) if isinstance(c_prop, np.ndarray) else max(0.0, c_prop)
        c_ket_safe = np.clip(c_ket, 0.0, None) if isinstance(c_ket, np.ndarray) else max(0.0, c_ket)

        frac_ket = (c_ket_safe**gamma_k) / (c50_ket**gamma_k + c_ket_safe**gamma_k)
        ec50_prop = base50 * (1.0 - emax_red * frac_ket)
        p = (c_prop_safe**gamma_p) / (ec50_prop**gamma_p + c_prop_safe**gamma_p)
        return p * 100.0 if as_percent else p

    @staticmethod
    def shen_2026_iso_cx(c_known: Union[float, np.ndarray], target_prob: float, solve_for: str = 'prop') -> Union[float, np.ndarray]:
        if target_prob <= 0 or target_prob >= 1:
            return np.full_like(c_known, np.nan) if isinstance(c_known, np.ndarray) else np.nan
        base50, emax_red, c50_ket, gamma_k, gamma_p = 3.84, 0.50, 224.0, 4.13, 9.80
        k_target = (target_prob / (1.0 - target_prob)) ** (1.0 / gamma_p)
        c_known_safe = np.clip(c_known, 0.0, None) if isinstance(c_known, np.ndarray) else max(0.0, c_known)

        if solve_for == 'prop':
            frac_ket = (c_known_safe**gamma_k) / (c50_ket**gamma_k + c_known_safe**gamma_k)
            ec50_prop = base50 * (1.0 - emax_red * frac_ket)
            res = ec50_prop * k_target
        else:
            ec50_req = c_known_safe / k_target
            y = ec50_req / base50
            frac_ket_req = (1.0 - y) / emax_red
            if isinstance(frac_ket_req, np.ndarray):
                res = np.full_like(frac_ket_req, np.nan)
                valid = (frac_ket_req > 0) & (frac_ket_req < 1)
                zero_mask = frac_ket_req <= 0
                res[zero_mask] = 0.0
                res[valid] = c50_ket * ((frac_ket_req[valid] / (1.0 - frac_ket_req[valid])) ** (1.0 / gamma_k))
            else:
                if frac_ket_req <= 0: res = 0.0
                elif frac_ket_req >= 1: res = np.nan
                else: res = c50_ket * ((frac_ket_req / (1.0 - frac_ket_req)) ** (1.0 / gamma_k))

        if isinstance(res, np.ndarray):
            res[res < 0] = np.nan
        else:
            if res < 0:
                return np.nan
        return res

    @staticmethod
    def cruzat_2024_nol(c_e: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        ce_safe = np.clip(c_e, 0.0, None) if isinstance(c_e, np.ndarray) else max(0.0, c_e)
        return 19.9 * (1.0 - (ce_safe**1.33) / (ce_safe**1.33 + 1.93**1.33))

    @staticmethod
    def jeleazcov_2008_bis(c_prop: Union[float, np.ndarray], c_remi: Union[float, np.ndarray], c_fent: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        # Medianas de Tabla 2 (Jeleazcov et al., BJA 2008; 100:509-516): E0=94, Emin=9.8, gamma=1.27, EC50=(4.8, 19.6, 7.8)
        c_p = np.clip(c_prop, 0.0, None) if isinstance(c_prop, np.ndarray) else max(0.0, c_prop)
        c_r = np.clip(c_remi, 0.0, None) if isinstance(c_remi, np.ndarray) else max(0.0, c_remi)
        c_f = np.clip(c_fent, 0.0, None) if isinstance(c_fent, np.ndarray) else max(0.0, c_fent)

        c_eff = (c_p / 4.8) + (c_r / 19.6) + (c_f / 7.8)
        p = (c_eff**1.27) / (1.0 + c_eff**1.27)
        return 94.0 - 84.2 * p

    @staticmethod
    def jeleazcov_2008_iso_cprop(c_opioide: Union[float, np.ndarray], target_bis: float, farmaco_opioide: str) -> Union[float, np.ndarray]:
        if target_bis <= 9.8 or target_bis >= 94.0:
            return np.full_like(c_opioide, np.nan) if isinstance(c_opioide, np.ndarray) else np.nan

        ec50_opio = 19.6 if farmaco_opioide == 'Remifentanilo' else 7.8
        e_ratio = (94.0 - target_bis) / (target_bis - 9.8)
        c_eff_req = e_ratio ** (1.0 / 1.27)

        c_o = np.clip(c_opioide, 0.0, None) if isinstance(c_opioide, np.ndarray) else max(0.0, c_opioide)
        c_prop = 4.8 * (c_eff_req - (c_o / ec50_opio))

        if isinstance(c_prop, np.ndarray):
            c_prop[c_prop < 0] = np.nan
        else:
            if c_prop < 0:
                return np.nan
        return c_prop

    @staticmethod
    def wiczling_2016_bis(c_prop: Union[float, np.ndarray], c_fent: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        c_p = np.clip(c_prop, 0.0, None) if isinstance(c_prop, np.ndarray) else max(0.0, c_prop)
        c_f = np.clip(c_fent, 0.0, None) if isinstance(c_fent, np.ndarray) else max(0.0, c_fent)
        u = (c_p / 3.12) + (c_f / 4.97)
        return 92.0 / (1.0 + u)

    @staticmethod
    def wiczling_2016_iso_cprop(c_fent: Union[float, np.ndarray], target_bis: float) -> Union[float, np.ndarray]:
        if target_bis <= 0.0 or target_bis >= 92.0:
            return np.full_like(c_fent, np.nan) if isinstance(c_fent, np.ndarray) else np.nan
        u_req = (92.0 / target_bis) - 1.0
        c_f = np.clip(c_fent, 0.0, None) if isinstance(c_fent, np.ndarray) else max(0.0, c_fent)
        c_prop = 3.12 * (u_req - (c_f / 4.97))
        if isinstance(c_prop, np.ndarray):
            c_prop[c_prop < 0] = np.nan
        else:
            if c_prop < 0:
                return np.nan
        return c_prop

    @staticmethod
    def bienert_2020_bis(c_prop: Union[float, np.ndarray], c_fent: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        c_p = np.clip(c_prop, 0.0, None) if isinstance(c_prop, np.ndarray) else max(0.0, c_prop)
        c_f = np.clip(c_fent, 0.0, None) if isinstance(c_fent, np.ndarray) else max(0.0, c_fent)
        u = (c_p / 2.25) + (c_f / 8.77)
        return 88.6 / (1.0 + u)

    @staticmethod
    def bienert_2020_iso_cprop(c_fent: Union[float, np.ndarray], target_bis: float) -> Union[float, np.ndarray]:
        if target_bis <= 0.0 or target_bis >= 88.6:
            return np.full_like(c_fent, np.nan) if isinstance(c_fent, np.ndarray) else np.nan
        u_req = (88.6 / target_bis) - 1.0
        c_f = np.clip(c_fent, 0.0, None) if isinstance(c_fent, np.ndarray) else max(0.0, c_fent)
        c_prop = 2.25 * (u_req - (c_f / 8.77))
        if isinstance(c_prop, np.ndarray):
            c_prop[c_prop < 0] = np.nan
        else:
            if c_prop < 0:
                return np.nan
        return c_prop

    # =================================================================
    # PROPOFOL PD (SCHNIDER 1999, WHITE 1999, COPPENS 2011 Y ELEVELD 2018)
    # =================================================================
    @staticmethod
    def schnider_1999_loc_prob(c_e: Union[float, np.ndarray], edad: Union[float, np.ndarray], as_percent: bool = True) -> Union[float, np.ndarray]:
        """Probabilidad de inconsciencia (LOC) ajustada por edad (Schnider 1999): C50 = 2.9 - 0.022*Edad, gamma = 4.29."""
        is_arr = isinstance(c_e, np.ndarray) or isinstance(edad, np.ndarray)
        ce_s = np.maximum(0.0, np.asarray(c_e, dtype=float))
        c50 = np.maximum(0.05, 2.9 - 0.022 * np.asarray(edad, dtype=float))
        p = (ce_s ** 4.29) / (ce_s ** 4.29 + c50 ** 4.29)
        res = p * 100.0 if as_percent else p
        return res if is_arr else float(res)

    @staticmethod
    def schnider_1999_cup_eeg(c_e: Union[float, np.ndarray], edad: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Modelo EEG bifásico CUP_propofol ajustado por edad (Schnider 1999, Tabla 3 y Apéndice 1)."""
        is_arr = isinstance(c_e, np.ndarray) or isinstance(edad, np.ndarray)
        ce_s = np.maximum(0.0, np.asarray(c_e, dtype=float))
        ed_s = np.asarray(edad, dtype=float)

        e0_a, emax_a = 0.155, 2.61
        c_peak = 2.408
        c50_d, emax_d = 3.438, -0.061

        c50_a = np.maximum(0.05, 2.1 - 0.014 * ed_s)
        gamma_a = np.maximum(0.1, 3.7 - 0.017 * ed_s)
        gamma_d = np.maximum(0.1, 2.3 + 0.011 * ed_s)

        e_act = e0_a + (emax_a - e0_a) * (ce_s ** gamma_a) / (ce_s ** gamma_a + c50_a ** gamma_a)
        e0_d = e0_a + (emax_a - e0_a) * (c_peak ** gamma_a) / (c_peak ** gamma_a + c50_a ** gamma_a)

        delta_d = np.maximum(0.0, ce_s - c_peak)
        e_dep = e0_d + (emax_d - e0_d) * (delta_d ** gamma_d) / (delta_d ** gamma_d + c50_d ** gamma_d)

        res = np.where(ce_s <= c_peak, e_act, e_dep)
        return res if is_arr else float(res)

    @staticmethod
    def white_1999_aep_supresion(c_e: Union[float, np.ndarray], as_percent: bool = True) -> Union[float, np.ndarray]:
        """Supresión del índice AEP (%) (White 1999, Tabla 3 no paramétrico): Ce50 = 2.08 ug/ml, gamma = 1.77."""
        is_arr = isinstance(c_e, np.ndarray)
        ce_s = np.maximum(0.0, np.asarray(c_e, dtype=float))
        p = (ce_s ** 1.77) / (ce_s ** 1.77 + 2.08 ** 1.77)
        res = p * 100.0 if as_percent else p
        return res if is_arr else float(res)

    @staticmethod
    def white_1999_prob_despertar(c_e: Union[float, np.ndarray], as_percent: bool = True) -> Union[float, np.ndarray]:
        """Probabilidad de despertar temprano (% Awake, White 1999, Fig. 5): EC50 = 2.28 ug/ml, gamma = 5.62."""
        is_arr = isinstance(c_e, np.ndarray)
        ce_s = np.maximum(0.0, np.asarray(c_e, dtype=float))
        p = 1.0 / (1.0 + (ce_s / 2.28) ** 5.62)
        res = p * 100.0 if as_percent else p
        return res if is_arr else float(res)

    @staticmethod
    def coppens_2011_bis(c_e: Union[float, np.ndarray], variante: str = 'Coppens') -> Union[float, np.ndarray]:
        """Modelos sigmoideos BIS pediátricos de Coppens 2011 (Tablas 3 y 4): E0 = 95, Emax = 0."""
        params = {
            'Coppens':   (3.85, 1.50),
            'Kataria':   (2.98, 1.53),
            'Absalom':   (3.53, 1.53),
            'Schuttler': (2.78, 1.02)
        }
        ce50, gamma = params.get(variante, (3.85, 1.50))
        return FarmacoMatematica.hill(c_e, ce50, gamma, 95.0, 0.0)

    @staticmethod
    def eleveld_2018_bis(c_e: Union[float, np.ndarray], edad: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Modelo PD BIS asimétrico de Eleveld 2018 (BJA 120:942-959, p. 946, Tabla 3 p. 952 y Fig. 4 p. 953)."""
        is_arr = isinstance(c_e, np.ndarray) or isinstance(edad, np.ndarray)
        ce_s = np.maximum(0.0, np.asarray(c_e, dtype=float))
        ed_s = np.asarray(edad, dtype=float)
        ce50 = 3.08 * np.exp(-0.00635 * (ed_s - 35.0))
        gamma = np.where(ce_s <= ce50, 1.89, 1.47)
        ce_pow = ce_s ** gamma
        ce50_pow = ce50 ** gamma
        res = 93.0 * (1.0 - ce_pow / (ce50_pow + ce_pow))
        return res if is_arr else float(res)

    @staticmethod
    def eleveld_2018_bis_delay_min(edad: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Retardo de señal BIS en minutos (Eleveld 2018, Tabla 3 p. 952): (15 + exp(0.0517 * edad)) / 60."""
        is_arr = isinstance(edad, np.ndarray)
        ed_s = np.asarray(edad, dtype=float)
        delay_s = 15.0 + np.exp(0.0517 * ed_s)
        res = delay_s / 60.0
        return res if is_arr else float(res)

    # =================================================================
    # INTERACCIONES DEDICADAS EN SENTIDO PROPOFOL-PRINCIPAL (ESPEJO)
    # Convención de argumentos: _prob(c_coagente, c_prop, ...) y _iso(c_prop, ...)
    # =================================================================
    @staticmethod
    def greco_prop_principal_prob(c_co: Union[float, np.ndarray], c_prop: Union[float, np.ndarray], ec_co: float, ec_prop: float, alpha: float, n: float, invert: bool = False, as_percent: bool = True) -> Union[float, np.ndarray]:
        c_co_s = np.clip(c_co, 0.0, None) if isinstance(c_co, np.ndarray) else max(0.0, c_co)
        c_p_s = np.clip(c_prop, 0.0, None) if isinstance(c_prop, np.ndarray) else max(0.0, c_prop)
        u = (c_p_s / ec_prop) + (c_co_s / ec_co) + alpha * (c_p_s / ec_prop) * (c_co_s / ec_co)
        p = (u ** n) / (u ** n + 1.0)
        if invert:
            p = 1.0 - p
        return p * 100.0 if as_percent else p

    @staticmethod
    def greco_prop_principal_iso_co(c_prop: Union[float, np.ndarray], ec_co: float, ec_prop: float, alpha: float, n: float, target_prob: float, invert: bool = False) -> Union[float, np.ndarray]:
        p = 1.0 - target_prob if invert else target_prob
        if p <= 0 or p >= 1:
            return np.full_like(c_prop, np.nan, dtype=float) if isinstance(c_prop, np.ndarray) else np.nan
        k = (p / (1.0 - p)) ** (1.0 / n)
        c_p_s = np.clip(c_prop, 0.0, None) if isinstance(c_prop, np.ndarray) else max(0.0, c_prop)
        den = 1.0 + alpha * (c_p_s / ec_prop)
        c_co = ec_co * (k - (c_p_s / ec_prop)) / den
        if isinstance(c_co, np.ndarray):
            c_co = np.asarray(c_co, dtype=float)
            if invert:
                c_co[c_co < 0.0] = np.nan  # En despertar (MOAA/S >= 2/4), Propofol ya superó el umbral: inalcanzable
            else:
                c_co[c_co < 0.0] = 0.0     # Propofol solo ya alcanza o supera la meta: 0 co-agente requerido
            c_co[den <= 0.0] = np.nan
            return c_co
        if den <= 0.0:
            return np.nan
        if c_co < 0.0:
            return np.nan if invert else 0.0
        return float(c_co)

    @staticmethod
    def kazama_1998_prop_principal_prob(c_fent: Union[float, np.ndarray], c_prop: Union[float, np.ndarray], efecto: str, as_percent: bool = True) -> Union[float, np.ndarray]:
        params = {
            'Disminución PAS 15%': (3.6, 9.7, 1.5, 1.5),
            'Disminución PAS 30%': (8.1, 20.5, 3.1, 1.6),
            'Disminución PAS 40%': (17.7, 195.1, 41.5, 8.5),
            'Disminución FC 15%': (14.4, 3.5, 1.65, 3.3),
            'Disminución FC 30%': (20.5, 6.7, 1.2, 4.6),
            'Respuesta Somática': (13.8, 9.7, 6.8, 2.63),
            'Supresión Aumento PAS 15%': (27.7, 5.3, 3.7, 1.7)
        }
        if efecto not in params:
            return np.full_like(c_fent, np.nan, dtype=float) if isinstance(c_fent, np.ndarray) else np.nan
        ec_p, ec_f, alpha, n = params[efecto]
        return FarmacoMatematica.greco_prop_principal_prob(c_fent, c_prop, ec_f, ec_p, alpha, n, invert=False, as_percent=as_percent)

    @staticmethod
    def kazama_1998_prop_principal_iso_fent(c_prop: Union[float, np.ndarray], target_prob: float, efecto: str) -> Union[float, np.ndarray]:
        params = {
            'Disminución PAS 15%': (3.6, 9.7, 1.5, 1.5),
            'Disminución PAS 30%': (8.1, 20.5, 3.1, 1.6),
            'Disminución PAS 40%': (17.7, 195.1, 41.5, 8.5),
            'Disminución FC 15%': (14.4, 3.5, 1.65, 3.3),
            'Disminución FC 30%': (20.5, 6.7, 1.2, 4.6),
            'Respuesta Somática': (13.8, 9.7, 6.8, 2.63),
            'Supresión Aumento PAS 15%': (27.7, 5.3, 3.7, 1.7)
        }
        if efecto not in params or target_prob <= 0 or target_prob >= 1:
            return np.full_like(c_prop, np.nan, dtype=float) if isinstance(c_prop, np.ndarray) else np.nan
        ec_p, ec_f, alpha, n = params[efecto]
        return FarmacoMatematica.greco_prop_principal_iso_co(c_prop, ec_f, ec_p, alpha, n, target_prob, invert=False)

    @staticmethod
    def smith_1994_prop_principal_prob(c_fent: Union[float, np.ndarray], c_prop: Union[float, np.ndarray], edad: Union[float, np.ndarray], efecto: str = 'LOC', as_percent: bool = True) -> Union[float, np.ndarray]:
        is_arr = isinstance(c_fent, np.ndarray) or isinstance(c_prop, np.ndarray) or isinstance(edad, np.ndarray)
        cf_s = np.maximum(0.0, np.asarray(c_fent, dtype=float))
        cp_s = np.maximum(0.0, np.asarray(c_prop, dtype=float))
        ed_s = np.asarray(edad, dtype=float)

        if 'LOC' in efecto:
            b50 = np.maximum(1.0, 4.9 - 0.09 * (ed_s - 20.0))
            b95 = b50 * (5.4 / 3.3)
            fr = (0.50 * cf_s) / (0.75 + cf_s)
        else:
            b50, b95 = 15.2, 27.4
            fr = (0.95 * (cf_s ** 1.4)) / (0.63 ** 1.4 + cf_s ** 1.4)

        u50 = np.clip(b50 * (1.0 - fr), 1e-5, None)
        ratio = np.clip((b95 * (1.0 - fr)) / u50, 1.01, None)
        gamma = np.log(19.0) / np.log(ratio)
        p = (cp_s ** gamma) / (cp_s ** gamma + u50 ** gamma)
        res = p * 100.0 if as_percent else p
        return res if is_arr else float(res)

    @staticmethod
    def smith_1994_prop_principal_iso_fent(c_prop: Union[float, np.ndarray], target_prob: float, edad: Union[float, np.ndarray], efecto: str = 'LOC') -> Union[float, np.ndarray]:
        is_arr = isinstance(c_prop, np.ndarray) or isinstance(edad, np.ndarray)
        if target_prob <= 0 or target_prob >= 1:
            if is_arr:
                cp_b, _ = np.broadcast_arrays(np.asarray(c_prop, dtype=float), np.asarray(edad, dtype=float))
                return np.full(cp_b.shape, np.nan, dtype=float)
            return np.nan

        cp_s, ed_s = np.broadcast_arrays(np.maximum(0.0, np.asarray(c_prop, dtype=float)), np.asarray(edad, dtype=float))

        if 'LOC' in efecto:
            b50 = np.maximum(1.0, 4.9 - 0.09 * (ed_s - 20.0))
            ratio = 5.4 / 3.3
            p_max, c50_f, g_f = 0.50, 0.75, 1.0
        else:
            b50 = np.full(cp_s.shape, 15.2, dtype=float)
            ratio = 27.4 / 15.2
            p_max, c50_f, g_f = 0.95, 0.63, 1.4

        gamma_p = np.log(19.0) / np.log(ratio)
        b_tgt = b50 * ((target_prob / (1.0 - target_prob)) ** (1.0 / gamma_p))
        fr_req = 1.0 - (cp_s / b_tgt)
        y = fr_req / p_max

        res = np.full(cp_s.shape, np.nan, dtype=float)
        res[fr_req <= 0.0] = 0.0
        valid = (y > 0.0) & (y < 1.0)
        if np.any(valid):
            res[valid] = c50_f * ((y[valid] / (1.0 - y[valid])) ** (1.0 / g_f))
        return res if is_arr else float(res.ravel()[0])

    @staticmethod
    def wang_2026_prop_principal_prob(c_fent: Union[float, np.ndarray], c_prop: Union[float, np.ndarray], as_percent: bool = True) -> Union[float, np.ndarray]:
        return FarmacoMatematica.wang_2026_prob(c_prop, c_fent, 9.77, as_percent=as_percent)

    @staticmethod
    def wang_2026_prop_principal_iso_fent(c_prop: Union[float, np.ndarray], target_prob: float) -> Union[float, np.ndarray]:
        if target_prob <= 0 or target_prob >= 1:
            return np.full_like(c_prop, np.nan, dtype=float) if isinstance(c_prop, np.ndarray) else np.nan

        def _solve_scalar(val: float) -> float:
            val_s = max(0.0, float(val))
            f0 = float(FarmacoMatematica.wang_2026_prob(val_s, 0.0, 9.77, False) - target_prob)
            if f0 >= 0.0:
                return 0.0
            f_hi = float(FarmacoMatematica.wang_2026_prob(val_s, 100.0, 9.77, False) - target_prob)
            if f_hi <= 0.0:
                return np.nan
            try:
                return root_scalar(
                    lambda cf: float(FarmacoMatematica.wang_2026_prob(val_s, cf, 9.77, False) - target_prob),
                    bracket=[0.0, 100.0],
                    method='brentq'
                ).root
            except Exception:
                return np.nan

        if isinstance(c_prop, np.ndarray):
            return np.array([_solve_scalar(v) for v in c_prop.ravel()], dtype=float).reshape(c_prop.shape)
        return _solve_scalar(c_prop)

    @staticmethod
    def wang_2026_prop_principal_sevo_prob(c_sevo: Union[float, np.ndarray], c_prop: Union[float, np.ndarray], as_percent: bool = True) -> Union[float, np.ndarray]:
        return FarmacoMatematica.wang_2026_triple_prob(c_prop, 0.0, c_sevo, as_percent=as_percent)

    @staticmethod
    def wang_2026_prop_principal_iso_sevo(c_prop: Union[float, np.ndarray], target_prob: float) -> Union[float, np.ndarray]:
        if target_prob <= 0.0 or target_prob >= 1.0:
            return np.full_like(c_prop, np.nan, dtype=float) if isinstance(c_prop, np.ndarray) else np.nan

        def _solve_scalar(vp: float) -> float:
            vp_s = max(0.0, float(vp))
            def f(cs: float) -> float:
                return float(FarmacoMatematica.wang_2026_triple_prob(vp_s, 0.0, cs, as_percent=False)) - target_prob
            if f(0.0) >= 0.0:
                return 0.0
            if f(40.0) < 0.0:
                return np.nan
            try:
                return float(root_scalar(f, bracket=[0.0, 40.0], method='brentq').root)
            except Exception:
                return np.nan

        if isinstance(c_prop, np.ndarray):
            return np.array([_solve_scalar(v) for v in c_prop.ravel()], dtype=float).reshape(c_prop.shape)
        return _solve_scalar(float(c_prop))

    @staticmethod
    def jeleazcov_2008_prop_principal_bis(c_opioide: Union[float, np.ndarray], c_prop: Union[float, np.ndarray], farmaco_opioide: str) -> Union[float, np.ndarray]:
        if farmaco_opioide == 'Remifentanilo':
            return FarmacoMatematica.jeleazcov_2008_bis(c_prop, c_opioide, 0.0)
        return FarmacoMatematica.jeleazcov_2008_bis(c_prop, 0.0, c_opioide)

    @staticmethod
    def jeleazcov_2008_prop_principal_iso_opioide(c_prop: Union[float, np.ndarray], target_bis: float, farmaco_opioide: str) -> Union[float, np.ndarray]:
        if target_bis <= 9.8 or target_bis >= 94.0:
            return np.full_like(c_prop, np.nan, dtype=float) if isinstance(c_prop, np.ndarray) else np.nan
        ec50_opio = 19.6 if farmaco_opioide == 'Remifentanilo' else 7.8
        e_ratio = (94.0 - target_bis) / (target_bis - 9.8)
        c_eff_req = e_ratio ** (1.0 / 1.27)
        c_p = np.clip(c_prop, 0.0, None) if isinstance(c_prop, np.ndarray) else max(0.0, c_prop)
        c_opio = ec50_opio * (c_eff_req - (c_p / 4.8))
        if isinstance(c_opio, np.ndarray):
            return np.maximum(0.0, np.asarray(c_opio, dtype=float))
        return max(0.0, float(c_opio))

    @staticmethod
    def wiczling_2016_prop_principal_bis(c_fent: Union[float, np.ndarray], c_prop: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        return FarmacoMatematica.wiczling_2016_bis(c_prop, c_fent)

    @staticmethod
    def wiczling_2016_prop_principal_iso_fent(c_prop: Union[float, np.ndarray], target_bis: float) -> Union[float, np.ndarray]:
        if target_bis <= 0.0 or target_bis >= 92.0:
            return np.full_like(c_prop, np.nan, dtype=float) if isinstance(c_prop, np.ndarray) else np.nan
        u_req = (92.0 / target_bis) - 1.0
        c_p = np.clip(c_prop, 0.0, None) if isinstance(c_prop, np.ndarray) else max(0.0, c_prop)
        c_fent = 4.97 * (u_req - (c_p / 3.12))
        if isinstance(c_fent, np.ndarray):
            return np.maximum(0.0, np.asarray(c_fent, dtype=float))
        return max(0.0, float(c_fent))

    @staticmethod
    def bienert_2020_prop_principal_bis(c_fent: Union[float, np.ndarray], c_prop: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        return FarmacoMatematica.bienert_2020_bis(c_prop, c_fent)

    @staticmethod
    def bienert_2020_prop_principal_iso_fent(c_prop: Union[float, np.ndarray], target_bis: float) -> Union[float, np.ndarray]:
        if target_bis <= 0.0 or target_bis >= 88.6:
            return np.full_like(c_prop, np.nan, dtype=float) if isinstance(c_prop, np.ndarray) else np.nan
        u_req = (88.6 / target_bis) - 1.0
        c_p = np.clip(c_prop, 0.0, None) if isinstance(c_prop, np.ndarray) else max(0.0, c_prop)
        c_fent = 8.77 * (u_req - (c_p / 2.25))
        if isinstance(c_fent, np.ndarray):
            return np.maximum(0.0, np.asarray(c_fent, dtype=float))
        return max(0.0, float(c_fent))

    @staticmethod
    def bouillon_2004_prop_principal_prob(c_remi: Union[float, np.ndarray], c_prop: Union[float, np.ndarray], efecto: str = 'Laringoscopia', as_percent: bool = True) -> Union[float, np.ndarray]:
        return FarmacoMatematica.bouillon_2004_prob(c_prop, c_remi, efecto=efecto, as_percent=as_percent)

    @staticmethod
    def bouillon_2004_prop_principal_iso_remi(c_prop: Union[float, np.ndarray], target_prob: float, efecto: str = 'Laringoscopia') -> Union[float, np.ndarray]:
        is_arr = isinstance(c_prop, np.ndarray)
        if target_prob <= 0 or target_prob >= 1:
            return np.full_like(c_prop, np.nan, dtype=float) if is_arr else np.nan
        c50_remi, c50_prop, gamma_remi, gamma_prop = 1.07, 8.04, 0.97, 5.1
        i_pre = 0.60 if efecto == 'LOC' else 1.05
        k = (target_prob / (1.0 - target_prob)) ** (1.0 / gamma_prop)
        cp_base = c50_prop * i_pre * k

        cp_s = np.maximum(0.0, np.asarray(c_prop, dtype=float))
        r = cp_s / cp_base
        res = np.full(cp_s.shape, np.nan, dtype=float)
        res[r >= 1.0] = 0.0
        valid = (r > 0.0) & (r < 1.0)
        if np.any(valid):
            res[valid] = (c50_remi * i_pre) * (((1.0 - r[valid]) / r[valid]) ** (1.0 / gamma_remi))
        return res if is_arr else float(res.ravel()[0])

    @staticmethod
    def bouillon_2004_prop_principal_bis(c_remi: Union[float, np.ndarray], c_prop: Union[float, np.ndarray], e0: float = 97.4, emax: float = 97.4, c50_prop: float = 4.47, c50_remi: float = 19.3, gamma: float = 1.43) -> Union[float, np.ndarray]:
        return FarmacoMatematica.bouillon_2004_bis(c_prop, c_remi, e0=e0, emax=emax, c50_prop=c50_prop, c50_remi=c50_remi, gamma=gamma)

    @staticmethod
    def bouillon_2004_prop_principal_bis_iso_remi(c_prop: Union[float, np.ndarray], target_bis: float, e0: float = 97.4, emax: float = 97.4, c50_prop: float = 4.47, c50_remi: float = 19.3, gamma: float = 1.43) -> Union[float, np.ndarray]:
        if target_bis <= (e0 - emax) or target_bis >= e0:
            return np.full_like(c_prop, np.nan, dtype=float) if isinstance(c_prop, np.ndarray) else np.nan
        effect_ratio = (e0 - target_bis) / emax
        u_req = (effect_ratio / (1.0 - effect_ratio)) ** (1.0 / gamma)
        c_p = np.clip(c_prop, 0.0, None) if isinstance(c_prop, np.ndarray) else max(0.0, c_prop)
        c_remi = c50_remi * (u_req - (c_p / c50_prop))
        if isinstance(c_remi, np.ndarray):
            return np.maximum(0.0, np.asarray(c_remi, dtype=float))
        return max(0.0, float(c_remi))

    @staticmethod
    def kuizenga_2019_prop_principal_prob(c_remi: Union[float, np.ndarray], c_prop: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        return FarmacoMatematica.kuizenga_2019_prob(c_prop, 'Propofol', 'PSI', c_remi)

    @staticmethod
    def kuizenga_2019_prop_principal_iso_remi(c_prop: Union[float, np.ndarray], target_psi: float) -> Union[float, np.ndarray]:
        is_arr = isinstance(c_prop, np.ndarray)
        c50_base, t1, t2 = 1.63, -0.135, 0.816
        gamma, e0, emax = 3.41, 85.1, 63.1
        if target_psi >= e0 or target_psi <= (e0 - emax):
            return np.full_like(c_prop, np.nan, dtype=float) if is_arr else np.nan

        e_ratio = (e0 - target_psi) / emax
        k = (e_ratio / (1.0 - e_ratio)) ** (1.0 / gamma)
        cp_s = np.maximum(0.0, np.asarray(c_prop, dtype=float))
        int_req = (cp_s / (k * c50_base)) - 1.0
        int_min = t1 * (1.0 + t2)  # Tope del modelo en Ce_remi = 4.0 ng/ml

        res = np.full(cp_s.shape, np.nan, dtype=float)
        res[int_req >= 0.0] = 0.0
        m1 = (int_req < 0.0) & (int_req >= t1)
        m2 = (int_req < t1) & (int_req >= int_min)
        if np.any(m1):
            res[m1] = 2.0 * (int_req[m1] / t1)
        if np.any(m2):
            res[m2] = 2.0 + 2.0 * ((int_req[m2] - t1) / (t1 * t2))
        return res if is_arr else float(res.ravel()[0])

    @staticmethod
    def shen_2026_prop_principal_prob(c_ket: Union[float, np.ndarray], c_prop: Union[float, np.ndarray], as_percent: bool = True) -> Union[float, np.ndarray]:
        return FarmacoMatematica.shen_2026_prob(c_prop, c_ket, as_percent=as_percent)

    @staticmethod
    def shen_2026_prop_principal_iso_ket(c_prop: Union[float, np.ndarray], target_prob: float) -> Union[float, np.ndarray]:
        return FarmacoMatematica.shen_2026_iso_cx(c_prop, target_prob, solve_for='ket')

    @staticmethod
    def hui_1995_prop_principal_prob(c_ket: Union[float, np.ndarray], c_prop: Union[float, np.ndarray], efecto: str = 'LOC', as_percent: bool = True) -> Union[float, np.ndarray]:
        return FarmacoMatematica.hui_1995_prob(c_prop, c_ket, efecto=efecto, as_percent=as_percent)

    @staticmethod
    def hui_1995_prop_principal_iso_ket(c_prop: Union[float, np.ndarray], target_prob: float, efecto: str = 'LOC') -> Union[float, np.ndarray]:
        if target_prob <= 0 or target_prob >= 1:
            return np.full_like(c_prop, np.nan, dtype=float) if isinstance(c_prop, np.ndarray) else np.nan
        if 'Eléctrico' in efecto: c50_prop, c50_ket, gamma = 4.0, 1000.0, 5.33
        else: c50_prop, c50_ket, gamma = 2.4, 600.0, 4.75
        u_req = (target_prob / (1.0 - target_prob)) ** (1.0 / gamma)
        c_p = np.clip(c_prop, 0.0, None) if isinstance(c_prop, np.ndarray) else max(0.0, c_prop)
        res = c50_ket * (u_req - (c_p / c50_prop))
        if isinstance(res, np.ndarray):
            return np.maximum(0.0, np.asarray(res, dtype=float))
        return max(0.0, float(res))

    @staticmethod
    def coulter_2014_prop_principal_prob(c_ket: Union[float, np.ndarray], c_prop: Union[float, np.ndarray], efecto: str = 'CHWSS', as_percent: bool = True) -> Union[float, np.ndarray]:
        return FarmacoMatematica.coulter_2014_prob(c_prop, c_ket, efecto=efecto, as_percent=as_percent)

    @staticmethod
    def coulter_2014_prop_principal_iso_ket(c_prop: Union[float, np.ndarray], target_prob: float, efecto: str = 'CHWSS') -> Union[float, np.ndarray]:
        if target_prob <= 0 or target_prob >= 1:
            return np.full_like(c_prop, np.nan, dtype=float) if isinstance(c_prop, np.ndarray) else np.nan
        if 'Electrico' in efecto or 'Eléctrico' in efecto: c50_prop, c50_ket, gamma = 3.10, 640.0, 5.4
        else: c50_prop, c50_ket, gamma = 1.54, 440.0, 5.3
        u_req = (target_prob / (1.0 - target_prob)) ** (1.0 / gamma)
        c_p = np.clip(c_prop, 0.0, None) if isinstance(c_prop, np.ndarray) else max(0.0, c_prop)
        res = c50_ket * (u_req - (c_p / c50_prop))
        if isinstance(res, np.ndarray):
            return np.maximum(0.0, np.asarray(res, dtype=float))
        return max(0.0, float(res))

    # =================================================================
    # MODELOS DEDICADOS: SEVOFLURANO COMO FÁRMACO PRINCIPAL (etSEV / Ce %)
    # Convención idéntica a *_prop_principal_*:
    #   - *_prob(c_co, c_sevo, ...): co-fármaco primero, Sevoflurano segundo
    #   - *_iso_<co>(c_sevo, target, ...): dado Sevoflurano (eje X), despeja co-fármaco (eje Y)
    # =================================================================
    @staticmethod
    def greco_sevo_principal_prob(c_co: Union[float, np.ndarray], c_sevo: Union[float, np.ndarray], ec_co: float, ec_sevo: float, alpha: float, n: float, invert: bool = False, as_percent: bool = True) -> Union[float, np.ndarray]:
        c_co_s = np.clip(c_co, 0.0, None) if isinstance(c_co, np.ndarray) else max(0.0, c_co)
        c_s_s = np.clip(c_sevo, 0.0, None) if isinstance(c_sevo, np.ndarray) else max(0.0, c_sevo)
        u = (c_s_s / ec_sevo) + (c_co_s / ec_co) + alpha * (c_s_s / ec_sevo) * (c_co_s / ec_co)
        p = (u ** n) / (u ** n + 1.0)
        if invert:
            p = 1.0 - p
        return p * 100.0 if as_percent else p

    @staticmethod
    def greco_sevo_principal_iso_co(c_sevo: Union[float, np.ndarray], ec_co: float, ec_sevo: float, alpha: float, n: float, target_prob: float, invert: bool = False) -> Union[float, np.ndarray]:
        p = 1.0 - target_prob if invert else target_prob
        if p <= 0 or p >= 1:
            return np.full_like(c_sevo, np.nan, dtype=float) if isinstance(c_sevo, np.ndarray) else np.nan
        k = (p / (1.0 - p)) ** (1.0 / n)
        c_s_s = np.clip(c_sevo, 0.0, None) if isinstance(c_sevo, np.ndarray) else max(0.0, c_sevo)
        den = 1.0 + alpha * (c_s_s / ec_sevo)
        c_co = ec_co * (k - (c_s_s / ec_sevo)) / den
        if isinstance(c_co, np.ndarray):
            c_co = np.asarray(c_co, dtype=float)
            if invert:
                c_co[c_co < 0.0] = np.nan
            else:
                c_co[c_co < 0.0] = 0.0
            c_co[den <= 0.0] = np.nan
            return c_co
        if den <= 0.0:
            return np.nan
        if c_co < 0.0:
            return np.nan if invert else 0.0
        return float(c_co)

    @staticmethod
    def katoh_sevo_principal_prob(c_fent: Union[float, np.ndarray], c_sevo: Union[float, np.ndarray], efecto: str, as_percent: bool = True) -> Union[float, np.ndarray]:
        return FarmacoMatematica.katoh_prob(c_sevo, c_fent, efecto, as_percent=as_percent)

    @staticmethod
    def katoh_sevo_principal_iso_fent(c_sevo: Union[float, np.ndarray], target_prob: float, efecto: str) -> Union[float, np.ndarray]:
        is_arr = isinstance(c_sevo, np.ndarray)
        if target_prob <= 0.0 or target_prob >= 1.0:
            return np.full_like(c_sevo, np.nan, dtype=float) if is_arr else np.nan
        if efecto == 'LOC 1998': base_50, base_95, c50_fent, gamma_fent, max_red = 0.62, 0.71, 7.3, 1.2, 1.0
        elif efecto == 'Somática 1998': base_50, base_95, c50_fent, gamma_fent, max_red = 1.84, 2.21, 1.8, 1.0, 0.80
        elif efecto == 'Somática 1999': base_50, base_95, c50_fent, gamma_fent, max_red = 1.85, 2.28, 1.8, 1.0, 0.80
        elif efecto == 'Simpática 1999': base_50, base_95, c50_fent, gamma_fent, max_red = 4.15, 6.26, 0.78, 1.5, 0.95
        else: return np.full_like(c_sevo, np.nan, dtype=float) if is_arr else np.nan

        ratio = max(1.01, base_95 / base_50)
        gamma = np.log(19.0) / np.log(ratio)
        k = (target_prob / (1.0 - target_prob)) ** (1.0 / gamma)

        cs_arr = np.maximum(0.0, np.asarray(c_sevo, dtype=float))
        u50_req = cs_arr / k
        fr_req = 1.0 - (u50_req / base_50)

        res = np.full(cs_arr.shape, np.nan, dtype=float)
        res[fr_req <= 0.0] = 0.0
        m = (fr_req > 0.0) & (fr_req < max_red) & (cs_arr > 0.0)
        if np.any(m):
            res[m] = c50_fent * np.power(fr_req[m] / (max_red - fr_req[m]), 1.0 / gamma_fent)
        return res if is_arr else float(res.ravel()[0])

    @staticmethod
    def vereecke_sevo_principal_prob(c_fent: Union[float, np.ndarray], c_sevo: Union[float, np.ndarray], c50_s: float, c50_f: float, gamma_o: float, gamma: float, as_percent: bool = True) -> Union[float, np.ndarray]:
        return FarmacoMatematica.vereecke_prob(c_sevo, c_fent, c50_s, c50_f, gamma_o, gamma, as_percent=as_percent)

    @staticmethod
    def vereecke_sevo_principal_iso_fent(c_sevo: Union[float, np.ndarray], c50_s: float, c50_f: float, gamma_o: float, gamma: float, target_prob: float) -> Union[float, np.ndarray]:
        is_arr = isinstance(c_sevo, np.ndarray)
        if target_prob <= 0.0 or target_prob >= 1.0:
            return np.full_like(c_sevo, np.nan, dtype=float) if is_arr else np.nan
        u_req = (target_prob / (1.0 - target_prob)) ** (1.0 / gamma)
        cs_arr = np.maximum(0.0, np.asarray(c_sevo, dtype=float))
        res = np.full(cs_arr.shape, np.nan, dtype=float)
        pos = cs_arr > 0.0
        if np.any(pos):
            factor = (u_req / (cs_arr[pos] / c50_s)) - 1.0
            vals = np.where(factor <= 0.0, 0.0, c50_f * np.power(np.maximum(factor, 0.0), 1.0 / gamma_o))
            res[pos] = vals
        return res if is_arr else float(res.ravel()[0])

    @staticmethod
    def wang_2026_sevo_principal_fent_prob(c_fent: Union[float, np.ndarray], c_sevo: Union[float, np.ndarray], as_percent: bool = True) -> Union[float, np.ndarray]:
        return FarmacoMatematica.wang_2026_triple_prob(0.0, c_fent, c_sevo, as_percent=as_percent)

    @staticmethod
    def wang_2026_sevo_principal_iso_fent(c_sevo: Union[float, np.ndarray], target_prob: float) -> Union[float, np.ndarray]:
        if target_prob <= 0.0 or target_prob >= 1.0:
            return np.full_like(c_sevo, np.nan, dtype=float) if isinstance(c_sevo, np.ndarray) else np.nan

        def _solve_scalar(vs: float) -> float:
            vs = max(0.0, float(vs))
            def f(cf: float) -> float:
                return float(FarmacoMatematica.wang_2026_triple_prob(0.0, cf, vs, as_percent=False)) - target_prob
            if f(0.0) >= 0.0:
                return 0.0
            if f(120.0) < 0.0:
                return np.nan
            try:
                return float(root_scalar(f, bracket=[0.0, 120.0], method='brentq').root)
            except Exception:
                return np.nan

        if isinstance(c_sevo, np.ndarray):
            return np.array([_solve_scalar(v) for v in c_sevo.ravel()], dtype=float).reshape(c_sevo.shape)
        return _solve_scalar(float(c_sevo))

    @staticmethod
    def wang_2026_sevo_principal_prop_prob(c_prop: Union[float, np.ndarray], c_sevo: Union[float, np.ndarray], as_percent: bool = True) -> Union[float, np.ndarray]:
        return FarmacoMatematica.wang_2026_triple_prob(c_prop, 0.0, c_sevo, as_percent=as_percent)

    @staticmethod
    def wang_2026_sevo_principal_iso_prop(c_sevo: Union[float, np.ndarray], target_prob: float) -> Union[float, np.ndarray]:
        if target_prob <= 0.0 or target_prob >= 1.0:
            return np.full_like(c_sevo, np.nan, dtype=float) if isinstance(c_sevo, np.ndarray) else np.nan

        def _solve_scalar(vs: float) -> float:
            vs = max(0.0, float(vs))
            def f(cp: float) -> float:
                return float(FarmacoMatematica.wang_2026_triple_prob(cp, 0.0, vs, as_percent=False)) - target_prob
            if f(0.0) >= 0.0:
                return 0.0
            if f(120.0) < 0.0:
                return np.nan
            try:
                return float(root_scalar(f, bracket=[0.0, 120.0], method='brentq').root)
            except Exception:
                return np.nan

        if isinstance(c_sevo, np.ndarray):
            return np.array([_solve_scalar(v) for v in c_sevo.ravel()], dtype=float).reshape(c_sevo.shape)
        return _solve_scalar(float(c_sevo))

    @staticmethod
    def manyam_sevo_principal_prob(c_remi: Union[float, np.ndarray], c_sevo: Union[float, np.ndarray], b0: float, b1: float, b2: float, b3: float, as_percent: bool = True) -> Union[float, np.ndarray]:
        return FarmacoMatematica.manyam_prob(c_sevo, c_remi, b0, b1, b2, b3, as_percent=as_percent)

    @staticmethod
    def manyam_sevo_principal_iso_remi(c_sevo: Union[float, np.ndarray], b0: float, b1: float, b2: float, b3: float, target_prob: float) -> Union[float, np.ndarray]:
        is_arr = isinstance(c_sevo, np.ndarray)
        if target_prob <= 0.0 or target_prob >= 1.0:
            return np.full_like(c_sevo, np.nan, dtype=float) if is_arr else np.nan
        logit_term = np.log((1.0 - target_prob) / target_prob)
        cs_arr = np.maximum(0.0, np.asarray(c_sevo, dtype=float))
        den = b2 + b3 * cs_arr
        cr = np.full(cs_arr.shape, np.nan, dtype=float)
        valid = den > 0.0
        if np.any(valid):
            raw = (b0 - b1 * cs_arr[valid] - logit_term) / den[valid]
            cr[valid] = np.where(raw < 0.0, 0.0, raw)
        return cr if is_arr else float(cr.ravel()[0])

    @staticmethod
    def manyam_2007_sevo_principal_bis(c_remi: Union[float, np.ndarray], c_sevo: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        c_r_s = np.clip(c_remi, 0.0, None) if isinstance(c_remi, np.ndarray) else max(0.0, c_remi)
        c_s_s = np.clip(c_sevo, 0.0, None) if isinstance(c_sevo, np.ndarray) else max(0.0, c_sevo)
        u = (c_s_s / 2.37) + (c_r_s / 38.02) + 0.52 * (c_s_s / 2.37) * (c_r_s / 38.02)
        return 100.0 / (np.power(u, 1.12) + 1.0)

    @staticmethod
    def manyam_2007_sevo_principal_bis_iso_remi(c_sevo: Union[float, np.ndarray], target_bis: float) -> Union[float, np.ndarray]:
        is_arr = isinstance(c_sevo, np.ndarray)
        if target_bis <= 0.0 or target_bis >= 100.0:
            return np.full_like(c_sevo, np.nan, dtype=float) if is_arr else np.nan
        k = ((100.0 / target_bis) - 1.0) ** (1.0 / 1.12)
        cs_arr = np.maximum(0.0, np.asarray(c_sevo, dtype=float))
        den = 1.0 + 0.52 * (cs_arr / 2.37)
        cr = 38.02 * (k - (cs_arr / 2.37)) / den
        cr = np.where(cr < 0.0, 0.0, cr)
        return cr if is_arr else float(cr.ravel()[0])

    @staticmethod
    def heyse_2014_sevo_principal_prob(c_remi: Union[float, np.ndarray], c_sevo: Union[float, np.ndarray], e0: float, c50_sevo: float, c50_remi: float, gamma: float) -> Union[float, np.ndarray]:
        return FarmacoMatematica.heyse_2014_prob(c_sevo, c_remi, e0, c50_sevo, c50_remi, gamma)

    @staticmethod
    def heyse_2014_sevo_principal_iso_remi(c_sevo: Union[float, np.ndarray], target_effect: float, e0: float, c50_sevo: float, c50_remi: float, gamma: float) -> Union[float, np.ndarray]:
        is_arr = isinstance(c_sevo, np.ndarray)
        if target_effect <= 0.0 or target_effect >= e0:
            return np.full_like(c_sevo, np.nan, dtype=float) if is_arr else np.nan
        u_req = ((e0 - target_effect) / target_effect) ** (1.0 / gamma)
        cs_arr = np.maximum(0.0, np.asarray(c_sevo, dtype=float))
        cr = c50_remi * (u_req - (cs_arr / c50_sevo))
        cr = np.where(cr < 0.0, 0.0, cr)
        return cr if is_arr else float(cr.ravel()[0])

    @staticmethod
    def hannivoort_2016_sevo_principal_remi_ptol(c_remi: Union[float, np.ndarray], c_sevo: Union[float, np.ndarray], as_percent: bool = True) -> Union[float, np.ndarray]:
        return FarmacoMatematica.hannivoort_2016_ptol(c_sevo, 0.0, c_remi, as_percent=as_percent)

    @staticmethod
    def hannivoort_2016_sevo_principal_remi_nsri(c_remi: Union[float, np.ndarray], c_sevo: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        return FarmacoMatematica.hannivoort_2016_nsri(c_sevo, 0.0, c_remi)

    @staticmethod
    def hannivoort_2016_sevo_principal_iso_remi(c_sevo: Union[float, np.ndarray], target_ptol: float) -> Union[float, np.ndarray]:
        is_arr = isinstance(c_sevo, np.ndarray)
        if target_ptol <= 0.0 or target_ptol >= 1.0:
            return np.full_like(c_sevo, np.nan, dtype=float) if is_arr else np.nan
        u_req = (target_ptol / (1.0 - target_ptol)) ** (1.0 / 5.22)
        cs_arr = np.maximum(0.0, np.asarray(c_sevo, dtype=float))
        res = np.full(cs_arr.shape, np.nan, dtype=float)
        pos = cs_arr > 0.0
        if np.any(pos):
            cr = 1.36 * ((u_req / (cs_arr[pos] / 2.59)) - 1.0)
            res[pos] = np.where(cr < 0.0, 0.0, cr)
        return res if is_arr else float(res.ravel()[0])

    @staticmethod
    def hannivoort_2016_sevo_principal_prop_ptol(c_prop: Union[float, np.ndarray], c_sevo: Union[float, np.ndarray], as_percent: bool = True) -> Union[float, np.ndarray]:
        return FarmacoMatematica.hannivoort_2016_ptol(c_sevo, c_prop, 0.0, as_percent=as_percent)

    @staticmethod
    def hannivoort_2016_sevo_principal_prop_nsri(c_prop: Union[float, np.ndarray], c_sevo: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        return FarmacoMatematica.hannivoort_2016_nsri(c_sevo, c_prop, 0.0)

    @staticmethod
    def hannivoort_2016_sevo_principal_iso_prop(c_sevo: Union[float, np.ndarray], target_ptol: float) -> Union[float, np.ndarray]:
        is_arr = isinstance(c_sevo, np.ndarray)
        if target_ptol <= 0.0 or target_ptol >= 1.0:
            return np.full_like(c_sevo, np.nan, dtype=float) if is_arr else np.nan
        u_req = (target_ptol / (1.0 - target_ptol)) ** (1.0 / 5.22)
        cs_arr = np.maximum(0.0, np.asarray(c_sevo, dtype=float))
        cp = 7.58 * (u_req - (cs_arr / 2.59))
        cp = np.where(cp < 0.0, 0.0, cp)
        return cp if is_arr else float(cp.ravel()[0])

    @staticmethod
    def kuizenga_2019_sevo_principal_prob(c_remi: Union[float, np.ndarray], c_sevo: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        return FarmacoMatematica.kuizenga_2019_prob(c_sevo, 'Sevoflurano', 'PSI', c_remi)

    @staticmethod
    def kuizenga_2019_sevo_principal_iso_remi(c_sevo: Union[float, np.ndarray], target_psi: float) -> Union[float, np.ndarray]:
        """En Kuizenga 2019 (PSI-2), Remifentanilo no modifica C50 de Sevoflurano (t1=0, t2=0).
        Devuelve 0.0 si etSEV/Ce de Sevoflurano solo ya alcanza PSI <= target_psi, y NaN si no lo alcanza."""
        is_arr = isinstance(c_sevo, np.ndarray)
        c50_base, gamma, e0, emax = 1.22, 3.23, 85.1, 67.2
        if target_psi >= e0 or target_psi <= (e0 - emax):
            return np.full_like(c_sevo, np.nan, dtype=float) if is_arr else np.nan
        e_ratio = (e0 - target_psi) / emax
        c_req = c50_base * ((e_ratio / (1.0 - e_ratio)) ** (1.0 / gamma))
        cs_arr = np.maximum(0.0, np.asarray(c_sevo, dtype=float))
        res = np.where(cs_arr >= c_req, 0.0, np.nan)
        return res if is_arr else float(res.ravel()[0])

    @staticmethod
    def kuizenga_2019_nrcn_prob(c_hyp: Union[float, np.ndarray], farmaco: str, as_percent: bool = True) -> Union[float, np.ndarray]:
        """Kuizenga et al. (Anesthesiology 2019; Tabla 2) — NrcN monoterapia (0 ng/ml Remifentanilo):
        Propofol C50=1.62 ug/ml, gamma=5.26 | Sevoflurano C50=0.64 vol%, gamma=6.40."""
        if farmaco == 'Propofol':
            c50, gamma = 1.62, 5.26
        elif farmaco == 'Sevoflurano':
            c50, gamma = 0.64, 6.40
        else:
            return np.full_like(c_hyp, np.nan, dtype=float) if isinstance(c_hyp, np.ndarray) else np.nan
        return FarmacoMatematica.hill(c_hyp, c50, gamma, 0.0, 100.0 if as_percent else 1.0)

    @staticmethod
    def kuizenga_2019_tots_prob(c_hyp: Union[float, np.ndarray], farmaco: str, as_percent: bool = True) -> Union[float, np.ndarray]:
        """Kuizenga et al. (Anesthesiology 2019; Tabla 2) — TOTS monoterapia (0 ng/ml Remifentanilo):
        Propofol C50=2.82 ug/ml, gamma=2.82 | Sevoflurano C50=0.91 vol%, gamma=3.82."""
        if farmaco == 'Propofol':
            c50, gamma = 2.82, 2.82
        elif farmaco == 'Sevoflurano':
            c50, gamma = 0.91, 3.82
        else:
            return np.full_like(c_hyp, np.nan, dtype=float) if isinstance(c_hyp, np.ndarray) else np.nan
        return FarmacoMatematica.hill(c_hyp, c50, gamma, 0.0, 100.0 if as_percent else 1.0)

    @staticmethod
    def olofsen_1999_eeg(ce_pct: Union[float, np.ndarray], farmaco: str, indice: str = 'BIS') -> Union[float, np.ndarray]:
        """Olofsen & Dahan (Anesthesiology 1999; 90:1345-1353, Ec. 2, Tabla 2).
        Sigmoide inhibitoria E(t) = Emax + (Emin - Emax) * Ce^g / (Ce^g + IC50^g).
        Soporta Sevoflurano e Isoflurano para BIS y SEF95.
        """
        params = {
            ('Sevoflurano', 'BIS'): (1.14, 4.5, 94.5, 22.8),
            ('Sevoflurano', 'SEF'): (1.37, 6.3, 23.9, 9.6),
            ('Isoflurano', 'BIS'):  (0.60, 5.8, 95.7, 28.9),
            ('Isoflurano', 'SEF'):  (0.71, 10.5, 22.3, 11.9),
        }.get((farmaco, indice))
        if params is None:
            return np.full_like(np.asarray(ce_pct, dtype=float), np.nan)
        ic50, gamma, e0, emax = params
        return FarmacoMatematica.hill(ce_pct, ic50, gamma, e0, emax)

    @staticmethod
    def rehberg_1999_sef95(ce_pct: Union[float, np.ndarray], farmaco: str) -> Union[float, np.ndarray]:
        """Rehberg et al. (Anesthesiology 1999; 91:397-405, Ec. 2, Tabla 2).
        Sigmoide fraccional para SEF95 (Hz) sin burst suppression (Emin = 0 Hz, lambda común = 0.86):
            E = E0 * (1 - Ce^lambda / (C50^lambda + Ce^lambda))
        """
        params = {
            'Isoflurano':  (24.0, 0.66, 0.86),
            'Sevoflurano': (25.0, 1.18, 0.86),
            'Desflurano':  (22.0, 3.48, 0.86),
        }.get(farmaco)
        if params is None:
            return np.full_like(np.asarray(ce_pct, dtype=float), np.nan)
        e0, c50, lam = params
        c = np.maximum(np.asarray(ce_pct, dtype=float), 0.0)
        c_pow = np.power(c, lam)
        c50_pow = c50 ** lam
        res = e0 * (1.0 - c_pow / (c50_pow + c_pow))
        return float(res) if np.ndim(ce_pct) == 0 else res

    @staticmethod
    def kreuer_2009_eeg(
        ce_pct: Union[float, np.ndarray],
        edad: Union[float, np.ndarray],
        farmaco: str,
        indice: str = 'BIS'
    ) -> Union[float, np.ndarray]:
        """Kreuer et al. (J Clin Monit Comput 2009; 23:299-305, Ecs. pp. 301-302, Tabla 2).
        Modelo Emax bi-sigmoidal con meseta y burst suppression (E0 = 99, Emax = 0),
        expresado en múltiplos de MAC ajustado por edad (Mapleson 1996):
            C_MACeff = Ce / MAC(edad)
        """
        mac_40_map = {'Isoflurano': 1.17, 'Sevoflurano': 1.80, 'Desflurano': 6.60}
        params = {
            ('Desflurano', 'BIS'):  (41.0, 0.8, 0.3, 4.1, 2.2, 4.8),
            ('Desflurano', 'NCT'):  (42.0, 1.1, 0.3, 3.9, 1.5, 8.5),
            ('Sevoflurano', 'BIS'): (41.0, 1.2, 0.4, 4.3, 2.7, 2.3),
            ('Sevoflurano', 'NCT'): (44.0, 1.1, 0.4, 3.8, 1.7, 6.6),
            ('Isoflurano', 'BIS'):  (42.0, 0.9, 0.5, 9.6, 1.4, 6.2),
            ('Isoflurano', 'NCT'):  (44.0, 1.1, 0.3, 3.6, 1.4, 8.9),
        }.get((farmaco, indice))
        mac_40 = mac_40_map.get(farmaco)
        if params is None or mac_40 is None:
            return np.full_like(np.asarray(ce_pct, dtype=float), np.nan)

        e_plat, c_plat, c50_nobsr, lam_nobsr, c50_bsr, lam_bsr = params
        edad_eff = np.maximum(np.asarray(edad, dtype=float), 1.0)
        mac_edad = mac_40 * np.power(10.0, -0.00269 * (edad_eff - 40.0))
        c_mac = np.maximum(np.asarray(ce_pct, dtype=float), 0.0) / mac_edad

        # Tramo 1: C_MACeff <= C_plateau
        c_p1 = np.power(c_mac, lam_nobsr)
        e_tramo1 = 99.0 - (99.0 - e_plat) * (c_p1 / (c50_nobsr ** lam_nobsr + c_p1))

        # Tramo 2: C_MACeff > C_plateau (burst suppression, Emax = 0)
        delta = np.maximum(c_mac - c_plat, 0.0)
        c_p2 = np.power(delta, lam_bsr)
        e_tramo2 = e_plat - e_plat * (c_p2 / (c50_bsr ** lam_bsr + c_p2))

        res = np.where(c_mac <= c_plat, e_tramo1, e_tramo2)
        return float(res) if (np.ndim(ce_pct) == 0 and np.ndim(edad) == 0) else res

    @staticmethod
    def jonkman_2018_prob(ce_remi: Union[float, np.ndarray], ce_ket: Union[float, np.ndarray], as_percent: bool = True) -> Union[float, np.ndarray]:
        return FarmacoMatematica.jonkman_remi_principal_prob(ce_ket, ce_remi, as_percent=as_percent)

    @staticmethod
    def jonkman_2018_iso_cx(ce_known: Union[float, np.ndarray], target_prob: float, solve_for: str) -> Union[float, np.ndarray]:
        if solve_for == 'ket':
            return FarmacoMatematica.jonkman_remi_principal_iso_ket(ce_known, target_prob)
        return FarmacoMatematica.jonkman_keta_principal_iso_remi(ce_known, target_prob)


# =====================================================================
# CELDA 4: MOTOR DE PARÁMETROS FARMACOCINÉTICOS (PK) Y COVARIABLES
# =====================================================================
from typing import Tuple
import numpy as np
from scipy.optimize import root_scalar


def calcular_ke0_para_tpeak(k10: float, k12: float, k21: float, k13: float, k31: float, target_tpeak: float, default_ke0: float = 0.147) -> float:
    if any((not np.isfinite(x)) or (x < 0.0) for x in (k10, k12, k21, k13, k31)) or k10 <= 0.0 or target_tpeak <= 0.0:
        return default_ke0

    # Caso bicompartimental (k13 == 0 y k31 == 0)
    if k13 == 0.0 and k31 == 0.0:
        a = k10 + k12 + k21
        b = k10 * k21
        disc = max(0.0, a**2 - 4.0 * b)
        l1 = (a + np.sqrt(disc)) / 2.0
        l2 = (a - np.sqrt(disc)) / 2.0

        if abs(l1 - l2) < 1e-9:
            return default_ke0

        A = (l1 - k21) / (l1 - l2)
        B = (k21 - l2) / (l1 - l2)

        def objective_2c(ke: float) -> float:
            def term(l, k, t):
                return t * np.exp(-k * t) if abs(k - l) < 1e-6 else (np.exp(-l * t) - np.exp(-k * t)) / (k - l)
            Cp_t = A * np.exp(-l1 * target_tpeak) + B * np.exp(-l2 * target_tpeak)
            Ce_t = ke * (A * term(l1, ke, target_tpeak) + B * term(l2, ke, target_tpeak))
            return Cp_t - Ce_t

        try:
            return root_scalar(objective_2c, bracket=[0.001, 100.0], method='brentq').root
        except Exception:
            return default_ke0

    # Caso tricompartimental estándar
    a = k10 + k12 + k13 + k21 + k31
    b = k10 * (k21 + k31) + k12 * k31 + k13 * k21 + k21 * k31
    c = k10 * k21 * k31

    roots = np.roots([1.0, a, b, c])
    real_roots = roots[np.abs(np.imag(roots)) < 1e-8]
    lambdas = sorted(-np.real(real_roots), reverse=True)

    if len(lambdas) < 3:
        return default_ke0

    l1, l2, l3 = lambdas[:3]
    if abs(l1 - l2) < 1e-9 or abs(l1 - l3) < 1e-9 or abs(l2 - l3) < 1e-9:
        return default_ke0

    A = (k21 - l1) * (k31 - l1) / ((l2 - l1) * (l3 - l1))
    B = (k21 - l2) * (k31 - l2) / ((l1 - l2) * (l3 - l2))
    C_coeff = (k21 - l3) * (k31 - l3) / ((l1 - l3) * (l2 - l3))

    def get_term(l: float, ke: float, t: float) -> float:
        if abs(ke - l) < 1e-6:
            return t * np.exp(-ke * t)
        return (np.exp(-l * t) - np.exp(-ke * t)) / (ke - l)

    def objective_3c(ke: float) -> float:
        Cp_t = A * np.exp(-l1 * target_tpeak) + B * np.exp(-l2 * target_tpeak) + C_coeff * np.exp(-l3 * target_tpeak)
        Ce_t = ke * (A * get_term(l1, ke, target_tpeak) + B * get_term(l2, ke, target_tpeak) + C_coeff * get_term(l3, ke, target_tpeak))
        return Cp_t - Ce_t

    try:
        return root_scalar(objective_3c, bracket=[0.001, 100.0], method='brentq').root
    except Exception:
        return default_ke0


def calcular_ffm(peso: float, altura: float, sexo: str, edad: float) -> float:
    # Ecuación unificada de Al-Sallami et al. (Clin Pharmacokinet 2015) para todo TIVA Flow
    altura_m = max(1.0, altura) / 100.0
    bmi = peso / (altura_m ** 2)

    if sexo == 'Masculino':
        wbm = (9270.0 * peso) / (6680.0 + 216.0 * bmi)
        a_mat, A50, c_mat = 0.88, 13.4, 12.7
    else:
        wbm = (9270.0 * peso) / (8780.0 + 244.0 * bmi)
        a_mat, A50, c_mat = 1.11, 7.1, 1.1

    mf = a_mat
    if edad > 0:
        mf = a_mat + ((1.0 - a_mat) * (edad / A50)**c_mat) / (1.0 + (edad / A50)**c_mat)

    return mf * wbm


# --- MODELOS COVARIABLES COMPLEJOS ---
def _calcular_minto(peso: float, altura: float, sexo: str, edad: float, aplicar_restricciones: bool = True):
    altura_cm, peso_kg = max(1.0, altura), max(1.0, peso)
    if aplicar_restricciones:
        # Tope en el vértice de la parábola de James para evitar caída paradójica de LBM en obesidad mórbida
        if sexo == 'Masculino':
            w_eff = min(peso_kg, (1.1 / 256.0) * (altura_cm ** 2))
            lbm = max(1.0, 1.1 * w_eff - 128.0 * ((w_eff / altura_cm) ** 2))
        else:
            w_eff = min(peso_kg, (1.07 / 296.0) * (altura_cm ** 2))
            lbm = max(1.0, 1.07 * w_eff - 148.0 * ((w_eff / altura_cm) ** 2))

        V1 = max(0.01, 5.1 - 0.0201 * (edad - 40.0) + 0.072 * (lbm - 55.0))
        V2 = max(0.01, 9.82 - 0.0811 * (edad - 40.0) + 0.108 * (lbm - 55.0))
        V3 = 5.42
        Cl1 = max(0.001, 2.6 - 0.0162 * (edad - 40.0) + 0.0191 * (lbm - 55.0))
        Cl2 = max(0.001, 2.05 - 0.0301 * (edad - 40.0))
        Cl3 = max(0.001, 0.076 - 0.00113 * (edad - 40.0))
    else:
        # Ecuación cruda de Minto 1997 + James sin recortes (entorno académico de laboratorio)
        if sexo == 'Masculino':
            lbm = 1.1 * peso_kg - 128.0 * ((peso_kg / altura_cm) ** 2)
        else:
            lbm = 1.07 * peso_kg - 148.0 * ((peso_kg / altura_cm) ** 2)

        V1 = 5.1 - 0.0201 * (edad - 40.0) + 0.072 * (lbm - 55.0)
        V2 = 9.82 - 0.0811 * (edad - 40.0) + 0.108 * (lbm - 55.0)
        V3 = 5.42
        Cl1 = 2.6 - 0.0162 * (edad - 40.0) + 0.0191 * (lbm - 55.0)
        Cl2 = 2.05 - 0.0301 * (edad - 40.0)
        Cl3 = 0.076 - 0.00113 * (edad - 40.0)

    return V1, V2, V3, Cl1, Cl2, Cl3


def _calcular_lacolla(peso: float, altura: float, sexo: str, edad: float, aplicar_restricciones: bool = True):
    ffm = calcular_ffm(peso, altura, sexo, edad)
    V1 = 5.1 - 0.0201 * (edad - 40.0) + 0.072 * (ffm - 55.0)
    V2 = 9.82 - 0.0811 * (edad - 40.0) + 0.108 * (ffm - 55.0)
    V3 = 5.42
    Cl1 = 2.6 - 0.0162 * (edad - 40.0) + 0.0191 * (ffm - 55.0)
    Cl2 = 2.05 - 0.0301 * (edad - 40.0)
    Cl3 = 0.076 - 0.00113 * (edad - 40.0)
    if aplicar_restricciones:
        V1, V2 = max(0.01, V1), max(0.01, V2)
        Cl1, Cl2, Cl3 = max(0.001, Cl1), max(0.001, Cl2), max(0.001, Cl3)
    return V1, V2, V3, Cl1, Cl2, Cl3


def _calcular_kim(peso: float, altura: float, sexo: str, edad: float, aplicar_restricciones: bool = True):
    peso_kg = max(1.0, peso)
    if aplicar_restricciones:
        # Edad acotada a 85 años (techo de la cohorte Kim 2017) y piso de 0.5 L en V2
        edad_eff = min(max(0.0, edad), 85.0)
        ffm = calcular_ffm(peso_kg, altura, sexo, edad_eff)
        V1 = max(0.01, 4.76 * ((peso_kg / 74.5) ** 0.658))
        V2 = max(0.50, 8.4 * ((ffm / 52.3) ** 0.573) - 0.0936 * (edad_eff - 37.0))
        V3 = max(0.01, 4.0 - 0.0477 * (edad_eff - 37.0))
        Cl1 = max(0.001, 2.77 * ((peso_kg / 74.5) ** 0.336) - 0.0149 * (edad_eff - 37.0))
        Cl2 = max(0.001, 1.94 - 0.0280 * (edad_eff - 37.0))
        Cl3 = 0.197
    else:
        # Ecuación cruda de Kim-Obara-Egan 2017 sin recortes
        ffm = calcular_ffm(peso_kg, altura, sexo, edad)
        V1 = 4.76 * ((peso_kg / 74.5) ** 0.658)
        V2 = 8.4 * ((ffm / 52.3) ** 0.573) - 0.0936 * (edad - 37.0)
        V3 = 4.0 - 0.0477 * (edad - 37.0)
        Cl1 = 2.77 * ((peso_kg / 74.5) ** 0.336) - 0.0149 * (edad - 37.0)
        Cl2 = 1.94 - 0.0280 * (edad - 37.0)
        Cl3 = 0.197

    return V1, V2, V3, Cl1, Cl2, Cl3


def _calcular_eleveld(peso: float, altura: float, sexo: str, edad: float):
    peso_kg = max(1.0, peso)
    ffm = calcular_ffm(peso, altura, sexo, edad)
    ffm_ref = calcular_ffm(70.0, 170.0, 'Masculino', 35.0)
    SIZE = ffm / ffm_ref

    def f_aging(x: float) -> float: return float(np.exp(x * (edad - 35.0)))
    def f_sigmoid(x: float, E50: float, lmbd: float) -> float: return float((x**lmbd) / (x**lmbd + E50**lmbd))

    KMAT, KMAT_ref = f_sigmoid(peso_kg, 2.88, 2.0), f_sigmoid(70.0, 2.88, 2.0)
    KSEX = 1.0 if sexo == 'Masculino' else 1.0 + 0.470 * f_sigmoid(edad, 12.0, 6.0) * (1.0 - f_sigmoid(edad, 45.0, 6.0))

    V1 = max(0.01, 5.81 * SIZE * f_aging(-0.00554))
    V2 = max(0.01, 8.82 * SIZE * f_aging(-0.00327) * KSEX)
    V3 = max(0.01, 5.03 * SIZE * f_aging(-0.0315) * np.exp(-0.0260 * (peso_kg - 70.0)))
    Cl1 = max(0.001, 2.58 * (SIZE**0.75) * (KMAT / KMAT_ref) * KSEX * f_aging(-0.00327))
    Cl2 = max(0.001, 1.72 * ((V2 / 8.82)**0.75) * f_aging(-0.00554) * KSEX)
    Cl3 = max(0.001, 0.124 * ((V3 / 5.03)**0.75) * f_aging(-0.00554))
    return V1, V2, V3, Cl1, Cl2, Cl3


def _calcular_ginsberg(peso: float, altura: float, sexo: str, edad: float, aplicar_restricciones: bool = True):
    if aplicar_restricciones:
        peso_kg = max(1.0, peso)
        edad_eff = max(0.0, edad)
        # Pisos fisiológicos proporcionales al peso para evitar colapso de V1/V2 en lactantes
        V1 = max(0.15 * peso_kg, 0.43 * (peso_kg - 19.8) + 5.8)
        V2 = max(0.50 * peso_kg, 6.2 * (edad_eff - 6.4) + 34.4)
        Cl1 = max(0.001, 0.01 * (peso_kg - 19.8) + 0.35)
        Cl2 = 0.82
    else:
        # Ecuación cruda de Ginsberg 1996 sin pisos artificiales
        V1 = 0.43 * (peso - 19.8) + 5.8
        V2 = 6.2 * (edad - 6.4) + 34.4
        Cl1 = 0.01 * (peso - 19.8) + 0.35
        Cl2 = 0.82
    return V1, V2, 0.0, Cl1, Cl2, 0.0


def _calcular_rigby(peso: float, altura: float, sexo: str, edad: float):
    peso_kg = max(1.0, peso)
    V1, V2 = max(0.01, 0.963 * (peso_kg / 10.5)), max(0.01, 1.480 * (peso_kg / 10.5))
    Cl1, Cl2 = max(0.001, 0.716 * ((peso_kg / 10.5) ** 0.75)), max(0.001, 0.840 * ((peso_kg / 10.5) ** 0.75))
    return V1, V2, 0.0, Cl1, Cl2, 0.0


def _calcular_staschen(peso: float, altura: float, sexo: str, edad: float):
    peso_kg = max(1.0, peso)
    b_clt = 1.32 * (peso_kg ** -0.20)
    V1, V2 = max(0.01, 1.44 * ((peso_kg / 14.6) ** 0.81)), max(0.01, 3.02 * ((peso_kg / 14.6) ** 0.74))
    Cl1, Cl2 = max(0.001, 1.09 * ((peso_kg / 14.6) ** b_clt)), max(0.001, 0.63 * ((peso_kg / 14.6) ** 0.70))
    return V1, V2, 0.0, Cl1, Cl2, 0.0


def _calcular_kamp_general(peso: float, altura: float, sexo: str, edad: float):
    peso_kg = max(1.0, peso)
    V1, V2, V3 = 21.0 * (peso_kg / 70.0), 46.0 * (peso_kg / 70.0), 254.0 * (peso_kg / 70.0)
    Cl1 = (79.0 / 60.0) * ((peso_kg / 70.0) ** 0.75)
    Cl2 = (97.0 / 60.0) * ((peso_kg / 70.0) ** 0.75)
    Cl3 = (60.0 / 60.0) * ((peso_kg / 70.0) ** 0.75)
    return V1, V2, V3, Cl1, Cl2, Cl3


def _calcular_herd_pediatrico(peso: float, altura: float, sexo: str, edad: float):
    peso_kg = max(1.0, peso)
    V1, V2, V3 = 38.7 * (peso_kg / 70.0), 102.0 * (peso_kg / 70.0), 0.0
    Cl1, Cl2, Cl3 = (90.0 / 60.0) * ((peso_kg / 70.0) ** 0.75), (215.0 / 60.0) * ((peso_kg / 70.0) ** 0.75), 0.0
    return V1, V2, V3, Cl1, Cl2, Cl3


def _calcular_herd_coulter_2014(peso: float, altura: float, sexo: str, edad: float):
    peso_kg = max(1.0, peso)
    V1, V2, V3 = 22.0 * (peso_kg / 70.0), 129.0 * (peso_kg / 70.0), 0.0
    Cl1, Cl2, Cl3 = 1.0 * ((peso_kg / 70.0) ** 0.75), 3.6 * ((peso_kg / 70.0) ** 0.75), 0.0
    return V1, V2, V3, Cl1, Cl2, Cl3


def _calcular_ross_minto_jeleazcov(peso: float, altura: float, sexo: str, edad: float, aplicar_restricciones: bool = True):
    # Jeleazcov et al. (BJA 2008; 100:509-516, Appendix p. 515): el artículo reporta Vss = (362 - 10.4*edad)*BW (ml)
    # Por definición tricompartimental: Vss = V1 * (1 + k12/k21 + k13/k31) = V1 * 3.78498 -> V1 = Vss / factor_vss
    k12, k21, k13, k31 = 0.362, 0.195, 0.013, 0.014
    factor_vss = 1.0 + (k12 / k21) + (k13 / k31)
    if aplicar_restricciones:
        peso_kg = max(1.0, peso)
        # Acotado al dominio pediátrico validado (0-18 años) para evitar colapso de Cl1 en adultos
        edad_eff = min(max(0.0, edad), 18.0)
        Vss = max(0.01, (0.362 - 0.0104 * edad_eff) * peso_kg)
        V1 = max(0.01, Vss / factor_vss)
        Cl1 = max(0.001, (0.09 - 0.00269 * edad_eff) * peso_kg)
        V2 = max(0.01, V1 * (k12 / k21))
        V3 = max(0.01, V1 * (k13 / k31))
        Cl2 = max(0.001, V1 * k12)
        Cl3 = max(0.001, V1 * k13)
    else:
        # Ecuación cruda de Ross-Minto 2008 sin tope de edad ni pisos
        Vss = (0.362 - 0.0104 * edad) * peso
        V1 = Vss / factor_vss
        Cl1 = (0.09 - 0.00269 * edad) * peso
        V2 = V1 * (k12 / k21)
        V3 = V1 * (k13 / k31)
        Cl2 = V1 * k12
        Cl3 = V1 * k13

    return V1, V2, V3, Cl1, Cl2, Cl3


# --- PROPOFOL: ADULTOS, PEDIÁTRICOS Y PROPÓSITO GENERAL ---
def _calcular_marsh(peso: float, altura: float, sexo: str, edad: float):
    # Tabla I original de Marsh 1991 (BJA 67:41-48): Vc = 228 ml/kg y microconstantes fijas
    k10, k12, k13, k21, k31 = 0.119, 0.112, 0.0419, 0.055, 0.0033
    V1 = 0.228 * peso
    V2 = V1 * (k12 / k21)
    V3 = V1 * (k13 / k31)
    Cl1 = V1 * k10
    Cl2 = V1 * k12
    Cl3 = V1 * k13
    return V1, V2, V3, Cl1, Cl2, Cl3


def _calcular_schnider(peso: float, altura: float, sexo: str, edad: float, aplicar_restricciones: bool = True):
    # Tabla 2 original de Schnider 1998 (Anesthesiology 88:1170-1182) + LBM de James 1976
    if aplicar_restricciones:
        altura_cm, peso_kg = max(30.0, altura), max(1.0, peso)
        # Tope en el vértice de la parábola de James para evitar disparo paradójico de Cl1 en obesidad mórbida
        if sexo == 'Masculino':
            w_eff = min(peso_kg, (1.1 / 256.0) * (altura_cm ** 2))
            lbm = max(1.0, 1.1 * w_eff - 128.0 * ((w_eff / altura_cm) ** 2))
        else:
            w_eff = min(peso_kg, (1.07 / 296.0) * (altura_cm ** 2))
            lbm = max(1.0, 1.07 * w_eff - 148.0 * ((w_eff / altura_cm) ** 2))

        V1 = 4.27
        V2 = max(0.50, 18.9 - 0.391 * (edad - 53.0))
        V3 = 238.0
        Cl1 = max(0.20, 1.89 + 0.0456 * (w_eff - 77.0) - 0.0681 * (lbm - 59.0) + 0.0264 * (altura_cm - 177.0))
        Cl2 = max(0.05, 1.29 - 0.024 * (edad - 53.0))
        Cl3 = 0.836
    else:
        # Ecuación cruda de Schnider 1998 + James sin recortes (entorno académico de laboratorio)
        if sexo == 'Masculino':
            lbm = 1.1 * peso - 128.0 * ((peso / altura) ** 2)
        else:
            lbm = 1.07 * peso - 148.0 * ((peso / altura) ** 2)

        V1 = 4.27
        V2 = 18.9 - 0.391 * (edad - 53.0)
        V3 = 238.0
        Cl1 = 1.89 + 0.0456 * (peso - 77.0) - 0.0681 * (lbm - 59.0) + 0.0264 * (altura - 177.0)
        Cl2 = 1.29 - 0.024 * (edad - 53.0)
        Cl3 = 0.836

    return V1, V2, V3, Cl1, Cl2, Cl3


def _calcular_kataria(peso: float, altura: float, sexo: str, edad: float, aplicar_restricciones: bool = True):
    # Tabla 4 Pooled de Kataria 1994 (Anesthesiology 80:104-122): estándar TCI pediátrico (3-11 años, 15-61 kg)
    if aplicar_restricciones:
        peso_eff = min(max(15.0, peso), 61.0)
        edad_eff = min(max(3.0, edad), 11.0)
    else:
        peso_eff = peso
        edad_eff = edad

    V1 = 0.41 * peso_eff
    V2 = 0.78 * peso_eff + 3.1 * edad_eff - 16.0
    V3 = 6.9 * peso_eff
    Cl1 = 0.035 * peso_eff
    Cl2 = 0.077 * peso_eff
    Cl3 = 0.026 * peso_eff
    return V1, V2, V3, Cl1, Cl2, Cl3


def _calcular_absalom_paedfusor(peso: float, altura: float, sexo: str, edad: float, aplicar_restricciones: bool = True):
    # Tabla 1 de Absalom & Kenny 2005 (BJA 95:110): Paedfusor (1-16 años), volúmenes convertidos a L y Cl en L/min
    k12, k13, k21, k31 = 0.114, 0.0419, 0.055, 0.0033
    if aplicar_restricciones:
        peso_eff = max(1.0, peso)
        edad_eff = min(max(1.0, edad), 16.0)
    else:
        if peso <= 0.0:
            return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
        peso_eff = peso
        edad_eff = edad

    if edad_eff < 13.0:
        V1 = 0.4584 * peso_eff
        k10 = 0.1527 * (peso_eff ** -0.3)
    elif edad_eff < 14.0:
        V1 = 0.4000 * peso_eff
        k10 = 0.0678
    elif edad_eff < 15.0:
        V1 = 0.3420 * peso_eff
        k10 = 0.0792
    elif edad_eff < 16.0:
        V1 = 0.2840 * peso_eff
        k10 = 0.0954
    else:
        V1 = 0.22857 * peso_eff
        k10 = 0.119

    V2 = V1 * (k12 / k21)
    V3 = V1 * (k13 / k31)
    Cl1 = V1 * k10
    Cl2 = V1 * k12
    Cl3 = V1 * k13
    return V1, V2, V3, Cl1, Cl2, Cl3


def _calcular_coppens(peso: float, altura: float, sexo: str, edad: float, aplicar_restricciones: bool = True):
    # Tabla 2 de Coppens 2011 (Anesthesiology 115:83-93): pediátrico 4-11 años, 18-54 kg
    peso_eff = min(max(18.0, peso), 54.0) if aplicar_restricciones else peso
    V1 = 0.174 * peso_eff
    V2 = 0.234 * peso_eff
    V3 = 0.951 * peso_eff
    Cl1 = 0.0393 * peso_eff
    Cl2 = 0.102 * peso_eff
    Cl3 = 0.0333 * peso_eff
    return V1, V2, V3, Cl1, Cl2, Cl3


def _calcular_schuttler_base(peso: float, edad: float, ven: float, aplicar_restricciones: bool = True):
    # Tabla 3 de Schüttler & Ihmsen 2000 (Anesthesiology 92:727-738): Propósito general 2-88 años, 12-100 kg (bol=0)
    if aplicar_restricciones:
        peso_eff = min(max(12.0, peso), 100.0)
        edad_eff = min(max(2.0, edad), 88.0)
        pwt = peso_eff / 70.0
        if edad_eff <= 60.0:
            Cl1 = 1.44 * (pwt ** 0.75)
        else:
            Cl1 = max(0.001, 1.44 * (pwt ** 0.75) - 0.045 * (edad_eff - 60.0))
        Cl2 = 2.25 * (pwt ** 0.62) * (1.0 - 0.40 * ven)
        Cl3 = 0.92 * (pwt ** 0.55)
        V1 = max(0.01, 9.3 * (pwt ** 0.71) * ((edad_eff / 30.0) ** -0.39))
        V2 = 44.2 * (pwt ** 0.61)
        V3 = 266.0
    else:
        if peso <= 0.0 or edad <= 0.0:
            return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
        pwt = peso / 70.0
        if edad <= 60.0:
            Cl1 = 1.44 * (pwt ** 0.75)
        else:
            Cl1 = 1.44 * (pwt ** 0.75) - 0.045 * (edad - 60.0)
        Cl2 = 2.25 * (pwt ** 0.62) * (1.0 - 0.40 * ven)
        Cl3 = 0.92 * (pwt ** 0.55)
        V1 = 9.3 * (pwt ** 0.71) * ((edad / 30.0) ** -0.39)
        V2 = 44.2 * (pwt ** 0.61)
        V3 = 266.0
    return V1, V2, V3, Cl1, Cl2, Cl3


def _calcular_schuttler_arterial(peso: float, altura: float, sexo: str, edad: float, aplicar_restricciones: bool = True):
    return _calcular_schuttler_base(peso, edad, ven=0.0, aplicar_restricciones=aplicar_restricciones)


def _calcular_schuttler_venoso(peso: float, altura: float, sexo: str, edad: float, aplicar_restricciones: bool = True):
    return _calcular_schuttler_base(peso, edad, ven=1.0, aplicar_restricciones=aplicar_restricciones)


def _calcular_eleveld_propofol_base(
    peso: float, altura: float, sexo: str, edad: float,
    venoso: bool, con_opioides: bool, aplicar_restricciones: bool = True
):
    # Eleveld et al. (BJA 2018; 120:942-959 & Corrigendum 121:519): p. 948 y Tabla 2 p. 950
    # Ref: hombre, 35 años, 70 kg, 170 cm, arterial, sin opioides -> V1=6.28, V2=25.5, V3=273, CL=1.79, Q2=1.83, Q3=1.11
    if aplicar_restricciones:
        peso_eff = min(max(0.68, peso), 160.0)
        altura_eff = max(30.0, altura)
        edad_eff = min(max(0.0, edad), 88.0)
    else:
        if peso <= 0.0 or altura <= 0.0:
            return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
        peso_eff = peso
        altura_eff = altura
        edad_eff = edad

    pma = edad_eff * 52.1429 + 40.0
    if pma <= 0.0:
        return np.nan, np.nan, np.nan, np.nan, np.nan, np.nan
    pma_ref = 35.0 * 52.1429 + 40.0

    def f_ageing(x: float) -> float:
        return float(np.exp(x * (edad_eff - 35.0)))

    def f_sigmoid(x: float, e50: float, lam: float) -> float:
        return float((x ** lam) / ((x ** lam) + (e50 ** lam)))

    def f_opiates(x: float) -> float:
        return float(np.exp(x * edad_eff)) if con_opioides else 1.0

    f_cent = f_sigmoid(peso_eff, 33.6, 1.0)
    f_cent_ref = f_sigmoid(70.0, 33.6, 1.0)
    f_clmat = f_sigmoid(pma, 42.3, 9.06)
    f_clmat_ref = f_sigmoid(pma_ref, 42.3, 9.06)
    f_q3mat = f_sigmoid(pma, 68.3, 1.0)
    f_q3mat_ref = f_sigmoid(pma_ref, 68.3, 1.0)

    ffm = calcular_ffm(peso_eff, altura_eff, sexo, edad_eff)
    ffm_ref = calcular_ffm(70.0, 170.0, 'Masculino', 35.0)

    V1_art = 6.28 * (f_cent / f_cent_ref)
    V1 = V1_art * (1.0 + 1.42 * (1.0 - f_cent)) if venoso else V1_art
    V2 = 25.5 * (peso_eff / 70.0) * f_ageing(-0.0156)
    V3 = 273.0 * (ffm / ffm_ref) * f_opiates(-0.0138)

    cl_base = 1.79 if sexo == 'Masculino' else 2.10
    Cl1 = cl_base * ((peso_eff / 70.0) ** 0.75) * (f_clmat / f_clmat_ref) * f_opiates(-0.00286)
    Q2_art = 1.75 * ((V2 / 25.5) ** 0.75) * (1.0 + 1.30 * (1.0 - f_q3mat))
    Cl2 = Q2_art * 0.68 if venoso else Q2_art
    Cl3 = 1.11 * ((V3 / 273.0) ** 0.75) * (f_q3mat / f_q3mat_ref)

    if aplicar_restricciones:
        V1, V2, V3 = max(0.01, V1), max(0.01, V2), max(0.01, V3)
        Cl1, Cl2, Cl3 = max(0.001, Cl1), max(0.001, Cl2), max(0.001, Cl3)
    return V1, V2, V3, Cl1, Cl2, Cl3


def _calcular_eleveld_prop_art_opio(peso: float, altura: float, sexo: str, edad: float, aplicar_restricciones: bool = True):
    return _calcular_eleveld_propofol_base(peso, altura, sexo, edad, venoso=False, con_opioides=True, aplicar_restricciones=aplicar_restricciones)


def _calcular_eleveld_prop_art_noopio(peso: float, altura: float, sexo: str, edad: float, aplicar_restricciones: bool = True):
    return _calcular_eleveld_propofol_base(peso, altura, sexo, edad, venoso=False, con_opioides=False, aplicar_restricciones=aplicar_restricciones)


def _calcular_eleveld_prop_ven_opio(peso: float, altura: float, sexo: str, edad: float, aplicar_restricciones: bool = True):
    return _calcular_eleveld_propofol_base(peso, altura, sexo, edad, venoso=True, con_opioides=True, aplicar_restricciones=aplicar_restricciones)


def _calcular_eleveld_prop_ven_noopio(peso: float, altura: float, sexo: str, edad: float, aplicar_restricciones: bool = True):
    return _calcular_eleveld_propofol_base(peso, altura, sexo, edad, venoso=True, con_opioides=False, aplicar_restricciones=aplicar_restricciones)


_MODELOS_CON_RESTRICCION = {
    'Minto 1997 (Masa corporal magra y Edad)',
    'La Colla 2009 (Masa libre de grasa y Edad)',
    'Kim-Obara-Egan 2017 (Alométrico y Edad)',
    'Ginsberg 1996 (Pediátrico / Peso Corporal Total y Edad)',
    'Ross-Minto 2008 (Pediátrico / Híbrido)',
    'Schnider 1998 (Edad, Peso, Altura y LBM)',
    'Kataria 1994 (Pediátrico / Peso Corporal Total y Edad)',
    'Absalom 2005 (Pediátrico / Peso Corporal Total)',
    'Coppens 2011 (Pediátrico / Peso Corporal Total)',
    'Schuttler 2000 Arterial (Propósito General / Peso y Edad)',
    'Schuttler 2000 Venoso (Propósito General / Peso y Edad)',
    'Eleveld 2018 Arterial - Con Opioides (Propósito General)',
    'Eleveld 2018 Arterial - Sin Opioides (Propósito General)',
    'Eleveld 2018 Venoso - Con Opioides (Propósito General)',
    'Eleveld 2018 Venoso - Sin Opioides (Propósito General)',
}

PK_DISPATCHER = {
    # Fentanilo
    'Scott 1987 (Fijo)': lambda p, a, s, e: (12.7, 50.7, 274.0, 0.574, 4.01, 1.95),
    'Shafer 1990 (Fijo)': lambda p, a, s, e: (6.09, 28.1, 228.0, 0.504, 2.87, 1.37),
    'Shafer 1990 (Peso Corporal Total)': lambda p, a, s, e: (0.105 * p, 0.446 * p, 3.37 * p, 0.00838 * p, 0.0474 * p, 0.0199 * p),
    'Wiczling 2016 (Fijo)': lambda p, a, s, e: (43.2, 124.0, 0.0, 1.79, 4.06, 0.0),
    'Bienert 2020 (Fijo)': lambda p, a, s, e: (25.8, 98.9, 478.0, 0.569, 5.78, 1.48),
    'Bae 2020 (Alométrico)': lambda p, a, s, e: (10.1 * ((p/70.0)**1.23), 26.5 * ((p/70.0)**1.23), 206.0 * ((p/70.0)**1.23), 0.704 * ((p/70.0)**0.313), 2.38 * ((p/70.0)**0.313), 1.49 * ((p/70.0)**0.313)),
    'Ginsberg 1996 (Pediátrico / Peso Corporal Total y Edad)': _calcular_ginsberg,
    'Maharaj 2019 (Pediátrico / Alométrico)': lambda p, a, s, e: (10.8 * (p/70.0), 417.0 * (p/70.0), 0.0, (32.5/60.0) * ((p/70.0)**0.75), (104.0/60.0) * ((p/70.0)**0.75), 0.0),
    'Cruzat 2024 (Pediátrico / Alométrico)': lambda p, a, s, e: (5.46 * (p/70.0), 55.6 * (p/70.0), 231.0 * (p/70.0), 0.51 * ((p/70.0)**0.75), 9.55 * ((p/70.0)**0.75), 2.10 * ((p/70.0)**0.75)),

    # Remifentanilo
    'Minto 1997 (Masa corporal magra y Edad)': _calcular_minto,
    'La Colla 2009 (Masa libre de grasa y Edad)': _calcular_lacolla,
    'Kim-Obara-Egan 2017 (Alométrico y Edad)': _calcular_kim,
    'Eleveld 2017 (Propósito General / Alométrico, Edad y Sexo)': _calcular_eleveld,
    'Egan 1996 (Fijo)': lambda p, a, s, e: (7.6, 9.4, 4.7, 2.92, 1.95, 0.10),
    'Rigby-Jones 2007 (Pediátrico / Alométrico)': _calcular_rigby,
    'Staschen 2013 (Pediátrico / Alométrico dependiente de peso)': _calcular_staschen,
    'Ross-Minto 2008 (Pediátrico / Híbrido)': _calcular_ross_minto_jeleazcov,

    # Ketamina
    'Clements125 1981 (Peso Corporal Total)': lambda p, a, s, e: (1.202 * p, 2.114 * p, 0.0, 0.0166 * p, 0.0263 * p, 0.0),
    'Clements250 1981 (Peso Corporal Total)': lambda p, a, s, e: (1.70 * p, 2.40 * p, 0.0, 0.0191 * p, 0.0317 * p, 0.0),
    'Domino 1982 (Fijo)': lambda p, a, s, e: (3.47, 11.0, 134.0, 1.296, 2.276, 2.058),
    'Domino 1984 (Peso Corporal Total)': lambda p, a, s, e: (0.063 * p, 0.1511 * p, 2.5517 * p, 0.0276 * p, 0.0373 * p, 0.0372 * p),
    'Kamp 2020 (Alométrico)': lambda p, a, s, e: (25.8 * (p/70.0), 115.0 * (p/70.0), 0.0, 1.78 * ((p/70.0)**0.75), 2.1 * ((p/70.0)**0.75), 0.0),
    'Kamp 2020 (Propósito General / Alométrico)': _calcular_kamp_general,
    'Abuhelwa 2022 (Alométrico)': lambda p, a, s, e: (79.3 * (p/70.0), 87.4 * (p/70.0), 0.0, 1.16 * ((p/70.0)**0.75), (121.0/60.0) * ((p/70.0)**0.75), 0.0),
    'Herd 2007 (Pediátrico / Alométrico)': _calcular_herd_pediatrico,
    'Herd 2007 (Propósito General / Alométrico)': _calcular_herd_coulter_2014,

    # Propofol
    'Marsh 1991 (Peso Corporal Total)': _calcular_marsh,
    'Schnider 1998 (Edad, Peso, Altura y LBM)': _calcular_schnider,
    'Kataria 1994 (Pediátrico / Peso Corporal Total y Edad)': _calcular_kataria,
    'Absalom 2005 (Pediátrico / Peso Corporal Total)': _calcular_absalom_paedfusor,
    'Coppens 2011 (Pediátrico / Peso Corporal Total)': _calcular_coppens,
    'Schuttler 2000 Arterial (Propósito General / Peso y Edad)': _calcular_schuttler_arterial,
    'Schuttler 2000 Venoso (Propósito General / Peso y Edad)': _calcular_schuttler_venoso,
    'Eleveld 2018 Arterial - Con Opioides (Propósito General)': _calcular_eleveld_prop_art_opio,
    'Eleveld 2018 Arterial - Sin Opioides (Propósito General)': _calcular_eleveld_prop_art_noopio,
    'Eleveld 2018 Venoso - Con Opioides (Propósito General)': _calcular_eleveld_prop_ven_opio,
    'Eleveld 2018 Venoso - Sin Opioides (Propósito General)': _calcular_eleveld_prop_ven_noopio
}


def get_pk_params(
    farmaco: str, modelo_pk: str, ke0_tpeak_str: str,
    peso: float, altura: float, sexo: str, edad: float,
    aplicar_restricciones: bool = True
) -> Tuple[float, float, float, float, float, float, float, float, float]:
    peso_s = max(0.5, float(peso)) if aplicar_restricciones else max(1e-6, float(peso))
    altura_s = max(30.0, float(altura)) if aplicar_restricciones else max(1e-6, float(altura))
    edad_s = max(0.0, float(edad)) if aplicar_restricciones else float(edad)
    ke0_str = ke0_tpeak_str or ''

    if modelo_pk in PK_DISPATCHER:
        if modelo_pk in _MODELOS_CON_RESTRICCION:
            V1, V2, V3, Cl1, Cl2, Cl3 = PK_DISPATCHER[modelo_pk](peso_s, altura_s, sexo, edad_s, aplicar_restricciones)
        else:
            V1, V2, V3, Cl1, Cl2, Cl3 = PK_DISPATCHER[modelo_pk](peso_s, altura_s, sexo, edad_s)
    else:
        V1, V2, V3, Cl1, Cl2, Cl3 = 12.7, 50.7, 274.0, 0.574, 4.01, 1.95

    if aplicar_restricciones:
        k10 = Cl1 / V1 if V1 > 0 else 0.0
        k12 = Cl2 / V1 if V1 > 0 else 0.0
        k21 = Cl2 / V2 if V2 > 0 else 0.0
        k13 = Cl3 / V1 if V1 > 0 else 0.0
        k31 = Cl3 / V3 if V3 > 0 else 0.0
    else:
        k10 = Cl1 / V1 if (np.isfinite(V1) and abs(V1) > 1e-9) else np.nan
        k12 = (Cl2 / V1 if (np.isfinite(V1) and abs(V1) > 1e-9) else np.nan) if Cl2 != 0.0 else 0.0
        k21 = (Cl2 / V2 if (np.isfinite(V2) and abs(V2) > 1e-9) else np.nan) if Cl2 != 0.0 else 0.0
        k13 = (Cl3 / V1 if (np.isfinite(V1) and abs(V1) > 1e-9) else np.nan) if Cl3 != 0.0 else 0.0
        k31 = (Cl3 / V3 if (np.isfinite(V3) and abs(V3) > 1e-9) else np.nan) if Cl3 != 0.0 else 0.0

    # Asignación de Ke0 explícita por fármaco
    if farmaco == 'Ketamina':
        if '0.238' in ke0_str: ke0 = 0.238
        elif '1.83' in ke0_str:
            def_k = 0.238 if aplicar_restricciones else np.nan
            ke0 = calcular_ke0_para_tpeak(k10, k12, k21, k13, k31, 1.83, default_ke0=def_k)
        elif '11 seg' in ke0_str:
            def_k = 3.78 if aplicar_restricciones else np.nan
            ke0 = calcular_ke0_para_tpeak(k10, k12, k21, k13, k31, 11.0 / 60.0, default_ke0=def_k)
        elif '3.78' in ke0_str: ke0 = 3.78
        elif '0.0835' in ke0_str: ke0 = 0.0835
        elif '0.0568' in ke0_str: ke0 = 0.0568
        else: ke0 = 0.0
    elif farmaco == 'Remifentanilo':
        if 'Abad' in ke0_str: ke0 = 0.120
        elif 'Egan' in ke0_str: ke0 = 0.433
        elif 'Minto' in ke0_str:
            raw_k = 0.595 - 0.007 * (edad_s - 40.0)
            ke0 = max(0.01, raw_k) if aplicar_restricciones else raw_k
        elif 'Eleveld' in ke0_str:
            raw_k = 1.09 * float(np.exp(-0.0289 * (edad_s - 35.0)))
            ke0 = max(0.01, raw_k) if aplicar_restricciones else raw_k
        elif 'Anderson' in ke0_str:
            raw_k = float(np.log(2.0)) / (1.16 * ((max(1.0, peso_s) / 70.0) ** 0.25))
            ke0 = max(0.01, raw_k) if aplicar_restricciones else raw_k
        elif 'Jeleazcov' in ke0_str or '0.720' in ke0_str or '0.710' in ke0_str: ke0 = 0.720
        else: ke0 = 0.0
    elif farmaco == 'Propofol':
        if 'Eleveld' in ke0_str:
            base_k = 1.24 if 'Venoso' in ke0_str else 0.146
            raw_k = base_k * ((peso_s / 70.0) ** -0.25)
            ke0 = max(0.01, raw_k) if aplicar_restricciones else raw_k
        elif 'Jeleazcov' in ke0_str:
            if 'Tpeak' in ke0_str:
                tp_j = 0.14 * edad_s + 2.08
                tp_use = max(0.15, tp_j) if aplicar_restricciones else tp_j
                def_k = max(0.01, 1.03 * float(np.exp(-0.12 * edad_s))) if aplicar_restricciones else np.nan
                ke0 = calcular_ke0_para_tpeak(k10, k12, k21, k13, k31, tp_use, default_ke0=def_k) if tp_use > 0.0 else np.nan
            else:
                raw_k = 1.03 * float(np.exp(-0.12 * edad_s))
                ke0 = max(0.01, raw_k) if aplicar_restricciones else raw_k
        elif 'Tpeak' in ke0_str:
            if '2.20' in ke0_str or 'Pediátrico' in ke0_str:
                tp_val, def_k = 2.20, (0.41 if aplicar_restricciones else np.nan)
            elif '1.33' in ke0_str or 'Adulto' in ke0_str:
                tp_val, def_k = 1.33, (0.56 if aplicar_restricciones else np.nan)
            else:
                tp_val, def_k = 1.69, (0.456 if aplicar_restricciones else np.nan)
            ke0 = calcular_ke0_para_tpeak(k10, k12, k21, k13, k31, tp_val, default_ke0=def_k)
        elif '0.20' in ke0_str or 'White 1999' in ke0_str: ke0 = 0.20
        elif '0.26' in ke0_str or 'White 1996' in ke0_str: ke0 = 0.26
        elif '0.41' in ke0_str or 'Muñoz-Kataria' in ke0_str: ke0 = 0.41
        elif '0.456' in ke0_str or 'Schnider 1999' in ke0_str: ke0 = 0.456
        elif '0.56' in ke0_str or 'Muñoz-Schnider' in ke0_str: ke0 = 0.56
        elif '0.61' in ke0_str or 'Thomson 2014' in ke0_str: ke0 = 0.61
        elif '0.72' in ke0_str or 'Coppens-Schuttler' in ke0_str: ke0 = 0.72
        elif '0.79' in ke0_str or '(Coppens 2011)' in ke0_str: ke0 = 0.79
        elif '0.89' in ke0_str or 'Coppens-Kataria' in ke0_str: ke0 = 0.89
        elif '0.91' in ke0_str or 'Muñoz-Absalom' in ke0_str: ke0 = 0.91
        elif '1.21' in ke0_str or 'Struys 2000' in ke0_str: ke0 = 1.21
        elif '1.38' in ke0_str or 'Coppens-Absalom' in ke0_str: ke0 = 1.38
        else: ke0 = 0.0
    else:  # Fentanilo
        if '0.174' in ke0_str: ke0 = 0.174
        elif '0.147' in ke0_str: ke0 = 0.147
        elif '0.108' in ke0_str: ke0 = 0.108
        elif '0.105' in ke0_str: ke0 = 0.105
        elif '0.410' in ke0_str: ke0 = 0.410
        elif 'Jeleazcov' in ke0_str or '0.100' in ke0_str or '0.280' in ke0_str: ke0 = 0.100
        elif '4 min' in ke0_str:
            def_k = 0.147 if aplicar_restricciones else np.nan
            ke0 = calcular_ke0_para_tpeak(k10, k12, k21, k13, k31, 4.0, default_ke0=def_k)
        elif '1 min' in ke0_str:
            def_k = 0.410 if aplicar_restricciones else np.nan
            ke0 = calcular_ke0_para_tpeak(k10, k12, k21, k13, k31, 1.0, default_ke0=def_k)
        else: ke0 = 0.0

    return k10, k12, k21, k13, k31, ke0, V1, V2, V3

def clean_arr(arr) -> list:
    """Convierte arrays numpy a listas JSON seguras (NaN/Inf -> None)."""
    res = []
    for x in arr:
        if x is None:
            res.append(None)
        else:
            val = np.real(x)
            if np.isnan(val) or np.isinf(val):
                res.append(None)
            else:
                res.append(float(val))
    return res
